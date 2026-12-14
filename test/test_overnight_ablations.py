import sys
import json
import tempfile
import unittest
import io
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
import train_overnight_ablations as suite


class OvernightAblationsTests(unittest.TestCase):
    def test_live_log_preserves_terminal_redraws_and_logs_progress_lines(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "trial.log"
            console = io.StringIO()
            command = [sys.executable, "-u", "-c",
                       "import sys; print('started', flush=True); "
                       "sys.stderr.write('\\rOptimizing 50%\\rOptimizing 100%\\n'); "
                       "sys.stderr.flush(); sys.exit(7)"]
            with redirect_stdout(console):
                code = suite.run_with_live_log(command, log)
            self.assertEqual(code, 7)
            self.assertIn("\rOptimizing 50%\rOptimizing 100%", console.getvalue())
            self.assertIn("\nOptimizing 50%\nOptimizing 100%", log.read_text())
            self.assertIn("started", log.read_text())

    def test_only_requested_hyperparameters_change(self):
        base = suite.OptimizationConfig()
        suite.resolve_learning_rates(base)
        operational = {"assets_root", "dataset_path", "output_dir", "output_dir_is_explicit",
                       "ground_truth", "enable_metrics", "enable_image_preview"}
        for variant, expected in (
            ("workbench_no_radiance", {"densification_relative_error", "densification_radiance_bias_strength"}),
            ("horse_no_intra_slab", {"intra_slab_depth_weight"}),
        ):
            config = suite.make_config(Path("/dataset"), Path("/output"), Path("/gt"), variant, "both")
            changed = {key for key, value in asdict(config).items() if value != asdict(base)[key]}
            self.assertEqual(changed - operational, expected)
            self.assertGreater(config.depth_distort_weight, 0)
            self.assertGreater(config.normal_consistency_weight, 0)

    def test_final_iteration_only_and_no_training_psnr_substitution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "points_final.ply").write_bytes(b"ply\nelement vertex 123\nend_header\n")
            (root / "geometry_metrics.csv").write_text("iteration,cd\n1000,0.4\n20000,0.2\n")
            config = {"output_dir": directory, "iterations": 20000}
            self.assertEqual(suite.collect_result(config), {
                "primitive_count": 123, "chamfer_distance": 0.2, "held_out_psnr": None})
            config["iterations"] = 30000
            self.assertIsNone(suite.collect_result(config)["chamfer_distance"])

    def test_existing_output_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileExistsError):
                suite.main(["--output-root", directory, "--dry-run"])

    def test_paper_psnr_and_complete_camera_requirement(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            renders = root / "renders"
            renders.mkdir()
            frames = {"frames": [{"camera_name": "camera1"}]}
            (root / "transforms.json").write_text(json.dumps(frames))
            Image.new("RGB", (2, 2), (0, 0, 0)).save(renders / "render_target_camera1.png")
            Image.new("RGB", (2, 2), (255, 255, 255)).save(renders / "render_final_camera1.png")
            config = {"output_dir": directory, "dataset_path": directory}
            result = suite.collect_psnr(config)
            self.assertEqual(result["psnr"], 0.0)
            self.assertEqual(result["psnr_camera_count"], 1)
            frames["frames"].append({"camera_name": "camera2"})
            (root / "transforms.json").write_text(json.dumps(frames))
            with self.assertRaises(ValueError):
                suite.collect_psnr(config)


if __name__ == "__main__":
    unittest.main()

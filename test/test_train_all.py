"""Tests for the sequential launcher. No renderer or training required."""
import contextlib
import io
import json
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import train_all as suite
from config import parse_args


class TrainAllTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.data = root / "input"
        self.output = root / "output"
        self.orb = self.data / "stanford-orb/output"
        self.specular = self.data / "synthetic/specular"
        self.args = ["--dataset-root", str(self.data), "--output-root", str(self.output)]
        self.config = root / "batch.yaml"
        self.config.write_text("spp: 8\nstanford_orb: masked.yaml\nspecular: free.yaml\n")
        # Inverted booleans check that the launcher's dataset policy takes precedence.
        (root / "masked.yaml").write_text("use_opacity_masks: false\nalpha_loss_weight: 0.1\n")
        (root / "free.yaml").write_text("use_opacity_masks: true\nalpha_loss_weight: 0.0005\n"
                                        "alpha_loss_opacity_only: false\n")
        self.batch = self.args + ["--all", "--batch-config", str(self.config)]
        for scene in suite.ORB_SCENES:
            self.make_scene(self.orb / scene, True)
        for scene in suite.SPECULAR_SCENES:
            self.make_scene(self.specular / scene / "visible", False)

    def make_scene(self, path, masked):
        (path / "images/exposure_0ev").mkdir(parents=True)
        (path / "scene.xml").write_text(
            '<scene><sensor id="cam"><film><integer name="height" value="500"/>'
            '<integer name="width" value="500"/></film></sensor></scene>')
        for name in ("points.ply", "gt.ply", "images/exposure_0ev/cam.exr"):
            (path / name).write_bytes(b"fixture")
        if masked:
            (path / "opacity_masks").mkdir()
            (path / "opacity_masks/cam.alpha.npz").write_bytes(b"fixture")

    def dry_run(self, args):
        with patch.object(suite.subprocess, "run") as run, contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(suite.main(args + ["--dry-run"]), 0)
            run.assert_not_called()
        self.assertFalse(self.output.exists())
        return [shlex.split(line) for line in out.getvalue().splitlines() if line]

    def test_all_presets_masks_and_outputs(self):
        commands = self.dry_run(self.batch)
        self.assertEqual(len(commands), 12)
        outputs = set()
        for cmd in commands:
            cfg = parse_args(argv=cmd[3:])
            masked = Path(cfg.dataset_path).is_relative_to(self.orb)
            self.assertEqual(cfg.use_opacity_masks, masked)
            self.assertFalse(cfg.alpha_loss_black_background)
            self.assertEqual(cfg.alpha_loss_opacity_only, not masked)
            self.assertEqual(cfg.renderer_settings.path_samples, 8)
            self.assertEqual(cfg.renderer_settings.adjoint_spp, 8)
            outputs.add(Path(cfg.output_dir))
        self.assertEqual(len(outputs), 12)
        for group in ("stanford_orb", "specular"):
            self.assertIn(self.output / "8spp" / group / "teapot", outputs)

    def test_shared_training_yaml(self):
        self.config.write_text("renderer_settings:\n  path_samples: 12\n  adjoint_spp: 6\n"
                               "alpha_loss_weight: 0.0005\nuse_opacity_masks: false\n")
        orb, spec = self.dry_run(self.batch + ["--scenes", "teapot"])
        a, b = [parse_args(argv=cmd[3:]) for cmd in (orb, spec)]
        self.assertTrue(a.use_opacity_masks)
        self.assertFalse(b.use_opacity_masks)
        self.assertFalse(a.alpha_loss_opacity_only)
        self.assertTrue(b.alpha_loss_opacity_only)
        self.assertEqual(a.alpha_loss_weight, 0.1)
        self.assertEqual(b.alpha_loss_weight, 0.0005)
        for cfg in (a, b):
            self.assertEqual(cfg.renderer_settings.path_samples, 12)
            self.assertEqual(cfg.renderer_settings.adjoint_spp, 6)

    def test_batch_mask_policy_overrides_shared_gradient_setting(self):
        for opacity_only in (True, False):
            self.config.write_text("use_opacity_masks: true\nalpha_loss_weight: 0.1\n"
                                   f"alpha_loss_opacity_only: {opacity_only}\n")
            orb, spec = self.dry_run(self.batch + ["--scenes", "teapot"])
            self.assertFalse(parse_args(argv=orb[3:]).alpha_loss_opacity_only)
            self.assertTrue(parse_args(argv=spec[3:]).alpha_loss_opacity_only)

    def test_spp_config_and_cli(self):
        self.config.write_text(self.config.read_text().replace("spp: 8", "spp: 12"))
        args = self.batch + ["--scenes", "horse"]
        cmd, = self.dry_run(args)
        self.assertEqual(cmd[cmd.index("--forward-spp") + 1], "12")
        commands = self.dry_run(args + ["--spp", "4", "16"])
        self.assertEqual([cmd[cmd.index("--adjoint-spp") + 1] for cmd in commands], ["4", "16"])

    def test_preflight_checks_last_scene_before_launch(self):
        for path in (self.orb / "gnome/opacity_masks/cam.alpha.npz",
                     self.specular / "teapot/visible/images/exposure_0ev/cam.exr"):
            path.unlink()
            with patch.object(suite.subprocess, "run") as run, contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    suite.main(self.batch)
                run.assert_not_called()
            self.assertFalse(self.output.exists())
            path.write_bytes(b"fixture")

    def test_queue_and_frozen_presets(self):
        def train(cmd, **kwargs):
            out = Path(cmd[cmd.index("-o") + 1])
            self.assertEqual(Path(cmd[cmd.index("--config") + 1]).parent, self.output)
            (out / "mesh").mkdir(parents=True)
            for name in ("points_final.ply", "mesh/fuse.ply"):
                (out / name).write_bytes(b"fixture")
            return suite.subprocess.CompletedProcess(cmd, 0)

        with patch.object(suite.subprocess, "run", side_effect=train) as run, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(suite.main(self.batch), 0)
            jobs = json.loads((self.output / "status.json").read_text())
            self.assertEqual(len(jobs), 12)
            self.assertTrue(all(j["state"] == "completed" for j in jobs))
            self.assertTrue(all(j["alpha_loss_opacity_only"] != j["masks"] for j in jobs))
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                suite.main(self.batch)
            self.assertEqual(run.call_count, 12)

    def test_legacy_named_scene(self):
        self.make_scene(self.data / "horse_pbdr", False)
        gt = self.data.parent / "gt"
        gt.mkdir()
        (gt / "horse.ply").write_bytes(b"fixture")
        cmd, = self.dry_run(self.args + ["--scenes", "horse", "--ground-truth-root", str(gt)])
        self.assertIn(str(self.data / "horse_pbdr"), cmd)
        self.assertNotIn("--adjoint-spp", cmd)


if __name__ == "__main__":
    unittest.main()

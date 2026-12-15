import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import train_all as suite


class TrainAllTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.datasets = self.root / "datasets"
        self.output = self.root / "output"
        self.args = ["--dataset-root", str(self.datasets), "--output-root", str(self.output)]
        for name in suite.DEFAULT_DATASETS:
            dataset = self.datasets / f"{name}_pbdr"
            (dataset / "images").mkdir(parents=True)
            (dataset / "scene.xml").write_text('<scene><sensor id="camera"/></scene>')
            (dataset / "points.ply").write_text("initialization")
            (dataset / "images/camera.exr").write_text("image")

    def test_four_sequential_runs_use_defaults_and_disable_slab(self):
        commands = []

        def train(command, **kwargs):
            commands.append(command)
            self.assertNotIn("stdout", kwargs)  # Preserve live terminal/tqdm output.
            run = Path(command[command.index("-o") + 1])
            run.mkdir()
            (run / "points_final.ply").write_text("ply\nelement vertex 10\nend_header\n")
            return type("Result", (), {"returncode": 0})()

        with patch.object(suite.subprocess, "run", side_effect=train), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(suite.main(self.args), 0)
        self.assertEqual([Path(c[c.index("-s") + 1]).name for c in commands],
                         ["teapot_pbdr", "dragon_pbdr", "plant_pbdr", "horse_pbdr"])
        for command in commands:
            self.assertEqual(command[command.index("--intra-slab-depth-weight") + 1], "0")
            self.assertNotIn("--adjoint-spp", command)
            self.assertNotIn("--iterations", command)
        saved = json.loads((self.output / "summary.json").read_text())
        self.assertTrue(all(s["status"] == "completed" for s in saved["scenes"].values()))

    def test_dry_run_and_incomplete_dataset_never_launch_or_write(self):
        with patch.object(suite.subprocess, "run") as run, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(suite.main(self.args + ["--dry-run"]), 0)
            (self.datasets / "horse_pbdr/images/camera.exr").unlink()
            self.assertEqual(suite.main(self.args + ["--dry-run"]), 1)
            with self.assertRaises(FileNotFoundError):
                suite.main(self.args)
            run.assert_not_called()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()

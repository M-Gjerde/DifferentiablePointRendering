"""Effective SPP recording and checkpoint inheritance, without a renderer."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from config import OptimizationConfig, RendererSettingsConfig, parse_args
from io_utils import save_run_config


class RunConfigSamplingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.dataset = self.root / "dataset"
        (self.dataset / "images").mkdir(parents=True)
        (self.dataset / "scene.xml").write_text("<scene/>")
        (self.dataset / "points.ply").write_text("initial point cloud")

    def save(self, samples, override=None):
        run = self.root / "run"
        (run / "points").mkdir(parents=True, exist_ok=True)
        (run / "points/iter_00100_points.ply").write_text("saved point cloud")
        config = OptimizationConfig(
            dataset_path=self.dataset, scene_xml=str(self.dataset / "scene.xml"),
            pointcloud_ply=str(self.dataset / "points.ply"), output_dir=run,
            output_dir_is_explicit=True, adjoint_spp=override,
        )
        renderer = RendererSettingsConfig(adjoint_passes=samples)
        with contextlib.redirect_stdout(io.StringIO()):
            save_run_config(run, config, renderer, run.name)
        return run, config, json.loads((run / "run_config.json").read_text())

    def resume(self, run, *extra):
        command = ["main.py", "--checkpoint", str(run), "--iterations", "200",
                   "-o", str(self.root / "resumed"), *extra]
        with patch.object(sys, "argv", command), contextlib.redirect_stdout(io.StringIO()):
            return parse_args()

    def test_settings_value_is_recorded_without_mutating_optional_override(self):
        for samples in (4, 12, 16):
            with self.subTest(samples=samples):
                run, config, saved = self.save(samples)
                self.assertEqual(saved["optimization_config"]["adjoint_spp"], samples)
                self.assertEqual(saved["renderer_settings"]["adjoint_passes"], samples)
                self.assertIsNone(config.adjoint_spp)
                self.assertEqual(self.resume(run).adjoint_spp, samples)

    def test_resolved_explicit_override_is_recorded(self):
        _, config, saved = self.save(8, override=8)
        self.assertEqual(saved["optimization_config"]["adjoint_spp"], 8)
        self.assertEqual(saved["renderer_settings"]["adjoint_passes"], 8)
        self.assertEqual(config.adjoint_spp, 8)

    def test_legacy_null_or_missing_override_inherits_recorded_renderer_value(self):
        run, _, saved = self.save(7)
        for missing in (False, True):
            with self.subTest(missing=missing):
                if missing:
                    saved["optimization_config"].pop("adjoint_spp")
                else:
                    saved["optimization_config"]["adjoint_spp"] = None
                (run / "run_config.json").write_text(json.dumps(saved))
                self.assertEqual(self.resume(run).adjoint_spp, 7)
        # Inspecting/resuming old metadata does not rewrite the source run.
        self.assertNotIn("adjoint_spp", json.loads((run / "run_config.json").read_text())["optimization_config"])

    def test_cli_override_wins_over_legacy_renderer_settings(self):
        run, _, saved = self.save(7)
        saved["optimization_config"]["adjoint_spp"] = None
        (run / "run_config.json").write_text(json.dumps(saved))
        self.assertEqual(self.resume(run, "--adjoint-spp", "2").adjoint_spp, 2)

    def test_legacy_run_without_sampling_metadata_does_not_invent_a_value(self):
        run, _, saved = self.save(7)
        saved["optimization_config"]["adjoint_spp"] = None
        del saved["renderer_settings"]["adjoint_passes"]
        (run / "run_config.json").write_text(json.dumps(saved))
        self.assertIsNone(self.resume(run).adjoint_spp)


if __name__ == "__main__":
    unittest.main()

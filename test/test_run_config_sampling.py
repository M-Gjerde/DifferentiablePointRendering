"""Effective SPP recording and checkpoint inheritance, without a renderer."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from config import OptimizationConfig, RendererSettingsConfig, parse_args
from io_utils import save_run_config
from run_config import load_run_config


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
            output_dir_is_explicit=True,
            renderer_settings=RendererSettingsConfig(adjoint_spp=samples if override is None else override),
        )
        with contextlib.redirect_stdout(io.StringIO()):
            save_run_config(run, config, run.name)
        return run, config, load_run_config(run)

    def legacy(self, samples):
        # Generate the old JSON layout in a separate directory so YAML cannot shadow it.
        _, _, saved = self.save(samples)
        run = self.root / "legacy"
        (run / "points").mkdir(parents=True)
        (run / "points/iter_00100_points.ply").write_text("saved point cloud")
        saved.pop("renderer_config")
        effective = saved["renderer_settings"]
        effective["adjoint_passes"] = effective.pop("adjoint_spp")
        saved["optimization_config"].pop("prune_near_frustum")
        return run, saved

    def resume(self, run, *extra):
        command = ["--checkpoint", str(run), "--iterations", "200",
                   "-o", str(self.root / "resumed"), *extra]
        with contextlib.redirect_stdout(io.StringIO()):
            return parse_args(argv=command)

    def test_requested_and_effective_sample_counts_are_recorded(self):
        for samples in (4, 12, 16):
            with self.subTest(samples=samples):
                run, config, saved = self.save(samples)
                self.assertEqual(saved["renderer_config"]["adjoint_spp"], samples)
                self.assertEqual(saved["renderer_settings"]["adjoint_spp"], samples)
                self.assertEqual(config.renderer_settings.adjoint_spp, samples)
                self.assertEqual(self.resume(run).renderer_settings.adjoint_spp, samples)

    def test_resolved_explicit_override_is_recorded(self):
        _, config, saved = self.save(4, override=8)
        self.assertEqual(saved["renderer_config"]["adjoint_spp"], 8)
        self.assertEqual(saved["renderer_settings"]["adjoint_spp"], 8)
        self.assertEqual(config.renderer_settings.adjoint_spp, 8)

    def test_legacy_null_or_missing_override_inherits_recorded_renderer_value(self):
        run, saved = self.legacy(7)
        for missing in (False, True):
            with self.subTest(missing=missing):
                if missing:
                    saved["optimization_config"].pop("adjoint_spp")
                else:
                    saved["optimization_config"]["adjoint_spp"] = None
                (run / "run_config.json").write_text(json.dumps(saved))
                cfg = self.resume(run)
                self.assertEqual(cfg.renderer_settings.adjoint_spp, 7)
                self.assertEqual(cfg.prune_near_frustum, 0.)
        # Inspecting/resuming old metadata does not rewrite the source run.
        self.assertNotIn("adjoint_spp", json.loads((run / "run_config.json").read_text())["optimization_config"])

    def test_cli_override_wins_over_legacy_renderer_settings(self):
        run, saved = self.legacy(7)
        saved["optimization_config"]["adjoint_spp"] = None
        (run / "run_config.json").write_text(json.dumps(saved))
        cfg = self.resume(run, "--adjoint-spp", "2", "--prune-near-frustum")
        self.assertEqual(cfg.renderer_settings.adjoint_spp, 2)
        self.assertIsNone(cfg.prune_near_frustum)

    def test_near_frustum_depth_survives_reload_and_resume(self):
        run, cfg, saved = self.save(4)
        self.assertIsNone(saved["optimization_config"]["prune_near_frustum"])
        for value in (None, .125, 0.):
            with self.subTest(value=value):
                cfg.prune_near_frustum = value
                save_run_config(run, cfg, run.name)
                preset = parse_args(argv=["--config", str(run / "run_config.yaml")])
                self.assertEqual(preset.prune_near_frustum, value)
                self.assertEqual(self.resume(run).prune_near_frustum, value)
                self.assertEqual(self.resume(run, "--prune-near-frustum", ".2").prune_near_frustum, .2)

    def test_legacy_near_frustum_switch_is_never_a_one_unit_threshold(self):
        run, saved = self.legacy(4)
        for flag, expected in ((True, None), (False, 0.)):
            with self.subTest(flag=flag):
                saved["optimization_config"]["prune_near_frustum"] = flag
                (run / "run_config.json").write_text(json.dumps(saved))
                self.assertEqual(self.resume(run).prune_near_frustum, expected)

    def test_legacy_run_without_sampling_metadata_uses_historical_default(self):
        run, saved = self.legacy(7)
        saved["optimization_config"]["adjoint_spp"] = None
        del saved["renderer_settings"]["adjoint_passes"]
        (run / "run_config.json").write_text(json.dumps(saved))
        self.assertEqual(self.resume(run).renderer_settings.adjoint_spp, 4)


if __name__ == "__main__":
    unittest.main()

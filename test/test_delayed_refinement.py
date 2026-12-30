"""CPU checks for the optional camera-relative densification schedule."""

import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import yaml

from config import OptimizationConfig, parse_args
from io_utils import save_run_config
from run_config import RUN_CONFIG_FILENAME, load_run_config, write_run_config
from training import configure_surfel_sizes
from training_helpers import DelayedRefinement, cloning_max_scale_for_config, maybe_make_prune_indices


GGX = Path(__file__).resolve().parents[1] / "config/ggx_bounded_relative_default.yaml"


def camera(x, fx, fy):
    transform = np.eye(4)
    transform[0, 3] = -x
    return SimpleNamespace(fx=fx, fy=fy, world_to_camera=transform)


class DelayedRefinementTests(unittest.TestCase):
    def test_preset_cli_and_checkpoint(self):
        args = ["--config", str(GGX)]
        defaults = OptimizationConfig()
        self.assertTrue(defaults.densification_delayed_refinement)
        self.assertEqual(defaults.delayed_refinement_window(15000), (5000, 10000))
        self.assertNotIn("min_surfel_scale_fraction", yaml.safe_load(GGX.read_text()))
        original = parse_args(argv=args)
        self.assertTrue(original.densification_delayed_refinement)
        self.assertEqual(original.delayed_refinement_window(30000), (7000, 15000))
        self.assertEqual(original.inactive_transport_min_score_end, .3125)
        enabled = parse_args(argv=["--densification-delayed-refinement", "--iterations", "15000"])
        self.assertTrue(enabled.densification_delayed_refinement)
        fixed = parse_args(argv=args + ["--no-densification-delayed-refinement"])
        self.assertFalse(fixed.densification_delayed_refinement)
        self.assertEqual(fixed.renderer_settings.as_dict(fixed), original.renderer_settings.as_dict(original))
        with TemporaryDirectory() as tmp:
            save_run_config(Path(tmp), enabled, "test")
            saved = ["--config", str(Path(tmp) / RUN_CONFIG_FILENAME)]
            self.assertTrue(parse_args(argv=saved).densification_delayed_refinement)
            self.assertFalse(parse_args(argv=saved + ["--no-densification-delayed-refinement"])
                             .densification_delayed_refinement)
            (Path(tmp) / "points_final.ply").write_text("ply\n")
            resumed = parse_args(argv=["--checkpoint", tmp, "--iterations", "30000"])
            self.assertTrue(resumed.densification_delayed_refinement)
            self.assertEqual((resumed.resume_iteration_offset, resumed.iterations), (15000, 15000))

    def test_legacy_transport_thresholds_convert_once_for_presets_and_checkpoints(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            save_run_config(run, OptimizationConfig(output_dir=run, iterations=10), "test")
            saved = load_run_config(run)
            self.assertEqual(saved.pop("transport_score_unit"), "per_view")
            saved["optimization_config"].update(inactive_transport_min_score=5.,
                                                 inactive_transport_min_score_start=10.,
                                                 inactive_transport_min_score_end=None)
            write_run_config(run, saved)
            (run / "points_final.ply").write_text("ply\n")
            for args in (["--config", str(run / RUN_CONFIG_FILENAME)],
                         ["--checkpoint", tmp, "--iterations", "20"]):
                restored = parse_args(argv=args)
                self.assertEqual(restored.inactive_transport_min_score, .3125)
                self.assertEqual(restored.inactive_transport_min_score_start, .625)
                self.assertIsNone(restored.inactive_transport_min_score_end)
            self.assertEqual(load_run_config(run), saved)
            save_run_config(run, restored, "test")
            reread = parse_args(argv=["--config", str(run / RUN_CONFIG_FILENAME)])
            self.assertEqual(reread.inactive_transport_min_score, .3125)
            self.assertEqual(reread.inactive_transport_min_score_start, .625)

    def test_old_snapshots_keep_their_resolved_area(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            cfg = OptimizationConfig(output_dir=run, min_surfel_area=.00007854)
            save_run_config(run, cfg, "test")
            saved = load_run_config(run)
            self.assertNotIn("min_surfel_scale_fraction", saved["optimization_config"])
            saved["optimization_config"].pop("densification_delayed_refinement")
            saved["optimization_config"]["min_surfel_scale_fraction"] = .000657665
            write_run_config(run, saved)
            (run / "points_final.ply").write_text("ply\n")
            for args in (["--config", str(run / RUN_CONFIG_FILENAME)],
                         ["--checkpoint", tmp, "--iterations", "30001"]):
                with self.subTest(args=args):
                    restored = parse_args(argv=args)
                    self.assertFalse(restored.densification_delayed_refinement)
                    self.assertEqual(restored.min_surfel_area, cfg.min_surfel_area)
                    self.assertFalse(hasattr(restored, "min_surfel_scale_fraction"))

    def test_custom_window_and_checkpoint(self):
        args = ["--densification-delayed-refinement-start-iteration", "4000",
                "--densification-delayed-refinement-end-iteration", "12000"]
        cfg = parse_args(argv=args + ["--iterations", "8000"])
        schedule = DelayedRefinement.from_cameras(8., [camera(0, 1600, 1600)], 30000)
        for step, blend in [(0, 0), (4000, 0), (6000, .15625), (8000, .5), (12000, 1), (20000, 1)]:
            active = schedule.at(cfg, step)
            self.assertAlmostEqual(active.densification_scale_min, .01 * .5 ** blend)
            self.assertAlmostEqual(active.inactive_transport_min_score, .625 * .25 ** blend)
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            save_run_config(run, cfg, "test")
            saved = ["--config", str(run / RUN_CONFIG_FILENAME)]
            self.assertEqual(parse_args(argv=saved).delayed_refinement_window(30000), (4000, 12000))
            changed = parse_args(argv=saved + ["--densification-delayed-refinement-start-iteration", "0"])
            self.assertEqual(changed.delayed_refinement_window(30000), (0, 12000))
            (run / "points_final.ply").write_text("ply\n")
            resumed = parse_args(argv=["--checkpoint", tmp, "--iterations", "30000"])
            self.assertEqual(resumed.resume_iteration_offset, 8000)
            self.assertEqual(resumed.delayed_refinement_window(30000), (4000, 12000))
            cameras = {"a": camera(-1, 1600, 1600), "b": camera(1, 1600, 1600)}
            resumed.output_dir = run
            with patch("extract_mesh.load_scene_xml_cameras", return_value=cameras):
                configure_surfel_sizes(resumed, list(cameras), 30000)
            policy = json.loads((run / "densification_size_policy.json").read_text())
            self.assertEqual(policy["delayed_refinement"]["start_iteration"], 4000)
            self.assertEqual(policy["delayed_refinement"]["end_iteration"], 12000)
            self.assertAlmostEqual(policy["densification_scale_min"], 1.1 * .00125 / math.sqrt(2))

    def test_refinement_endpoints(self):
        for start, end in [(-1, 100), (0, -1), (4000, 4000), (5000, 4000), (False, 100)]:
            with self.subTest(start=start, end=end), self.assertRaisesRegex(ValueError, "Delayed refinement"):
                OptimizationConfig(densification_delayed_refinement_start_iteration=start,
                                   densification_delayed_refinement_end_iteration=end).validate()
        cfg = OptimizationConfig(densification_delayed_refinement_start_iteration=4000)
        self.assertEqual(cfg.delayed_refinement_window(30000), (4000, 20000))
        cfg = OptimizationConfig(densification_delayed_refinement_end_iteration=12000)
        self.assertEqual(cfg.delayed_refinement_window(30000), (10000, 12000))

    def test_transport_scores_are_independent_of_size_and_survive_resume(self):
        schedule = DelayedRefinement.from_cameras(8., [camera(0, 1600, 1600)], 30000)
        cfg = parse_args(argv=["--iterations", "15000", "--inactive-transport-min-score-start", "8",
                               "--inactive-transport-min-score-end", "4"])
        for step, expected in ((0, 8), (10000, 8), (15000, math.sqrt(32)), (20000, 4), (30000, 4)):
            active = schedule.at(cfg, step)
            self.assertAlmostEqual(active.inactive_transport_min_score, expected)
            self.assertEqual(active.densification_scale_min,
                             schedule.at(OptimizationConfig(), step).densification_scale_min)
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            save_run_config(run, cfg, "test")
            (run / "points_final.ply").write_text("ply\n")
            resumed = parse_args(argv=["--checkpoint", tmp, "--iterations", "30000"])
            self.assertEqual(schedule.transport_limits(resumed), (8, 4))
            self.assertAlmostEqual(schedule.at(resumed, resumed.resume_iteration_offset).inactive_transport_min_score,
                                   math.sqrt(32))
            saved = ["--config", str(run / RUN_CONFIG_FILENAME)]
            self.assertEqual(schedule.transport_limits(parse_args(argv=saved)), (8, 4))
            auto = parse_args(argv=saved + ["--inactive-transport-min-score-end", "auto"])
            self.assertEqual(schedule.transport_limits(auto), (8, 2))

    def test_transport_zero_and_constant_limits(self):
        schedule = DelayedRefinement.from_cameras(8., [camera(0, 1600, 1600)], 30000)
        for first, last in [(0., 8.), (8., 0.), (5., 5.), (0., 0.)]:
            cfg = OptimizationConfig(inactive_transport_min_score_start=first, inactive_transport_min_score_end=last)
            values = [schedule.at(cfg, step).inactive_transport_min_score for step in (0, 15000, 30000)]
            self.assertEqual(values, [first, (first + last) / 2, last])
            cfg.inactive_transport_min_score = 0.
            self.assertEqual(schedule.transport_limits(cfg), (0., 0.))
            self.assertEqual(schedule.at(cfg, 15000).inactive_transport_min_score, 0.)

    def test_invalid_transport_limits(self):
        for name in ("inactive_transport_min_score_start", "inactive_transport_min_score_end"):
            for value in (-1., math.inf, math.nan):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    OptimizationConfig(**{name: value}).validate()

    def test_middle_third_and_pruning_decisions(self):
        # The preset sets explicit endpoints. Exercise the automatic schedule here.
        config = parse_args(argv=["--densification-delayed-refinement"])
        schedule = DelayedRefinement.from_cameras(8.0, [camera(0, 800, 3200)], 30000)
        for step, blend in [(0, 0), (10000, 0), (12500, .15625), (15000, .5), (20000, 1), (30000, 1)]:
            with self.subTest(step=step):
                active = schedule.at(config, step)
                radius = .01 * .5 ** blend
                self.assertAlmostEqual(active.densification_scale_min, radius)
                self.assertAlmostEqual(active.min_surfel_area, math.pi * radius ** 2)
                self.assertAlmostEqual(cloning_max_scale_for_config(active, 8), 4 * radius)
                self.assertAlmostEqual(active.inactive_transport_min_score, .625 * .25 ** blend)
                self.assertEqual(active.densification_grad_abs_min_final, config.densification_grad_abs_min_final)
                self.assertEqual(active.min_surfel_opacity, config.min_surfel_opacity)
        self.assertEqual(config.densification_scale_min, 0)
        for step, expected in [(10000, [0]), (20000, [])]:
            _, _, pruned = maybe_make_prune_indices(
                step, schedule.at(config, step), torch.tensor([[.007, .007], [.02, .02]]),
                torch.ones(2), torch.ones(2, dtype=torch.bool), 0, 100,
            )
            self.assertEqual(pruned, expected)

    def test_training_subset_and_resume_use_the_global_clock(self):
        cameras = {"a": camera(-1, 1200, 1200), "b": camera(1, 2000, 2000),
                   "held_out": camera(999, 300, 300)}
        with TemporaryDirectory() as tmp, patch("extract_mesh.load_scene_xml_cameras", return_value=cameras):
            cfg = OptimizationConfig(output_dir=Path(tmp), iterations=15000, resume_iteration_offset=15000,
                                     densification_delayed_refinement=True,
                                     use_position_lr_scene_scale=False, densification_use_cloning=False,
                                     inactive_transport_min_score=0)
            extent, schedule = configure_surfel_sizes(cfg, ["a", "b"], cfg.iterations + cfg.resume_iteration_offset)
            self.assertAlmostEqual(extent, 1.1)
            self.assertEqual(schedule.median_focal_pixels, 1600)
            policy = json.loads((Path(tmp) / "densification_size_policy.json").read_text())
            self.assertAlmostEqual(policy["densification_scale_min"], 1.1 * .00125 / math.sqrt(2))
            self.assertIsNone(policy["clone_max_scale"])
            self.assertEqual(policy["delayed_refinement"]["final_transport_min_score"], 0)
            self.assertNotIn("min_surfel_scale_fraction", policy)
            self.assertEqual(cfg.densification_scale_min, 0)

    def test_scale_invariance_and_focal_bounds(self):
        cfg = OptimizationConfig(densification_delayed_refinement=True)
        for f, fraction in [(400, .00125), (1600, 1 / 1600), (4000, .0005)]:
            for extent in (.1, 100.0):
                schedule = DelayedRefinement.from_cameras(extent, [camera(0, f, f)], 900)
                self.assertAlmostEqual(schedule.at(cfg, 600).densification_scale_min, fraction * extent)
        for f in (0, -1, math.inf, math.nan):
            with self.assertRaises(ValueError):
                DelayedRefinement.from_cameras(1, [camera(0, f, f)], 900)

    def test_disabled_keeps_fixed_pruning_clone_and_split_settings(self):
        cameras = {"a": camera(-1, 0, 0), "b": camera(1, 0, 0)}
        with TemporaryDirectory() as tmp, patch("extract_mesh.load_scene_xml_cameras", return_value=cameras):
            cfg = parse_args(argv=["--config", str(GGX), "--no-densification-delayed-refinement",
                                   "--min-surfel-area", ".0004", "--densification-scale-min", ".003"])
            cfg.output_dir = Path(tmp)
            extent, schedule = configure_surfel_sizes(cfg, list(cameras), cfg.iterations)
            self.assertIsNone(schedule)
            self.assertEqual(cfg.min_surfel_area, .0004)
            self.assertEqual(cfg.densification_scale_min, .003)
            self.assertEqual(cfg.inactive_transport_min_score, .3125)
            self.assertEqual(cloning_max_scale_for_config(cfg, extent), extent * cfg.densification_clone_scale_fraction)

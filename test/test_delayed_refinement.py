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


GGX = Path(__file__).resolve().parents[1] / "config/ggx_default.yaml"


def camera(x, fx, fy):
    transform = np.eye(4)
    transform[0, 3] = -x
    return SimpleNamespace(fx=fx, fy=fy, world_to_camera=transform)


class DelayedRefinementTests(unittest.TestCase):
    def test_preset_cli_and_checkpoint(self):
        args = ["--config", str(GGX)]
        self.assertFalse(OptimizationConfig().densification_delayed_refinement)
        self.assertNotIn("min_surfel_scale_fraction", yaml.safe_load(GGX.read_text()))
        original = parse_args(argv=args)
        self.assertTrue(original.densification_delayed_refinement)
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

    def test_middle_third_and_pruning_decisions(self):
        config = parse_args(argv=["--config", str(GGX), "--densification-delayed-refinement"])
        schedule = DelayedRefinement.from_cameras(8.0, [camera(0, 800, 3200)], 30000)
        for step, blend in [(0, 0), (10000, 0), (12500, .15625), (15000, .5), (20000, 1), (30000, 1)]:
            with self.subTest(step=step):
                active = schedule.at(config, step)
                radius = .01 * .5 ** blend
                self.assertAlmostEqual(active.densification_scale_min, radius)
                self.assertAlmostEqual(active.min_surfel_area, math.pi * radius ** 2)
                self.assertAlmostEqual(cloning_max_scale_for_config(active, 8), 4 * radius)
                self.assertAlmostEqual(active.inactive_transport_min_score, 10 * .25 ** blend)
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
            self.assertEqual(cfg.inactive_transport_min_score, 5)
            self.assertEqual(cloning_max_scale_for_config(cfg, extent), extent * cfg.densification_clone_scale_fraction)

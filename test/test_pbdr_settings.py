"""Configuration and transport regressions. Put the current build and python/ on PYTHONPATH."""

from contextlib import chdir, redirect_stderr
from dataclasses import asdict
from io import StringIO
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
import yaml

from config import OptimizationConfig, RendererSettingsConfig, parse_args
from config_checkpoint import saved_renderer_settings
from io_utils import save_gaussians_to_ply, save_run_config
from run_config import RUN_CONFIG_FILENAME, load_run_config


RETIRED = {
    "photons", "bounces", "forward_passes", "direct_roulette_start",
    "adjoint_shadow_rays", "adjoint_shadow_path_rays", "enable_adjoint_shadow_rays",
    "adjoint_q_reflect", "adjoint_q_null", "adjoint_opacity_sampling", "adjoint_opacity_uniform_mix",
    "adjoint_primary_slab_cache", "adjoint_primary_sample_coalescing",
    "primal_shadow_rays", "gather_passes", "adjoint_passes", "seed",
}


def parse(*args):
    return parse_args(argv=list(args))


class ConfigurationTests(unittest.TestCase):
    def test_absolute_gradient_opt_in_and_restore(self):
        baseline = parse()
        cfg = parse("--densification-abs-gradient")
        self.assertFalse(baseline.densification_abs_gradient)
        self.assertEqual(asdict(cfg), dict(asdict(baseline), densification_abs_gradient=True))
        with TemporaryDirectory() as tmp:
            save_run_config(Path(tmp), cfg, "test")
            saved = ["--config", str(Path(tmp) / RUN_CONFIG_FILENAME)]
            self.assertTrue(parse(*saved).densification_abs_gradient)
            self.assertFalse(parse(*saved, "--no-densification-abs-gradient").densification_abs_gradient)
            (Path(tmp) / "points_final.ply").write_text("ply\n")
            self.assertTrue(parse("--checkpoint", tmp, "--iterations", "31000").densification_abs_gradient)
        cfg.densification_image_space = False
        with self.assertRaisesRegex(ValueError, "requires --densification-image-space"):
            cfg.validate()
        cfg.densification_image_space = True
        for spp in (8, 9, 16, 17, 32):
            cfg.renderer_settings.adjoint_spp = spp
            cfg.validate()
        cfg.renderer_settings.adjoint_spp = 33
        with self.assertRaisesRegex(ValueError, "grouped path replay"):
            cfg.validate()

    def test_absolute_gradient_yaml_toggle(self):
        with TemporaryDirectory() as tmp:
            preset = Path(tmp) / "densification.yaml"
            args = ["--config", str(preset)]
            for enabled in (True, False):
                preset.write_text(
                    f"densification_absgrad: {str(enabled).lower()}\n"
                    "densification_grad_abs_min: 0.00010\n"
                    "densification_grad_abs_min_final: 0.00015\n"
                )
                cfg = parse(*args)
                self.assertIs(cfg.densification_abs_gradient, enabled)
                self.assertEqual((cfg.densification_grad_abs_min, cfg.densification_grad_abs_min_final),
                                 (0.00010, 0.00015))
                flag = "--no-densification-absgrad" if enabled else "--densification-absgrad"
                self.assertEqual(asdict(parse(*args, flag)), dict(asdict(cfg), densification_abs_gradient=not enabled))

            preset.write_text("densification_absgrad: true\ndensification_abs_gradient: false\n")
            with redirect_stderr(StringIO()) as errors, self.assertRaises(SystemExit):
                parse(*args)
            self.assertIn("specify only one", errors.getvalue())

    def test_absolute_gradient_uses_visible_views_regardless_of_signed_direction(self):
        import torch
        from training_helpers import position_densification_snapshot_statistics, update_densification_statistics

        # A cancelled direction and a purely normal direction both retain the
        # full AbsGrad score. Camera 1 sees only the first surfel, with zero loss.
        scores = np.zeros((2, 1), np.float32)
        counts = np.zeros_like(scores)
        directions = np.zeros((2, 3), np.float32)
        camera_sum = np.zeros((2, 2), np.float32)
        mask = torch.ones(2, dtype=torch.bool)
        update_densification_statistics(
            1, 200, 0, 0, scores, counts, directions,
            torch.tensor([[1., 0., 0., 0.]] * 2), mask,
            np.array([[[0., 0., 0.], [0., 0., 0.]], [[0., 0., -1.], [1., 0., 0.]]]),
            np.array([[True, True], [True, False]]), camera_sum=camera_sum,
            densification_downweight_normal_gradients=True, densification_image_space=True,
            densification_abs_gradient=True, densify_image_grad_per_camera_np=np.array(
                [[[3., 4., 0.], [0., 0., 0.]], [[3., 4., 0.], [6., 8., 0.]]]))
        np.testing.assert_array_equal(scores[:, 0], [5., 5.])
        np.testing.assert_array_equal(counts[:, 0], [2., 1.])
        np.testing.assert_array_equal(camera_sum, [[5., 0.], [5., 0.]])
        np.testing.assert_array_equal(directions, [[0., 0., 0.], [0., 0., -1.]])
        mean, _, _ = position_densification_snapshot_statistics(scores, counts, mask, 1.)
        np.testing.assert_array_equal(mean, [2.5, 5.])

    def test_explicit_opacity_masks_only_set_coverage(self):
        from losses import camera_loss_targets

        rgb = np.array([[[0, 0, 0], [1, 2, 3], [0, 0, 0]]], dtype=np.float32)
        images = {"camera": rgb}
        with TemporaryDirectory() as tmp:
            masks = Path(tmp)
            path = masks / "camera.alpha.npz"
            def pack():
                return camera_loss_targets(images, black_background=False, opacity_mask_dir=masks)["camera"]

            for bad in (None, [[0]], [[0, 1, np.nan]], [[0, 1, 2]], [[-1, 1, 0]]):
                if bad is not None:
                    np.savez(path, coverage=bad)
                with self.assertRaisesRegex(ValueError, "camera.alpha.npz"):
                    pack()
            np.savez(path, coverage=[[1, 0, .25]])
            packed = pack()
            np.testing.assert_array_equal(packed[..., :3], rgb)
            np.testing.assert_array_equal(packed[..., 3], [[1, 0, .25]])
            self.assertTrue(packed.flags.c_contiguous)
            self.assertEqual(packed.dtype, np.float32)
            self.assertIs(camera_loss_targets(images, black_background=False), images)

    def test_opacity_masks_opt_in_and_checkpoint(self):
        args = ["--alpha-loss-weight", "0.1"]
        self.assertFalse(parse(*args).use_opacity_masks)
        cfg = parse(*args, "--use-opacity-masks")
        self.assertTrue(cfg.use_opacity_masks)
        self.assertTrue(cfg.alpha_loss_opacity_only)
        self.assertTrue(cfg.alpha_loss_beta_gradients)
        cfg = parse(*args, "--use-opacity-masks", "--no-alpha-loss-opacity-only",
                    "--no-alpha-loss-beta-gradients")
        self.assertFalse(cfg.alpha_loss_opacity_only)
        self.assertFalse(cfg.alpha_loss_beta_gradients)
        for conflict in (["--alpha-loss-black-background"], ["--alpha-loss-weight", "0"]):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                parse(*args, "--use-opacity-masks", *conflict)
        with TemporaryDirectory() as tmp:
            save_run_config(Path(tmp), cfg, "test")
            saved = parse("--config", str(Path(tmp) / RUN_CONFIG_FILENAME))
            self.assertTrue(saved.use_opacity_masks)
            self.assertFalse(saved.alpha_loss_opacity_only)
            self.assertFalse(saved.alpha_loss_beta_gradients)
            (Path(tmp) / "points_final.ply").write_text("ply\n")
            resume = ["--checkpoint", tmp, "--iterations", str(cfg.iterations + 1)]
            resumed = parse(*resume)
            self.assertTrue(resumed.use_opacity_masks)
            self.assertFalse(resumed.alpha_loss_opacity_only)
            self.assertFalse(resumed.alpha_loss_beta_gradients)
            self.assertTrue(parse(*resume, "--alpha-loss-beta-gradients").alpha_loss_beta_gradients)
            self.assertFalse(parse(*resume, "--no-use-opacity-masks").use_opacity_masks)

    def test_black_background_only_changes_implicit_coverage(self):
        from losses import camera_loss_targets

        rgb = np.array([[[0, 0, 0], [0, 1.e-10, 0], [3, 0, 0], [-.1, 0, 0]]], dtype=np.float32)
        explicit = np.full((1, 4, 4), .25, dtype=np.float32)
        images = {"rgb": rgb, "rgba": explicit}
        self.assertIs(camera_loss_targets(images, black_background=False), images)
        packed = camera_loss_targets(images, black_background=True)
        self.assertIs(packed["rgba"], explicit)
        np.testing.assert_array_equal(packed["rgb"][..., :3], rgb)
        np.testing.assert_array_equal(packed["rgb"][..., 3], [[0, 1, 1, 0]])
        self.assertTrue(packed["rgb"].flags.c_contiguous)
        self.assertEqual(packed["rgb"].dtype, np.float32)
        self.assertEqual(images["rgb"].shape, (1, 4, 3))

    def test_black_background_training_preset_and_checkpoint(self):
        preset = Path(__file__).resolve().parents[1] / "config/ggx_bounded_relative_default.yaml"
        args = ["--config", str(preset)]
        self.assertFalse(parse(*args).alpha_loss_black_background)
        cfg = parse(*args, "--alpha-loss-black-background")
        with TemporaryDirectory() as tmp:
            save_run_config(Path(tmp), cfg, "test")
            self.assertTrue(parse("--config", str(Path(tmp) / RUN_CONFIG_FILENAME)).alpha_loss_black_background)
            (Path(tmp) / "points_final.ply").write_text("ply\n")
            resume = ["--checkpoint", tmp, "--iterations", str(cfg.iterations + 1)]
            self.assertTrue(parse(*resume).alpha_loss_black_background)
            self.assertFalse(parse(*resume, "--no-alpha-loss-black-background").alpha_loss_black_background)
            old = load_run_config(Path(tmp))
            del old["optimization_config"]["alpha_loss_black_background"]
            (Path(tmp) / RUN_CONFIG_FILENAME).write_text(yaml.safe_dump(old))
            self.assertFalse(parse(*resume).alpha_loss_black_background)

    def test_slab_normal_training_override_and_restore(self):
        preset = Path(__file__).resolve().parents[1] / "config/ggx_bounded_relative_default.yaml"
        cfg = parse("--config", str(preset), "--ggx-slab-shading-normal")
        original = parse("--config", str(preset))
        self.assertFalse(RendererSettingsConfig().ggx_slab_shading_normal)
        baseline = original.renderer_settings.as_dict(original)
        self.assertFalse(baseline["ggx_slab_shading_normal"])
        self.assertEqual(cfg.renderer_settings.as_dict(cfg), dict(baseline, ggx_slab_shading_normal=True))
        with TemporaryDirectory() as tmp:
            save_run_config(Path(tmp), cfg, "test")
            run = load_run_config(Path(tmp))
            self.assertTrue(saved_renderer_settings(run)["ggx_slab_shading_normal"])
            self.assertTrue(parse("--config", str(Path(tmp) / RUN_CONFIG_FILENAME)).renderer_settings.ggx_slab_shading_normal)
            self.assertFalse(parse("--config", str(Path(tmp) / RUN_CONFIG_FILENAME),
                                   "--no-ggx-slab-shading-normal").renderer_settings.ggx_slab_shading_normal)
        for key, value in (("integrator", "hybrid"), ("surfel_bsdf", "lambertian")):
            bad = RendererSettingsConfig(ggx_slab_shading_normal=True, **{key: value})
            with self.assertRaisesRegex(ValueError, "ggx-slab-shading-normal"):
                bad.as_dict(cfg)

    def test_grazing_slab_limit_and_saved_config(self):
        key = "local_layer_min_view_cosine"
        self.assertEqual(RendererSettingsConfig().local_layer_min_view_cosine, .05)
        self.assertEqual(RendererSettingsConfig().local_layer_depth_mode, "normal_distance")
        cfg = parse("--local-layer-depth-mode", "normal_distance", "--local-layer-min-view-cosine", ".25",
                    "--ggx-slab-shading-normal")
        with TemporaryDirectory() as tmp:
            save_run_config(Path(tmp), cfg, "test")
            self.assertEqual(saved_renderer_settings(load_run_config(Path(tmp)))[key], .25)
            restored = parse("--config", str(Path(tmp) / RUN_CONFIG_FILENAME)).renderer_settings
            self.assertEqual(restored, cfg.renderer_settings)
        for value in (0., -1., 1.01, np.inf, np.nan):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, key):
                RendererSettingsConfig(local_layer_min_view_cosine=value).as_dict(cfg)

    def test_slab_distance_yaml_reaches_native_renderer(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "slab.yaml"
            for mode in ("normal_distance", "symmetric_ray_depth"):
                settings = dict(local_layer_depth_mode=mode, local_layer_depth_epsilon=.003,
                                local_layer_min_view_cosine=.2)
                path.write_text(yaml.safe_dump({"renderer_settings": settings}))
                cfg = parse("--config", str(path))
                native = cfg.renderer_settings.as_dict(cfg)
                self.assertEqual({key: native[key] for key in settings}, settings)

    def test_traversal_limits_and_saved_config(self):
        presets = Path(__file__).resolve().parents[1] / "config"
        for args in ([], ["--config", str(presets / "ggx_bounded_relative_default.yaml")],
                     ["--config", str(presets / "lambertian_default.yaml")]):
            defaults = parse(*args).renderer_settings
            self.assertEqual(defaults.local_layer_depth_mode, "normal_distance")
            self.assertFalse(defaults.share_local_layer_direct_lighting)
            self.assertEqual((defaults.max_splat_events_per_ray, defaults.max_local_surfel_hits), (16, 20))
        flags = ("--max-splat-events-per-ray", "--max-local-surfel-hits")
        cfg = parse(flags[0], "64", flags[1], "32", "--point-hit-batch-lookahead")
        with TemporaryDirectory() as tmp:
            save_run_config(Path(tmp), cfg, "test")
            settings = parse("--config", str(Path(tmp) / RUN_CONFIG_FILENAME)).renderer_settings
            self.assertEqual((settings.max_splat_events_per_ray, settings.max_local_surfel_hits), (64, 32))
            self.assertTrue(settings.point_hit_batch_lookahead)
        for flag, limit in zip(flags, (64, 32)):
            for value in (0, limit + 1):
                with self.subTest(flag=flag, value=value), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    parse(flag, str(value))

    def test_bundled_viewer_traversal_matches_ggx_training(self):
        root = Path(__file__).resolve().parents[1]
        ggx = parse("--config", str(root / "config/ggx_bounded_relative_default.yaml")).renderer_settings
        assets = root / "Assets"
        for path in (assets / "Starter/viewer.yaml", *sorted((assets / "PathTracing").glob("*/viewer.yaml"))):
            with self.subTest(preset=path):
                preset = yaml.safe_load(path.read_text())
                self.assertEqual(preset["max_splat_events_per_ray"], ggx.max_splat_events_per_ray)
                self.assertEqual(preset["max_local_surfel_hits"], ggx.max_local_surfel_hits)
                self.assertFalse(preset.get("share_local_layer_direct_lighting", False))

    def test_position_schedule_keeps_material_and_radius_rates_constant(self):
        from optimizers import create_learning_rate_schedules, update_optimizer_learning_rates

        cfg = parse("--lr-pos", "0.1", "--lr-scale", "0.02", "--lr-emission", "0.03",
                    "--position-lr-scene-scale", "--position-lr-decay", "--position-lr-scale-final", "0.01",
                    "--lr-decay-max-steps", "10")
        schedules = create_learning_rate_schedules(cfg, position_scene_scale=2.)
        optimizer = Mock(param_groups=[{"name": name} for name in ("position", "scale", "rotation", "albedo")])
        for step, expected in ((0, .2), (5, .02), (10, .002), (20, .002)):
            rates = update_optimizer_learning_rates(optimizer, schedules, step)
            self.assertAlmostEqual(rates["position"], expected)
            for name in ("scale", "rotation", "albedo", "emission"):
                self.assertEqual(rates[name], getattr(cfg, "learning_rate_" + name))

    def test_ggx_shared_training_schedule(self):
        from training import next_densification_iteration_after
        from training_helpers import scheduled_densification_grad_abs_min

        preset = Path(__file__).resolve().parents[1] / "config/ggx_bounded_relative_default.yaml"
        cfg = parse("--config", str(preset))
        self.assertTrue(cfg.use_position_lr_scene_scale)
        self.assertEqual((cfg.learning_rate_position, cfg.learning_rate_rotation), (.00018, .0075))
        self.assertTrue(cfg.densification_abs_gradient)
        self.assertFalse(cfg.densification_downweight_normal_gradients)
        self.assertEqual(cfg.densification_clone_second_view_ratio, .4)
        self.assertIsNone(cfg.prune_near_frustum)
        self.assertTrue(cfg.densification_delayed_refinement)
        self.assertTrue(cfg.densification_use_cloning)
        self.assertEqual(next_densification_iteration_after(0, cfg.densify_after, cfg.densification_interval), 401)
        self.assertEqual((cfg.densification_grad_abs_min, cfg.densification_grad_abs_min_final),
                         (.00014, .00018))
        for step, expected in ((0, .00014), (12000, .00014), (16000, .0001658578643763),
                               (20000, .00018), (cfg.iterations, .00018)):
            with self.subTest(step=step):
                self.assertAlmostEqual(scheduled_densification_grad_abs_min(
                    cfg.densification_grad_abs_min, cfg.densification_grad_abs_min_final, step,
                    cfg.densification_grad_abs_min_decay_start_iteration,
                    cfg.densification_grad_abs_min_decay_end_iteration,
                ), expected, places=12)

    def test_ggx_surface_defaults_and_export_overrides(self):
        presets = Path(__file__).resolve().parents[1] / "config"
        args = ["--config", str(presets / "ggx_bounded_relative_default.yaml")]
        cfg = parse(*args)
        self.assertEqual((cfg.normal_consistency_mode, cfg.normal_consistency_weight,
                          cfg.normal_consistency_start_iteration), ("pgsr", .003, 2000))
        self.assertEqual((cfg.depth_distort_weight, cfg.alpha_loss_weight), (.03, .00075))
        self.assertTrue(cfg.alpha_loss_opacity_only)
        self.assertFalse(cfg.use_opacity_masks)
        self.assertFalse(cfg.normal_from_depth_use_mean_depth)
        self.assertEqual(cfg.mesh_extraction_depth_key, "front_depth")
        self.assertTrue(cfg.mesh_export_learned_normals)
        lambertian = parse("--config", str(presets / "lambertian_default.yaml"))
        self.assertEqual(lambertian.mesh_extraction_depth_key, "median_depth")
        self.assertFalse(lambertian.mesh_export_learned_normals)

        median = parse(*args, "--mesh-extraction-depth-key", "median_depth")
        faces = parse(*args, "--no-mesh-export-learned-normals")
        for run, depth, learned in ((cfg, "front_depth", True),
                                    (median, "median_depth", True),
                                    (faces, "front_depth", False)):
            with self.subTest(depth=depth, learned=learned), TemporaryDirectory() as tmp:
                self.assertEqual(run.mesh_extraction_depth_key, depth)
                self.assertEqual(run.mesh_export_learned_normals, learned)
                self.assertEqual(run.renderer_settings.as_dict(run), cfg.renderer_settings.as_dict(cfg))
                save_run_config(Path(tmp), run, "test")
                restored = parse("--config", str(Path(tmp) / RUN_CONFIG_FILENAME))
                self.assertEqual(restored.mesh_extraction_depth_key, depth)
                self.assertEqual(restored.mesh_export_learned_normals, learned)

    def test_mesh_scoring_defaults(self):
        preset_dir = Path(__file__).resolve().parents[1] / "config"
        for preset in (None, "ggx_bounded_relative_default.yaml", "lambertian_default.yaml"):
            with self.subTest(preset=preset):
                args = ["--config", str(preset_dir / preset)] if preset else []
                cfg = parse(*args)
                self.assertEqual(cfg.mesh_extraction_interval, 2000 if preset == "ggx_bounded_relative_default.yaml" else 0)
                self.assertEqual((cfg.mesh_min_free_vram_gib, cfg.mesh_vram_wait_seconds, cfg.mesh_oom_retries),
                                 (5.0, 600.0, 2))
                self.assertTrue(cfg.save_final_mesh)
                self.assertTrue(cfg.auto_dataset_ground_truth)
                self.assertEqual((cfg.geometry_samples, cfg.geometry_seed), (5_000_000, 0))
                self.assertEqual(parse(*args, "--mesh-extraction-interval", "5000").mesh_extraction_interval, 5000)

    def test_mesh_memory_controls(self):
        cfg = parse("--mesh-min-free-vram-gib", "7.5", "--mesh-vram-wait-seconds", "30",
                    "--mesh-oom-retries", "0")
        with TemporaryDirectory() as tmp:
            save_run_config(Path(tmp), cfg, "test")
            restored = parse("--config", str(Path(tmp) / RUN_CONFIG_FILENAME))
            self.assertEqual((restored.mesh_min_free_vram_gib, restored.mesh_vram_wait_seconds,
                              restored.mesh_oom_retries), (7.5, 30, 0))
        for flag, value in (("--mesh-min-free-vram-gib", "nan"), ("--mesh-min-free-vram-gib", "-1"),
                            ("--mesh-vram-wait-seconds", "inf"), ("--mesh-vram-wait-seconds", "-1"),
                            ("--mesh-oom-retries", "-1")):
            with self.subTest(flag=flag, value=value), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse(flag, value)

    def test_relative_huber_source_and_gain(self):
        from losses import compute_l2_loss, compute_l2_grad

        for flag in ("--rgb-relative-anchor", "--rgb-relative-floor"):
            for bad in ("0", "-1", "nan", "inf"):
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    parse("--rgb-objective", "relative_huber", flag, bad)
        ref = np.array([[[0., 0., 0.], [.01, .04, .2], [1., 2., 4.]]])
        image = ref + np.array([[[.005, -.04, .1], [-.2, .02, .4], [.2, -.1, 4.]]])
        opts = dict(rgb_huber_delta=.1, rgb_relative_anchor=.1, rgb_relative_floor=.02)
        weights = np.array([[.2, .5, 1.]])
        factor = .1 / np.sqrt(np.mean(ref**2, axis=-1, keepdims=True) + .02**2)
        expected = weights[..., None] * factor * np.clip(factor * (image-ref), -.1, .1) / image.size
        grad = compute_l2_grad(image, ref, rgb_weights=weights, **opts)
        np.testing.assert_allclose(grad, expected, rtol=1e-6)
        for i in np.ndindex(image.shape):
            step = np.zeros_like(image)
            step[i] = 1.e-6
            plus = compute_l2_loss(image + step, ref, rgb_weights=weights, **opts)
            minus = compute_l2_loss(image - step, ref, rgb_weights=weights, **opts)
            self.assertAlmostEqual((plus - minus) / 2.e-6, grad[i], places=7)
        for r in (.0625, .46, 8.):
            scaled = {k: v*r for k, v in opts.items()}
            self.assertAlmostEqual(compute_l2_loss(image*r, ref*r, **scaled),
                                   r*r*compute_l2_loss(image, ref, **opts))
            np.testing.assert_allclose(compute_l2_grad(image*r, ref*r, rgb_weights=weights, **scaled),
                                       r*grad, rtol=1.e-6)

    def test_relative_huber_sqrt_tail(self):
        from losses import compute_l2_grad, compute_l2_loss

        # With target RMS 3 and floor 4, the relative weight is exactly 2.
        ref = np.full((1, 3, 3), 3.)
        z = np.array([[[-4., -1., -.5], [0., .5, 1.], [4., 9., 16.]]])
        image = ref + z / 2.
        weights = np.array([[1., .25, .75]])
        opts = dict(rgb_huber_delta=1., rgb_relative_anchor=10., rgb_relative_floor=4.,
                    rgb_relative_huber_tail="sqrt", rgb_weights=weights)
        expected = np.array([[[2.5, .5, .125], [0., .125, .5], [2.5, 4.5, 6.5]]])
        slope = np.array([[[-.5, -1., -.5], [0., .5, 1.], [.5, 1./3., .25]]])
        loss = compute_l2_loss(image, ref, **opts)
        grad = compute_l2_grad(image, ref, **opts)
        self.assertAlmostEqual(loss, np.mean(expected * weights[..., None]))
        np.testing.assert_allclose(grad, 2 * slope * weights[..., None] / image.size, rtol=1.e-6)
        for i in np.ndindex(image.shape):
            step = np.zeros_like(image)
            step[i] = 1.e-7
            fd = (compute_l2_loss(image + step, ref, **opts) - compute_l2_loss(image - step, ref, **opts)) / 2.e-7
            self.assertAlmostEqual(fd, grad[i], places=7)
        gain = .0125
        scaled = dict(opts, rgb_huber_delta=gain, rgb_relative_anchor=10*gain, rgb_relative_floor=4*gain)
        self.assertAlmostEqual(compute_l2_loss(image*gain, ref*gain, **scaled), gain**2 * loss)
        np.testing.assert_allclose(compute_l2_grad(image*gain, ref*gain, **scaled), gain*grad, atol=1.e-12)
        for fn in (compute_l2_loss, compute_l2_grad):
            with self.assertRaises(ValueError):
                fn(image, ref, rgb_huber_delta=1., rgb_relative_huber_tail="sqrt")

    def test_huber_objective_and_radiance_threshold(self):
        from losses import compute_l2_grad, compute_l2_loss

        self.assertEqual(parse("--rgb-objective", "huber").rgb_huber_delta, .1)
        ggx_path = str(Path(__file__).resolve().parents[1] / "config/ggx_bounded_relative_default.yaml")
        ggx = parse("--config", ggx_path)
        self.assertEqual(ggx.rgb_objective, "relative_l2")
        self.assertEqual((ggx.rgb_relative_anchor, ggx.rgb_relative_floor), (.3, .06))
        self.assertEqual(parse("--rgb-objective", "relative_huber").rgb_relative_huber_tail, "linear")
        override = parse("--config", ggx_path, "--rgb-objective", "relative_huber",
                         "--rgb-huber-delta", ".08", "--rgb-relative-huber-tail", "sqrt")
        self.assertEqual((override.rgb_objective, override.rgb_huber_delta), ("relative_huber", .08))
        self.assertEqual(override.rgb_relative_huber_tail, "sqrt")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse("--rgb-relative-huber-tail", "unknown")
        with TemporaryDirectory() as tmp:
            preset = Path(tmp) / "huber.yaml"
            preset.write_text("rgb_objective: huber\nrgb_huber_delta: 2.5\n")
            cfg = parse("--config", str(preset))
            self.assertEqual((cfg.rgb_objective, cfg.rgb_huber_delta), ("huber", 2.5))
            self.assertEqual(parse("--config", str(preset), "--rgb-huber-delta", "3").rgb_huber_delta, 3.)
        for invalid in ("0", "-1", "inf", "nan"):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse("--rgb-objective", "huber", "--rgb-huber-delta", invalid)

        target = np.array([200., 5., 5., 5., 5., 5.])
        image = np.array([5., 0., 5., 6., 10., 200.])
        options = {"rgb_huber_delta": 5.}
        gradient = compute_l2_grad(image, target, **options)
        np.testing.assert_allclose(gradient, np.array([-5., -5., 0., 1., 5., 5.]) / image.size)
        self.assertAlmostEqual(compute_l2_loss(image, target, **options),
                               np.mean([962.5, 12.5, 0., .5, 12.5, 962.5]))
        for direction in np.eye(image.size):
            step = 1.e-5 * direction
            fd = (compute_l2_loss(image + step, target, **options) -
                  compute_l2_loss(image - step, target, **options)) / 2.e-5
            self.assertAlmostEqual(fd, float(gradient @ direction), places=6)

    def test_split_method_yaml_cli_and_checkpoint(self):
        key = "densification_split_method"
        flag = "--densification-split-method"
        defaults = parse()
        self.assertEqual(defaults.densification_split_method, "ev_split")
        self.assertTrue(defaults.densification_ev_split_reduce_opacity)
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            preset = run / "ev.yaml"
            preset.write_text(f"{key}: ev_split\ndensification_ev_split_reduce_opacity: false\n")
            cfg = parse("--config", str(preset))
            self.assertEqual(cfg.densification_split_method, "ev_split")
            self.assertFalse(cfg.densification_ev_split_reduce_opacity)
            self.assertEqual(parse("--config", str(preset), flag, "beta_footprint").densification_split_method,
                             "beta_footprint")
            save_run_config(run, cfg, "test")
            (run / "points_final.ply").write_text("ply\n")
            resume = ["--checkpoint", tmp, "--iterations", str(cfg.iterations + 1)]
            restored = parse(*resume)
            self.assertEqual(restored.densification_split_method, "ev_split")
            self.assertFalse(restored.densification_ev_split_reduce_opacity)
            override = parse(*resume, "--densification-ev-split-reduce-opacity")
            self.assertTrue(override.densification_ev_split_reduce_opacity)
            path = run / RUN_CONFIG_FILENAME
            saved = load_run_config(run)
            del saved["optimization_config"]["densification_ev_split_reduce_opacity"]
            path.write_text(yaml.safe_dump(saved))
            self.assertTrue(parse(*resume).densification_ev_split_reduce_opacity)
            del saved["optimization_config"][key]
            path.write_text(yaml.safe_dump(saved))
            self.assertEqual(parse(*resume).densification_split_method, "beta_footprint")
            self.assertEqual(parse(*resume, flag, "ev_split").densification_split_method, "ev_split")

    def test_ev_split_opacity_reduction(self):
        import torch
        from training_helpers import maybe_make_densification_result

        def densify(method, *flags):
            cfg = parse("--densification-split-method", method, "--densification-clone-scale-fraction", ".1",
                        "--densification-clone-second-view-ratio", "0", *flags)
            return maybe_make_densification_result(
                iteration=201, config=cfg, positions=torch.zeros(2, 3), rotations=torch.eye(4)[:2],
                scales=torch.tensor([[.05, .05], [.5, 1.]]), albedos=torch.ones(2, 3),
                opacities=torch.tensor([.375, .75]), betas=torch.zeros(2), powers=torch.zeros(2),
                trainable_surfel_mask=torch.ones(2, dtype=torch.bool),
                densify_position_grad_accum_np=np.ones(2), densify_position_grad_denom_np=np.ones(2),
                densify_after=0, densification_interval=200, densification_verbose=False,
                densification_grad_abs_min=1., densification_scene_extent=1.,
                generator=torch.Generator().manual_seed(42),
            )

        for method in ("ev_split", "beta_footprint"):
            with self.subTest(method=method):
                default = densify(method)
                kept = densify(method, "--no-densification-ev-split-reduce-opacity")
                np.testing.assert_array_equal(kept["update_source"]["index"], [1])
                np.testing.assert_array_equal(kept["update_source"]["opacity"], [.75])
                np.testing.assert_array_equal(kept["new"]["opacity"], [.375, .75])
                for rows in ("update_source", "new"):
                    for field in ("position", "scale"):
                        np.testing.assert_array_equal(kept[rows][field], default[rows][field])
                # The split parent's major radius is 1, so the child radius gives the shrink ratio.
                ratio = default["update_source"]["scale"][0, 1]
                expected = .75 / (2 * ratio) if method == "ev_split" else .75
                np.testing.assert_allclose(default["update_source"]["opacity"], [expected])
                np.testing.assert_allclose(default["new"]["opacity"], [.375, expected])

    def test_yaml_preset_with_viewer_launch_arguments(self):
        with TemporaryDirectory() as tmp:
            preset = Path(tmp) / "training config.yml"
            preset.write_text(
                "iterations: 20000\n"
                "learning_rate_rotation: 5e-3\nsave_final_mesh: false\n"
                "renderer_settings: {path_samples: 8, adjoint_bounces: null}\n"
            )
            cfg = parse("--config", str(preset), "-s", "input/gi", "-o", tmp, "--viewer-session", tmp)
            self.assertEqual(parse("--config", str(preset), "--forward-spp", "2").renderer_settings.path_samples, 2)
        self.assertEqual(cfg.dataset_path, Path("input/gi"))
        self.assertEqual(cfg.output_dir, Path(tmp))
        self.assertEqual(cfg.iterations, 20000)
        self.assertEqual(cfg.learning_rate_rotation, 0.005)
        self.assertEqual(cfg.renderer_settings.path_samples, 8)
        self.assertIsNone(cfg.renderer_settings.adjoint_bounces)
        self.assertFalse(cfg.save_final_mesh)

    def test_viewer_continues_checkpoint_with_edited_preset(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run, dataset, output = root / "saved run", root / "dragon/visible", root / "next run"
            save_run_config(run, parse("-s", str(dataset), "--lr-pos", "0.001", "--forward-spp", "4"), "saved")
            scene, ply = run / "scene.xml", run / "points/iter_07100_points.ply"
            scene.write_text("<scene/>")
            ply.parent.mkdir()
            ply.write_text("ply\n")
            (run / "metrics.csv").write_text("iteration\n7106\n")
            preset = root / "ggx_default.yaml"
            preset.write_text("dataset_path: horse\niterations: 7200\nlearning_rate_position: 0.0002\n"
                              "renderer_settings: {adjoint_spp: 2}\n")
            cfg = parse("--config", str(preset), "-s", str(dataset), "--checkpoint", str(run),
                        "--scene", str(scene), "--ply", str(ply), "--resume-iteration-offset", "7100",
                        "-o", str(output), "--viewer-session", str(root / "session"))
            self.assertEqual((cfg.dataset_path, cfg.scene_xml, cfg.pointcloud_ply), (dataset, str(scene), str(ply)))
            self.assertEqual((cfg.checkpoint, cfg.output_dir), (run, output))
            self.assertEqual((cfg.resume_iteration_offset, cfg.iterations), (7100, 100))
            self.assertEqual(cfg.learning_rate_position, 0.0002)
            self.assertEqual((cfg.renderer_settings.adjoint_spp, cfg.renderer_settings.path_samples), (2, 4))

    def test_saved_run_yaml_can_be_reused_as_a_preset(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "successful-run"
            cfg = parse("-s", tmp, "-o", str(run), "--iterations", "123",
                        "--lr", "0.5", "--lr-pos", "0.001",
                        "--rgb-objective", "relative_huber", "--rgb-relative-huber-tail", "sqrt",
                        "--integrator", "direct", "--no-denoise-forward", "--viewer-session", tmp)
            save_run_config(run, cfg, run.name)
            self.assertFalse((run / "run_config.json").exists())
            preset = root / "config" / "reusable.yaml"
            preset.parent.mkdir()
            preset.write_bytes((run / RUN_CONFIG_FILENAME).read_bytes())

            restored = parse("--config", str(preset), "--forward-spp", "7")
            self.assertEqual(restored.rgb_relative_huber_tail, "sqrt")
            self.assertEqual(restored.dataset_path, root)
            self.assertEqual(restored.iterations, cfg.iterations)
            self.assertEqual(restored.learning_rate, cfg.learning_rate)
            self.assertEqual(restored.learning_rate_position, cfg.learning_rate_position)
            self.assertEqual(restored.renderer_settings.path_samples, 7)
            self.assertEqual(restored.renderer_settings.forward_depth, 1)
            self.assertFalse(restored.renderer_settings.denoise_forward)
            self.assertFalse(restored.output_dir_is_explicit)
            self.assertNotEqual(restored.output_dir, run)
            self.assertIsNone(restored.viewer_session)

    def test_unknown_fields_are_ignored_only_in_run_snapshots(self):
        from config_yaml import _saved_run_preset

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "preset.yaml"
            settings = {"iterations": 123, "obsolete_setting": True, "rgb_relative_anchor": .31,
                        "normal_consistency_weight": .004}
            run = {"optimization_config": settings, "renderer_config": {"photons": 10}}
            for document in (run, _saved_run_preset(run)):
                path.write_text(yaml.safe_dump(document))
                restored = parse("--config", str(path))
                self.assertEqual(restored.iterations, 123)
                self.assertEqual(restored.rgb_relative_anchor, .31)
                self.assertEqual(restored.normal_consistency_weight, .004)
                self.assertNotIn("obsolete_setting", asdict(restored))
                self.assertNotIn("photons", asdict(restored.renderer_settings))
            path.write_text(yaml.safe_dump(settings))
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse("--config", str(path))

    def test_preset_paths_expand_home_and_accept_launch_overrides(self):
        with TemporaryDirectory() as tmp:
            preset = Path(tmp) / "paths.yaml"
            for key, flag in (("dataset_path", "-s"), ("output_dir", "-o")):
                with self.subTest(key=key):
                    preset.write_text(f"{key}: ${{HOME}}/example\n")
                    self.assertEqual(getattr(parse("--config", str(preset)), key), Path.home() / "example")
                    cfg = parse("--config", str(preset), flag, tmp)
                    self.assertEqual(getattr(cfg, key), Path(tmp))

    def test_forward_source_and_snapshot_denoising_are_independent(self):
        self.assertTrue(RendererSettingsConfig().denoise_forward)
        self.assertTrue(RendererSettingsConfig().denoise_adjoint_source)
        cfg = parse("--training-order", "2", "--no-denoise-adjoint-source", "--save-snapshot-rgb-denoised")
        self.assertTrue(cfg.renderer_settings.denoise_forward)
        self.assertFalse(cfg.renderer_settings.denoise_adjoint_source)
        self.assertTrue(cfg.save_snapshot_rgb_denoised)
        self.assertNotIn("denoise_adjoint_source", cfg.renderer_settings.as_dict(cfg))
        opposite = parse("--no-denoise-forward", "--no-save-snapshot-rgb-denoised")
        self.assertFalse(opposite.renderer_settings.denoise_forward)
        self.assertTrue(opposite.renderer_settings.denoise_adjoint_source)
        self.assertFalse(opposite.save_snapshot_rgb_denoised)
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            save_run_config(run, cfg, "test")
            (run / "points_final.ply").write_text("ply\n")
            args = ["--checkpoint", tmp, "--iterations", str(cfg.iterations + 1)]
            resumed = parse(*args)
            self.assertTrue(resumed.renderer_settings.denoise_forward)
            self.assertFalse(resumed.renderer_settings.denoise_adjoint_source)
            self.assertTrue(resumed.save_snapshot_rgb_denoised)
            legacy = dict(renderer_config={"denoise_forward": True}, scene_xml="scene.xml", dataset_path=tmp)
            (run / RUN_CONFIG_FILENAME).unlink()
            (run / "run_config.json").write_text(json.dumps(legacy))
            self.assertTrue(parse(*args).renderer_settings.denoise_adjoint_source)
            self.assertFalse(parse(*args, "--no-denoise-adjoint-source").renderer_settings.denoise_adjoint_source)

    def test_ply_header_and_rows_preserve_geometry_and_emission(self):
        import torch

        with TemporaryDirectory() as tmp:
            ply = Path(tmp) / "checkpoint.ply"
            save_gaussians_to_ply(
                ply, torch.zeros(2, 3), torch.tensor([[1., 0., 0., 0.]] * 2),
                torch.ones(2, 2), torch.zeros(2, 3),
                torch.tensor([0.25, 0.75]), torch.tensor([-2., 1.]), torch.tensor([0., 1.]),
                emitter_amplitudes=np.array([[10., 20., 30.]]),
                roughness=torch.tensor([0.5, 0.125]), metalness=torch.tensor([0., 1.]),
                densification_origins=np.array([0, 1]), primitive_ages=np.array([9, 3]))
            header, data = ply.read_text().split("end_header\n")
            keys = [line.split()[-1] for line in header.splitlines() if line.startswith("property ")]
            self.assertNotIn("shape", keys)
            rows = [dict(zip(keys, map(float, line.split()), strict=True)) for line in data.splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual([rows[0][k] for k in ("opacity", "beta", "power", "emission_r")],
                             [0.25, -2., 0., 0.])
            self.assertEqual([rows[1][k] for k in ("opacity", "beta", "power", "emission_r", "emission_g",
                                                   "emission_b", "roughness", "metalness", "primitive_age")],
                             [0.75, 1., 1., 10., 20., 30., 0.125, 1., 3.])

    def test_regularizers_and_rebuild_schedule_belong_to_optimization(self):
        expected = dict(depth_distort_world_space=False,
                        normal_from_depth_use_mean_depth=True, rebuild_bvh_interval=75)
        cfg = parse("--no-depth-distort-world-space",
                    "--normal-from-depth-use-mean-depth", "--rebuild-bvh-interval", "75")
        self.assertEqual({key: getattr(cfg, key) for key in expected}, expected)
        self.assertFalse(expected.keys() & asdict(cfg.renderer_settings).keys())
        self.assertEqual(RendererSettingsConfig.__bases__, (object,))
        native = cfg.renderer_settings.as_dict(cfg)
        self.assertNotIn("rebuild_bvh_interval", native)
        for key in expected.keys() - {"rebuild_bvh_interval"}:
            self.assertEqual(native[key], expected[key])
        with TemporaryDirectory() as tmp:
            # Older checkpoints saved these training choices next to renderer options.
            run = dict(renderer_config=expected, scene_xml="scene.xml", dataset_path=tmp)
            (Path(tmp) / "run_config.json").write_text(json.dumps(run))
            (Path(tmp) / "points_final.ply").write_text("ply\n")
            restored = parse("--checkpoint", tmp, "--depth-distort-world-space")
            self.assertEqual({key: getattr(restored, key) for key in expected},
                             expected | {"depth_distort_world_space": True})

    def test_pgsr_plane_uses_independent_normal_depth(self):
        key = "normal_consistency_mode"
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            preset = run / "plane.yaml"
            preset.write_text("normal_consistency_mode: pgsr_plane\nmesh_extraction_depth_key: front_depth\n")
            cfg = parse("--config", str(preset))
            self.assertEqual(cfg.mesh_extraction_depth_key, "front_depth")
            self.assertEqual(cfg.renderer_settings.as_dict(cfg)[key], "pgsr_plane")
            save_run_config(run, cfg, "test")
            self.assertEqual(saved_renderer_settings(load_run_config(run))[key], "pgsr_plane")
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse("--normal-consistency-mode", "pgsr_plane", "--normal-from-depth-use-mean-depth")

    def test_normal_consistency_mode(self):
        key, flag = "normal_consistency_mode", "--normal-consistency-mode"
        default = OptimizationConfig().normal_consistency_mode
        selected = "2dgs" if default == "pgsr" else "pgsr"
        self.assertEqual(parse().normal_consistency_mode, default)
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            preset = run / "normal.yaml"
            preset.write_text(f"{key}: {selected}\n")
            cfg = parse("--config", str(preset))
            self.assertEqual(cfg.renderer_settings.as_dict(cfg)[key], selected)
            self.assertEqual(parse("--config", str(preset), flag, default).normal_consistency_mode, default)
            save_run_config(run, cfg, "test")
            (run / "points_final.ply").write_text("ply\n")
            resume = ["--checkpoint", tmp, "--iterations", str(cfg.iterations + 1)]
            self.assertEqual(parse(*resume).normal_consistency_mode, selected)
            path = run / RUN_CONFIG_FILENAME
            saved = load_run_config(run)
            del saved["optimization_config"][key], saved["renderer_settings"][key]
            path.write_text(yaml.safe_dump(saved))
            self.assertEqual(parse(*resume).normal_consistency_mode, default)
            preset.write_text(f"{key}: invalid\n")
            with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit):
                parse("--config", str(preset))
            self.assertIn(key, error.getvalue())

    def test_rebuild_only_at_densification_and_never_twice_after_edits(self):
        from training import update_bvh_at_densification

        renderer = Mock()
        cfg = OptimizationConfig(rebuild_bvh_interval=200)
        last = update_bvh_at_densification(renderer, cfg, 200, 0, False, False)
        renderer.rebuild_bvh.assert_not_called()
        last = update_bvh_at_densification(renderer, cfg, 201, last, True, False)
        self.assertEqual(last, 201)
        last = update_bvh_at_densification(renderer, cfg, 401, last, True, True)
        self.assertEqual(last, 401)
        self.assertEqual(update_bvh_at_densification(renderer, cfg, 501, last, True, False), 401)
        cfg.rebuild_bvh_interval = 0
        self.assertEqual(update_bvh_at_densification(renderer, cfg, 601, last, True, False), 401)
        renderer.rebuild_bvh.assert_called_once()

    def test_only_current_keys_are_accepted(self):
        from finite_difference.fd_common import load_suite

        suite = Path(__file__).resolve().parents[1] / "python/finite_difference/tests_direct.json"
        _, cases = load_suite(suite)
        for case in cases:
            self.assertFalse(RETIRED.intersection(case["settings"]))
        for key in RETIRED:
            with self.subTest(key=key), self.assertRaises(TypeError):
                RendererSettingsConfig(**{key: 1})
        with self.assertRaises(TypeError):
            OptimizationConfig(path_samples=3)
        for flag in ("--photons", "--bounces", "--forward-passes", "--adjoint-q-reflect",
                     "--no-adjoint-primary-slab-cache", "--direct-roulette-start"):
            with self.subTest(flag=flag), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse(flag, "1")

    def test_presets_and_independent_sample_budgets(self):
        self.assertEqual(parse().renderer_settings.integrator, "path_tracing")
        presets = Path(__file__).resolve().parents[1] / "config"
        for name in ("ggx_bounded_relative_default.yaml", "lambertian_default.yaml"):
            cfg = parse("--config", str(presets / name))
            settings = cfg.renderer_settings.as_dict(cfg)
            self.assertEqual((settings["path_samples"], settings["adjoint_spp"]), (8, 8))
            self.assertEqual(cfg.rebuild_bvh_interval, 0)
            if name == "ggx_bounded_relative_default.yaml":
                self.assertEqual((settings["path_bounces"], settings["adjoint_bounces"]), (3, 3))
        for mode in ("hybrid", "direct", "path_tracing"):
            cfg = parse("--integrator", mode, "--forward-spp", "3", "--adjoint-quality", "final",
                        "--renderer-seed", "53", "--emitter-samples", "2")
            settings = cfg.renderer_settings.as_dict(cfg)
            self.assertFalse(RETIRED.intersection(settings))
            self.assertEqual([settings[key] for key in ("path_samples", "adjoint_spp", "renderer_seed", "emitter_samples")],
                             [3, 8, 53, 2])
            self.assertEqual(settings["adjoint_bounces"], settings["path_bounces"])
            if mode == "direct":
                self.assertEqual(settings["path_bounces"], 1)
        cfg = parse("--training-order", "3")
        self.assertEqual(cfg.renderer_settings.adjoint_spp, 1)
        self.assertEqual(cfg.renderer_settings.as_dict(cfg)["adjoint_bounces"], 3)

    def test_checkpoint_preserves_automatic_depth_and_cli_overrides(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            cfg = parse("--integrator", "hybrid", "--path-bounces", "2", "--forward-spp", "3", "--adjoint-spp", "6")
            save_run_config(run, cfg, "test")
            original = (run / RUN_CONFIG_FILENAME).read_text()
            (run / "points_final.ply").write_text("ply\n")
            resumed = parse("--checkpoint", tmp, "--iterations", str(cfg.iterations + 1),
                            "--path-bounces", "5", "--adjoint-spp", "2")
            self.assertEqual(resumed.renderer_settings.integrator, "hybrid")
            self.assertIsNone(resumed.renderer_settings.adjoint_bounces)
            self.assertEqual(resumed.renderer_settings.as_dict(resumed)["adjoint_bounces"], 5)
            self.assertEqual(resumed.renderer_settings.adjoint_spp, 2)
            self.assertEqual(resumed.renderer_settings.path_samples, 3)
            self.assertEqual((run / RUN_CONFIG_FILENAME).read_text(), original)
            self.assertEqual(load_run_config(run)["training_path_sample_stride"], 8)

    def test_old_run_import_only_keeps_working_settings(self):
        saved = dict(photons=100, bounces=0, forward_passes=5, path_samples=2, gather_passes=7,
                     adjoint_passes=6, primal_shadow_rays=2, seed=19, adjoint_bounces=0,
                     adjoint_opacity_sampling=True)
        with TemporaryDirectory() as tmp:
            run = dict(renderer_settings=saved, scene_xml="scene.xml", dataset_path=tmp,
                       renderer_config={"path_samples": 2, "adjoint_spp": None})
            settings = saved_renderer_settings(run)
            self.assertFalse(RETIRED.intersection(settings))
            self.assertEqual(settings["path_samples"], 7)
            (Path(tmp) / "run_config.json").write_text(json.dumps(run))
            (Path(tmp) / "points_final.ply").write_text("ply\n")
            restored = parse("--checkpoint", tmp)
            self.assertEqual(restored.renderer_settings.path_samples, 7)
            self.assertEqual(restored.renderer_settings.adjoint_spp, 6)
            cfg = parse("--checkpoint", tmp, "--forward-spp", "3")
            self.assertEqual(cfg.renderer_settings.path_samples, 3)
            self.assertEqual(cfg.renderer_settings.emitter_samples, 2)
            self.assertEqual(cfg.renderer_settings.renderer_seed, 19)
            self.assertFalse(RETIRED.intersection(asdict(cfg.renderer_settings)))


SCENE = """<scene version="3.0.0">
  <sensor type="perspective" id="camera">
    <string name="camera_model" value="pinhole_intrinsics"/>
    <float name="near_clip" value="0.01"/><float name="far_clip" value="10"/>
    <float name="fx" value="24"/><float name="fy" value="24"/>
    <float name="cx" value="2"/><float name="cy" value="2"/>
    <transform name="to_world"><lookat origin="0,0,2" target="0,0,0" up="0,1,0"/></transform>
    <film type="hdrfilm"><integer name="width" value="5"/><integer name="height" value="5"/></film>
  </sensor>
</scene>"""


def write_scene(root, old_ply=False, second_receiver=False, *, lamp_surfels=1, backlight=False):
    (root / "scene.xml").write_text(SCENE)
    fields = "x y z rot_w rot_x rot_y rot_z su sv albedo_r albedo_g albedo_b opacity beta power emission_r emission_g emission_b".split()
    rows = ["0 0 0  1 0 0 0  1 1  0.7 0.5 0.3  0.7 0  0  0 0 0"]
    if lamp_surfels == 1:
        rows.append("0.5 0 1  0 1 0 0  0.1 0.1  0 0 0  1 0  1  40 30 20")
    else:
        # Distinct endpoints outside the camera frustum, all facing the receiver.
        for i, angle in enumerate(np.arange(lamp_surfels) * (2 * np.pi / lamp_surfels)):
            rows.append(f"{.6*np.cos(angle)} {.6*np.sin(angle)} 1  0 1 0 0  .055 .055  "
                        f"0 0 0  1 0  1  {40+i} 30 {40-i}")
    if second_receiver:
        rows.insert(1, "0 0 -0.08  1 0 0 0  1 1  0.7 0.5 0.3  0.7 0  0  0 0 0")
    if backlight:
        # Outside the film, facing the back of the opaque receiver.
        rows.append("0.7 0 -1  1 0 0 0  .17 .17  0 0 0  1 0  1  40 30 20")
    if old_ply:
        fields.append("shape")
        rows = [row + " 1" for row in rows]
    header = ["ply", "format ascii 1.0", f"element vertex {len(rows)}",
              *["property float " + field for field in fields], "end_header"]
    (root / "points.ply").write_text("\n".join(header + rows) + "\n")


class RendererTests(unittest.TestCase):
    def test_adam_updates_log_radii_and_carries_momentum_across_masked_views(self):
        import pale

        with TemporaryDirectory() as tmp, chdir(tmp):
            write_scene(Path(tmp))
            renderer = pale.Renderer(tmp, "scene.xml", "points.ply", dict(
                logging=5, path_samples=2, adjoint_spp=2, renderer_seed=137))
            try:
                renderer.set_point_scale(.5, 0, 0)
                renderer.set_point_scale(.75, 1, 0)
                radius = renderer.get_point_parameters()["scale"][0].copy()
                target = np.zeros_like(renderer.render_forward("camera")["camera"]["raw"])
                renderer.upload_training_targets({"camera": target})
                gradients, _ = renderer.render_rgb_loss_backward(["camera"])
                grad = radius * gradients["scale"][0]
                self.assertGreater(np.linalg.norm(grad), 0.)
                options = dict(learning_rate_scale=.02, adam_beta1=.5, adam_beta2=.75, adam_epsilon=.01)
                renderer.apply_device_training_step(options)
                state = renderer.capture_device_adam_state()
                np.testing.assert_allclose(state["scale_m"][0], .5 * grad, rtol=1e-5)
                np.testing.assert_allclose(state["scale_v"][0], .25 * grad**2, rtol=1e-5)
                renderer.sync_point_parameters_from_gpu()
                expected = radius * np.exp(-.02 * grad / (np.abs(grad) + .01))
                np.testing.assert_allclose(renderer.get_point_parameters()["scale"][0], expected, rtol=1e-6)

                mask = np.zeros(target.shape[:2], dtype=np.float32)
                renderer.upload_training_targets({"camera": target}, rgb_weights={"camera": mask})
                renderer.render_training_step(["camera"], options)
                next_state = renderer.capture_device_adam_state()
                np.testing.assert_allclose(next_state["scale_m"][0], .5 * state["scale_m"][0])
                np.testing.assert_allclose(next_state["scale_v"][0], .75 * state["scale_v"][0])
            finally:
                del renderer

    def test_absolute_gradient_reduces_pixels_and_preserves_signed_adam(self):
        for spp in (8, 9, 16, 17, 32):
            with self.subTest(spp=spp):
                self._check_absolute_gradient(spp)

    def _check_absolute_gradient(self, spp):
        import pale

        with TemporaryDirectory() as tmp, chdir(tmp):
            write_scene(Path(tmp), second_receiver=True)
            settings = dict(integrator="path_tracing", surfel_bsdf="ggx", logging=5,
                            path_samples=spp, adjoint_spp=spp, path_bounces=3, renderer_seed=137,
                            adjoint_short_path_cache=True, adjoint_shadow_footprint_samples=0)
            options = dict(densification_image_space=True, alpha_loss_weight=0.)
            key = "clone_image_signal_per_camera"
            r = pale.Renderer(tmp, "scene.xml", "points.ply", settings)
            try:
                # The two diagonal pixels pull the footprint in opposite directions.
                # Isolate each pixel with an identical path sample sequence.
                raw = r.render_forward()["camera"]["raw"].copy()
                signals = []
                pixels = [(0, 0), (4, 4)]
                for subset in (pixels[:1], pixels[1:], pixels):
                    target = raw.copy()
                    for y, x in subset:
                        target[y, x, :3] += 1.
                    r.upload_training_targets({"camera": target})
                    _, result = r.render_rgb_loss_backward(["camera"], options)
                    signals.append(result["gradient_stats"][key].copy())
                _, result = r.render_rgb_loss_backward(["camera"], dict(options, densification_abs_gradient=True))
                absolute = result["gradient_stats"][key]
                np.testing.assert_allclose(signals[2], signals[0] + signals[1], rtol=2e-4, atol=1e-8)
                np.testing.assert_allclose(absolute, np.abs(signals[0]) + np.abs(signals[1]), rtol=2e-4, atol=1e-8)
                self.assertTrue(np.all(absolute[0, 0, :2] > np.abs(signals[2][0, 0, :2])))
                np.testing.assert_array_equal(absolute[-1], 0.)  # fixed light
                with self.assertRaisesRegex(ValueError, "densification_image_space"):
                    r.render_rgb_loss_backward(["camera"], dict(densification_abs_gradient=True))
            finally:
                del r

            def step(enabled):
                renderer = pale.Renderer(tmp, "scene.xml", "points.ply", settings)
                try:
                    renderer.upload_training_targets({"camera": target})
                    renderer.render_training_step(["camera"], dict(
                        options, learning_rate_position=.001, densification_abs_gradient=enabled,
                        densification_downweight_normal_gradients=enabled,
                        accumulate_densification_stats=True, track_densification_cameras=True))
                    return (renderer.capture_device_adam_state(), renderer.get_densification_stats(),
                            renderer.get_densification_camera_sums())
                finally:
                    del renderer

            signed, rectified = step(False), step(True)
            self.assertGreater(np.linalg.norm(signed[0]["position_m"]), 0.)
            for name in signed[0]:
                np.testing.assert_allclose(signed[0][name], rectified[0][name], rtol=2e-4, atol=1e-9, err_msg=name)
            np.testing.assert_allclose(rectified[2], np.linalg.norm(absolute, axis=-1), rtol=2e-4, atol=1e-8)
            np.testing.assert_allclose(signed[1]["direction_sum"], rectified[1]["direction_sum"], atol=1e-8)
            self.assertGreater(rectified[2][0, 0], signed[2][0, 0])

    def test_densification_counts_each_visible_camera_even_without_replay(self):
        import pale
        import xml.etree.ElementTree as ET

        with TemporaryDirectory() as tmp, chdir(tmp):
            root = Path(tmp)
            write_scene(root)
            scene = ET.fromstring(SCENE)
            for name in ("masked", "miss"):
                sensor = ET.fromstring(SCENE).find("sensor")
                sensor.set("id", name)
                if name == "miss":
                    sensor.find("transform/lookat").attrib.update(origin="10,0,2", target="10,0,0")
                scene.append(sensor)
            ET.ElementTree(scene).write(root / "scene.xml")
            settings = dict(integrator="path_tracing", logging=5, path_samples=2, adjoint_spp=2,
                            path_bounces=2, adjoint_shadow_footprint_samples=0,
                            adjoint_short_path_cache=True, enable_primal_activity_tracking=False)
            options = dict(densification_image_space=True, densification_abs_gradient=True,
                           densification_downweight_normal_gradients=True, return_gradient_stats=True,
                           accumulate_densification_stats=True, track_densification_cameras=True)
            r = pale.Renderer(tmp, "scene.xml", "points.ply", settings)
            try:
                names = r.get_camera_names()
                frames = r.render_forward()
                targets = {name: np.zeros_like(frame["raw"]) for name, frame in frames.items()}
                weights = {name: np.full((5, 5), name != "masked", dtype=np.float32) for name in names}
                r.upload_training_targets(targets, rgb_weights=weights)
                # Reuse the same films in separate backward calls. Other
                # rendered cameras must not leak into the selected subset.
                for name in ("miss", "masked", "camera"):
                    r.render_rgb_backward_from_current_forward([name], options)
                    expected = {"miss": 0, "masked": 1, "camera": 2}[name]
                    np.testing.assert_array_equal(r.get_densification_stats()["position_count"].ravel(),
                                                  [expected, 0])
                separate = r.get_densification_stats()
                r.reset_densification_stats()
                stats = r.render_training_step(names, options)["gradient_stats"]
                np.testing.assert_array_equal(stats["camera_surface_visible"][0],
                                              [name != "miss" for name in names])
                self.assertEqual(stats["clone_signal_record_count_per_camera"][0, names.index("masked")], 0)
                score = np.linalg.norm(stats["clone_image_signal_per_camera"][0, names.index("camera")])
                self.assertGreater(score, 0)
                combined = r.get_densification_stats()
                np.testing.assert_array_equal(combined["position_count"].ravel(), [2, 0])
                np.testing.assert_allclose(combined["position_sum"].ravel(), [score, 0], rtol=2e-5)
                np.testing.assert_allclose(r.get_densification_camera_sums()[0],
                                           [score if name == "camera" else 0 for name in names], rtol=2e-5)
                for key in combined:
                    np.testing.assert_allclose(combined[key], separate[key], rtol=2e-5, atol=1e-8)
            finally:
                del r

            # The one-camera preset reuses a single film. A miss must clear
            # the previous camera's visibility even with no replay records.
            shared = pale.Renderer(tmp, "scene.xml", "points.ply", settings | {"single_camera_buffers": True})
            try:
                shared.upload_training_targets(targets, rgb_weights=weights)
                for name, count in (("masked", 1), ("miss", 1), ("masked", 2)):
                    shared.render_rgb_training_step([name], options)
                    window = shared.get_densification_stats()
                    np.testing.assert_array_equal(window["position_count"].ravel(), [count, 0])
                    np.testing.assert_array_equal(window["position_sum"], 0.)
            finally:
                del shared

    def test_many_surfel_lights_preserve_sampled_endpoints(self):
        import pale
        from losses import compute_l2_grad

        with TemporaryDirectory() as tmp, chdir(tmp):
            # Above both queue limits if each light is assigned its own grid.
            write_scene(Path(tmp), lamp_surfels=19)
            settings = dict(integrator="path_tracing", surfel_bsdf="ggx", logging=5,
                            renderer_seed=137, path_samples=8, adjoint_spp=8, path_bounces=3,
                            path_light_samples=1, adjoint_shadow_footprint_samples=0,
                            point_hit_batch_size=8, adjoint_short_path_cache=True,
                            emitter_response_matrix=np.eye(3).tolist())
            target = np.full((5, 5, 4), .5, np.float32)
            options = dict(denoise_forward=False, denoise_adjoint_source=False, alpha_loss_weight=0.)
            r = pale.Renderer(tmp, "scene.xml", "points.ply", settings)
            try:
                scene = r.get_profiling_stats()["scene"]
                self.assertEqual((scene["light_count"], scene["shadow_group_count"]), (19, 1))
                # All 25 pixels hit. Only eight prefixes fit on the first
                # gather, so the cold pass must retry the remaining rays.
                r.upload_training_targets({"camera": target})
                cold, _ = r.render_rgb_loss_backward(["camera"], options)
                queued = r.render_forward()["camera"]["raw"].copy()
                # Traversal counters force inline shadows with the same random draws.
                r.set_profiling_enabled(timers=False, counters=True)
                inline = r.render_forward()["camera"]["raw"].copy()
                r.set_profiling_enabled(timers=False, counters=False)
                self.assertGreater(inline[..., :3].sum(), 0.)
                np.testing.assert_allclose(queued, inline, rtol=2e-5, atol=2e-7)

                # An independent backward call retraces the primary rays. The
                # paired loss can instead reuse the batched gather's cache.
                paired, _ = r.render_rgb_loss_backward(["camera"], options)
                source = compute_l2_grad(queued[..., :3], target[..., :3])
                independent, _ = r.render_backward({"camera": source})
            finally:
                del r

            r = pale.Renderer(tmp, "scene.xml", "points.ply", dict(settings, adjoint_short_path_cache=False))
            try:
                r.upload_training_targets({"camera": target})
                uncached, _ = r.render_rgb_loss_backward(["camera"], options)
                for key in ("position", "rotation", "scale", "opacity", "albedo", "beta",
                            "roughness", "metalness", "emission"):
                    for mode, grads in (("cold", cold), ("warm", paired), ("independent", independent)):
                        np.testing.assert_allclose(grads[key], uncached[key], rtol=2e-4, atol=2e-7,
                                                   err_msg=f"{mode} {key}")
                # A draw must route gradients to the actual sampled light.
                self.assertTrue(np.all(np.linalg.norm(paired["emission"][1:], axis=1) > 0))
            finally:
                del r

    def test_fused_surfel_replay_matches_gradient_diagnostics(self):
        import pale

        with TemporaryDirectory() as tmp, chdir(tmp):
            write_scene(Path(tmp), lamp_surfels=19, backlight=True)
            settings = dict(integrator="path_tracing", surfel_bsdf="ggx", stable_ggx=True, logging=5,
                            renderer_seed=137, path_samples=8, adjoint_spp=8, path_bounces=3,
                            path_light_samples=1, adjoint_shadow_footprint_samples=0,
                            point_hit_batch_size=8, adjoint_short_path_cache=True, single_camera_buffers=True)
            target = np.random.default_rng(42).uniform(.1, .7, (5, 5, 4)).astype(np.float32)
            rates = {f"learning_rate_{key}": .001 for key in (
                "position", "rotation", "scale", "opacity", "beta", "albedo", "roughness", "metalness")}

            def step(diagnostics):
                r = pale.Renderer(tmp, "scene.xml", "points.ply", settings)
                try:
                    r.upload_training_targets({"camera": target})
                    result = r.render_training_step(["camera"], dict(
                        rates, return_gradient_stats=diagnostics, alpha_loss_weight=.2,
                        accumulate_densification_stats=True, track_densification_cameras=True,
                        densification_image_space=True))
                    self.assertEqual("gradient_stats" in result, diagnostics)
                    if diagnostics:
                        counts = result["gradient_stats"]["position_record_count_per_camera"]
                        self.assertGreater(counts[-1].sum(), 0)  # Backlight records include zero contributions.
                    losses = {k: result[k]["camera"] for k in ("rgb_loss_values", "alpha_loss_values")}
                    return dict(losses, **r.capture_device_adam_state(), **r.get_densification_stats(),
                                camera_sums=r.get_densification_camera_sums())
                finally:
                    del r

            fast, reference = step(False), step(True)
            self.assertGreater(np.linalg.norm(reference["position_m"]), 0.)
            self.assertGreater(reference["camera_sums"].sum(), 0.)
            for key, value in reference.items():
                np.testing.assert_allclose(fast[key], value, rtol=2e-4, atol=2e-7, err_msg=key)

    def test_single_camera_buffers_reuse_storage_but_preserve_camera_slots(self):
        import pale
        import xml.etree.ElementTree as ET

        with TemporaryDirectory() as tmp, chdir(tmp):
            root = Path(tmp)
            write_scene(root, second_receiver=True)
            scene = ET.fromstring(SCENE)
            other = ET.fromstring(SCENE).find("sensor")
            other.set("id", "wide")
            other.find("film/integer[@name='width']").set("value", "11")
            other.find("transform/lookat").set("origin", "0.5,0,2")
            scene.append(other)
            ET.ElementTree(scene).write(root / "scene.xml")
            settings = dict(integrator="path_tracing", logging=5, path_samples=2, adjoint_spp=2,
                            path_bounces=2, path_light_samples=1, emitter_samples=1,
                            adjoint_shadow_footprint_samples=0, renderer_seed=137)
            full = pale.Renderer(tmp, "scene.xml", "points.ply", settings)
            shared = pale.Renderer(tmp, "scene.xml", "points.ply", settings | {"single_camera_buffers": True})
            try:
                frames = full.render_forward(front_depth=True, depth_provenance=True)
                names = full.get_camera_names()
                self.assertEqual(shared.get_training_camera_names(), names)
                self.assertEqual(full.get_backward_allocation_stats()["sensor_buffer_count"], 2)
                self.assertEqual(shared.get_backward_allocation_stats()["sensor_buffer_count"], 1)
                targets = {name: np.full_like(frame["raw"], .1 + .2 * names.index(name))
                           for name, frame in frames.items()}
                full.upload_training_targets(targets)
                shared.upload_training_targets(targets)
                options = dict(alpha_loss_weight=.2, use_normal_consistency=True,
                               normal_consistency_weight=.01,
                               accumulate_densification_stats=True, track_densification_cameras=True,
                               densification_image_space=True)
                expected = full.evaluate_loss_from_current_forward(names, options)
                for name in ("camera", "wide", "camera"):
                    frame = shared.render_forward(name, front_depth=True, depth_provenance=True)[name]
                    for key in frames[name]:
                        np.testing.assert_array_equal(frame[key], frames[name][key], err_msg=key)
                    actual = shared.evaluate_loss_from_current_forward([name], options)
                    for key in expected:
                        self.assertAlmostEqual(actual[key][name], expected[key][name], places=6)
                with self.assertRaisesRegex(RuntimeError, "different camera"):
                    shared.evaluate_loss_from_current_forward(["wide"])
                with self.assertRaisesRegex(ValueError, "camera name"):
                    shared.render_forward()
                with self.assertRaisesRegex(ValueError, "one camera"):
                    shared.render_training_step(names, options)
                # Allocate lazy buffers on the smaller view first, then reuse
                # them for a larger film and again after a BVH rebuild.
                for name in ("camera", "wide", "camera"):
                    if name == "wide":
                        full.rebuild_bvh()
                        shared.rebuild_bvh()
                    a = full.render_training_step([name], options)
                    b = shared.render_training_step([name], options)
                    self.assertAlmostEqual(a["loss_values"][name], b["loss_values"][name], places=6)
                    self.assertAlmostEqual(a["regularizer_loss_state"]["total_normal_loss_weighted"],
                                           b["regularizer_loss_state"]["total_normal_loss_weighted"], places=6)
                    np.testing.assert_allclose(full.get_densification_camera_sums(),
                                               shared.get_densification_camera_sums(), rtol=2e-5, atol=1e-7)
                    self.assertEqual(shared.get_backward_allocation_stats()["sensor_adjoint_bytes"], 44 * 11 * 5)
            finally:
                del shared, full

    def _trace_grazing_ray(self, *, continuation=False, **options):
        import pale

        with TemporaryDirectory() as tmp, chdir(tmp):
            write_scene(Path(tmp), second_receiver=True)
            settings = dict(integrator="path_tracing", logging=5, surfel_bsdf="ggx",
                            renderer_seed=137, path_bounces=1, local_layer_depth_epsilon=.005,
                            path_samples=256 if continuation else 16, adjoint_spp=256 if continuation else 8,
                            path_light_samples=0 if continuation else 1, emitter_samples=1,
                            emitter_response_matrix=np.eye(3).tolist())
            settings.update(options)
            renderer = pale.Renderer(tmp, "scene.xml", "points.ply", settings)
            try:
                params = renderer.get_point_parameters()
                params["opacity"][0] = 1.
                if continuation:
                    # BSDF sampling is the only way to reach this off-axis lamp.
                    # All hits lie within h along the normal, many beyond h along the ray.
                    params["position"][2] = [.007, 0., .003]
                    params["scale"][2] = [.0055, .0055]
                    params["beta"][2] = -1.
                else:
                    # The centre pixel sees only the lower disk. Its shadow ray
                    # crosses the blocker at t ~ .0095 and normal distance .003.
                    params["position"][1] = [.009, 0., .003]
                    params["scale"][1] = [.001, .001]
                    params["beta"][1] = -3.
                    params["position"][2] = [.51, 0., .17]
                    params["scale"][2] = [.025, .025]
                renderer.apply_point_optimization(params)
                rgb = renderer.render_forward()["camera"]["raw"][2, 2, :3].copy()
                seed = np.zeros((5, 5, 3), np.float32)
                seed[2, 2, 0] = 1.
                gradients, _ = renderer.render_backward({"camera": seed})
                return rgb, gradients
            finally:
                del renderer

    def test_shadow_exclusion_uses_outgoing_normal_distance_in_both_passes(self):
        for options in (dict(integrator="direct", point_hit_batch_size=1),
                        dict(integrator="hybrid", share_local_layer_direct_lighting=True),
                        dict(adjoint_short_path_cache=True, ggx_slab_shading_normal=True),
                        dict(adjoint_short_path_cache=False, adjoint_shadow_footprint_samples=1)):
            with self.subTest(options=options):
                blocked, hit = self._trace_grazing_ray(local_layer_depth_mode="symmetric_ray_depth", **options)
                clear, skipped = self._trace_grazing_ray(local_layer_depth_mode="normal_distance", **options)
                self.assertGreater(clear[0], blocked[0])
                self.assertLess(hit["opacity"][1], -1.e-6)
                self.assertEqual(skipped["opacity"][1], 0.)
                np.testing.assert_array_equal(skipped["position"][1], 0.)
                self.assertGreater(skipped["albedo"][0, 0], 0.)

    def test_shadow_exclusion_stops_at_normal_tolerance_or_grazing_cap(self):
        # A .002 slab ends before the blocker. With h=.005, a .75 cosine
        # floor also limits the exclusion to .0067 along this grazing ray.
        for options in (dict(local_layer_depth_epsilon=.002), dict(local_layer_min_view_cosine=.75)):
            with self.subTest(options=options):
                _, gradients = self._trace_grazing_ray(local_layer_depth_mode="normal_distance", **options)
                self.assertLess(gradients["opacity"][1], -1.e-6)

    def test_continuation_exclusion_uses_outgoing_normal_distance_in_both_passes(self):
        for cached in (True, False):
            with self.subTest(cached=cached):
                options = dict(continuation=True, adjoint_short_path_cache=cached)
                visible, hit = self._trace_grazing_ray(local_layer_depth_mode="symmetric_ray_depth", **options)
                hidden, skipped = self._trace_grazing_ray(local_layer_depth_mode="normal_distance", **options)
                self.assertGreater(visible[0], 0.)
                self.assertGreater(hit["emission"][2, 0], 0.)
                np.testing.assert_array_equal(hidden, 0.)
                np.testing.assert_array_equal(skipped["emission"][2], 0.)

    def test_parallel_slab_keeps_normal_gap_across_views(self):
        import pale

        with TemporaryDirectory() as tmp, chdir(tmp):
            write_scene(Path(tmp), second_receiver=True)
            settings = dict(integrator="path_tracing", surfel_bsdf="ggx", ggx_slab_shading_normal=True,
                            path_samples=1, path_bounces=1, logging=5, local_layer_depth_mode="normal_distance",
                            local_layer_depth_epsilon=.05, local_layer_min_view_cosine=.1)
            renderer = pale.Renderer(tmp, "scene.xml", "points.ply", settings)
            for angle in (0., 60., 80.):
                for index in (0, 1):
                    renderer.set_point_rotation_degrees(angle, 1, index)
                for gap in (.04, .06):
                    with self.subTest(angle=angle, gap=gap):
                        # Recenter the parallel disks on the ray at fixed plane separation.
                        renderer.set_point_translation(-gap / np.cos(np.deg2rad(angle)), 2, 1)
                        image = renderer.render_forward()["camera"]
                        self.assertEqual(image["intra_slab_depth_active_slab_count"][2, 2], int(gap < .05))

    def test_grazing_slab_membership_precedes_ggx_normal_blending(self):
        import pale

        with TemporaryDirectory() as tmp, chdir(tmp):
            write_scene(Path(tmp), second_receiver=True)
            for value in (0., 1.01, np.nan):
                with self.assertRaisesRegex(ValueError, "local_layer_min_view_cosine"):
                    pale.Renderer(tmp, "scene.xml", "points.ply", dict(local_layer_min_view_cosine=value))

            def sample(batch, floor, blend, mode="normal_distance"):
                settings = dict(integrator="path_tracing", surfel_bsdf="ggx", ggx_slab_shading_normal=blend,
                                path_samples=64, path_bounces=1, logging=5, point_hit_batch_size=batch,
                                local_layer_depth_mode=mode, local_layer_depth_epsilon=.05,
                                local_layer_min_view_cosine=floor, intra_slab_depth_weight=1.)
                renderer = pale.Renderer(tmp, "scene.xml", "points.ply", settings)
                # Centre ray gap 0.08, projected gap 0.04. A floor of 0.75
                # caps the ray interval at 0.067, while 0.5 admits both hits.
                renderer.set_point_rotation_degrees(60., 1, 0)
                renderer.set_point_rotation_degrees(25., 1, 1)
                image = renderer.render_forward()["camera"]
                count = image["intra_slab_depth_active_slab_count"][2, 2]
                source = np.zeros((5, 5), np.float32)
                source[2, 2] = 1.
                grad = renderer.render_surface_regularizers_backward(
                    ["camera"], {}, {}, {}, {"camera": source})["intra_slab_depth"]["position"]
                self.assertEqual(bool(np.linalg.norm(grad) > 0), bool(count))
                return count, image["raw"][2, 2, :3].copy()

            for batch in (1, 8):
                with self.subTest(batch=batch):
                    self.assertEqual(sample(batch, .05, True, "symmetric_ray_depth")[0], 0)
                    self.assertEqual(sample(batch, .75, True)[0], 0)
                    grouped, blended = sample(batch, .5, True)
                    plain, unblended = sample(batch, .5, False)
                    self.assertEqual((grouped, plain), (1, 1))
                    self.assertFalse(np.allclose(blended, unblended))

    def test_black_background_reverses_spurious_hit_alpha_gradient(self):
        import pale
        from losses import camera_loss_targets

        with TemporaryDirectory() as tmp, chdir(tmp):
            write_scene(Path(tmp))
            renderer = pale.Renderer(tmp, "scene.xml", "points.ply", dict(
                integrator="path_tracing", surfel_bsdf="ggx", ggx_slab_shading_normal=True,
                path_samples=8, adjoint_spp=8, path_bounces=2, renderer_seed=137,
                adjoint_shadow_footprint_samples=0, logging=5))
            try:
                # Disable RGB gradients so the opacity derivative only measures coverage.
                weights = {"camera": np.zeros((5, 5), dtype=np.float32)}
                black = {"camera": np.zeros((5, 5, 3), dtype=np.float32)}
                options = dict(alpha_loss_weight=.25, alpha_loss_absolute=True, alpha_loss_opacity_only=True)
                for infer in [False, True]:
                    renderer.upload_training_targets(
                        camera_loss_targets(black, black_background=infer), rgb_weights=weights)
                    gradient, stats = renderer.render_rgb_loss_backward(["camera"], options)
                    sign = 1. if infer else -1.
                    self.assertGreater(sign * float(gradient["opacity"].flat[0]), 0.)
                    self.assertEqual(stats["rgb_loss_values"]["camera"], 0.)
                    alpha = renderer.render_forward()["camera"]["raw"][..., 3]
                    expected = .25 * np.mean(np.abs(alpha - float(not infer)))
                    self.assertAlmostEqual(stats["alpha_loss_values"]["camera"], expected, places=5)
            finally:
                del renderer

    def test_long_camera_ids_remain_distinct_in_sensor_selection(self):
        import pale
        import xml.etree.ElementTree as ET

        with TemporaryDirectory() as tmp, chdir(tmp):
            root = Path(tmp)
            write_scene(root)
            names = ["Train_084_Pendant", "Train_084_Pendant_Front", "x" * 127]
            scene = ET.Element("scene", version="3.0.0")
            for name in names:
                sensor = ET.fromstring(SCENE).find("sensor")
                sensor.set("id", name)
                scene.append(sensor)
            ET.ElementTree(scene).write(root / "scene.xml")
            renderer = pale.Renderer(tmp, "scene.xml", "points.ply", dict(logging=5, path_samples=1))
            try:
                self.assertCountEqual(renderer.get_camera_names(), names)
                self.assertCountEqual(renderer.get_training_camera_names(), names)
                for name in names:
                    self.assertEqual(list(renderer.render_forward(camera_name=name)), [name])
            finally:
                del renderer

    def test_oversized_camera_id_is_rejected_before_truncation(self):
        import pale

        with TemporaryDirectory() as tmp, chdir(tmp):
            root = Path(tmp)
            write_scene(root)
            name = "ø" * 64  # 128 bytes in UTF-8.
            (root / "scene.xml").write_text(SCENE.replace('id="camera"', f'id="{name}"'), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Camera ID exceeds 127 bytes"):
                pale.Renderer(tmp, "scene.xml", "points.ply", dict(logging=5))

    def test_rgb_pixel_weights_scale_the_camera_source_for_all_ggx_parameters(self):
        import pale
        from losses import compute_l2_grad, compute_l2_loss

        with TemporaryDirectory() as tmp, chdir(tmp):
            write_scene(Path(tmp))
            renderer = pale.Renderer(tmp, "scene.xml", "points.ply", dict(
                integrator="path_tracing", surfel_bsdf="ggx", renderer_seed=137, path_bounces=2,
                path_samples=8, adjoint_spp=8, adjoint_shadow_footprint_samples=0, logging=5))
            try:
                params = renderer.get_point_parameters()
                params["roughness"][0] = .45
                params["metalness"][0] = .6
                renderer.apply_point_optimization(params)
                raw = renderer.render_forward()["camera"]["raw"].copy()
                target = np.random.default_rng(42).uniform(.05, .6, raw.shape).astype(np.float32)
                rgb, ref = raw[..., :3], target[..., :3]
                weights = np.linspace(.1, .95, raw.shape[0]*raw.shape[1], dtype=np.float32).reshape(raw.shape[:2])
                renderer.upload_training_targets({"camera": target}, rgb_weights={"camera": weights})
                options = dict(rgb_huber_delta=.1, alpha_loss_weight=.25)
                native, info = renderer.render_rgb_loss_backward(["camera"], options)
                expected_loss = compute_l2_loss(rgb, ref, rgb_huber_delta=.1, rgb_weights=weights)
                self.assertAlmostEqual(info["rgb_loss_values"]["camera"], expected_loss, places=6)
                self.assertAlmostEqual(info["l2_loss_values"]["camera"], compute_l2_loss(rgb, ref), places=6)
                source = np.empty_like(raw)
                source[..., :3] = np.clip(rgb-ref, -.1, .1) * weights[..., None] / rgb.size
                source[..., 3] = .25 * (raw[..., 3]-target[..., 3]) / weights.size
                np.testing.assert_allclose(compute_l2_grad(rgb, ref, rgb_huber_delta=.1, rgb_weights=weights),
                                           source[..., :3], rtol=2e-6)
                explicit, _ = renderer.render_backward({"camera": source})
                for key in ("position", "rotation", "scale", "opacity", "beta", "albedo", "roughness", "metalness", "emission"):
                    self.assertGreater(np.linalg.norm(explicit[key]), 0, key)
                    np.testing.assert_allclose(native[key], explicit[key], rtol=2e-4, atol=2e-7, err_msg=key)
                renderer.upload_training_targets({"camera": target})
                renderer.render_forward()
                plain = renderer.evaluate_loss_from_current_forward(["camera"], options)
                self.assertAlmostEqual(plain["rgb_loss_values"]["camera"], compute_l2_loss(rgb, ref, rgb_huber_delta=.1), places=6)
                self.assertAlmostEqual(plain["alpha_loss_values"]["camera"], info["alpha_loss_values"]["camera"], places=6)
            finally:
                del renderer

    def test_normal_consistency_matches_host_loss_and_adjoints(self):
        import pale
        from training_helpers import compute_normal_consistency_loss_and_adjoints

        cwd = Path.cwd()
        with TemporaryDirectory() as tmp:
            write_scene(Path(tmp))
            settings = dict(integrator="direct", logging=4, normal_consistency_mode="2dgs",
                            normal_consistency_weight=0.25)
            try:
                renderer = pale.Renderer(tmp, "scene.xml", "points.ply", settings)
                try:
                    camera = "camera"
                    image = renderer.render_forward()[camera]
                    visible, depth = image["visible_normal"], image["normal_from_depth"]
                    valid = (visible[..., 3] > 0) & (depth[..., 3] > 0)
                    self.assertGreater(valid.sum(), 0)
                    self.assertLess(valid.sum(), (visible[..., 3] > 0).sum())
                    renderer.upload_training_targets({camera: image["raw"]})
                    options = dict(use_normal_consistency=True, normal_consistency_weight=0.25)
                    for mode in ("2dgs", "pgsr"):
                        with self.subTest(mode=mode):
                            # The 2DGS case inherits the renderer setting. PGSR overrides it for one call.
                            if mode == "pgsr":
                                options["normal_consistency_mode"] = mode
                            loss, visible_seed, depth_seed = compute_normal_consistency_loss_and_adjoints(
                                visible, depth, 0.25, image["world_to_camera_rotation"], normal_consistency_mode=mode)
                            native = renderer.render_forward_surface_regularizer_loss_and_adjoint([camera], options)
                            self.assertAlmostEqual(native["total_normal_loss_weighted"], loss, places=6)
                            seeded = renderer.render_surface_regularizers_backward_from_current_adjoint(
                                [camera], True)["normal_consistency"]
                            explicit = renderer.render_surface_regularizers_backward(
                                [camera], {}, {camera: visible_seed}, {camera: depth_seed}, {}
                            )["normal_consistency"]
                            for key in ("position", "rotation", "scale"):
                                np.testing.assert_allclose(seeded[key], explicit[key], atol=1e-6, rtol=2e-5)
                            step = renderer.render_training_step([camera], options)
                            self.assertAlmostEqual(step["regularizer_loss_state"]["total_normal_loss_weighted"],
                                                   loss, places=6)
                finally:
                    del renderer
            finally:
                os.chdir(cwd)

    def test_primary_cache_matches_single_samples_after_refit(self):
        import pale
        from losses import compute_l2_grad

        cwd = Path.cwd()
        with TemporaryDirectory() as tmp:
            write_scene(Path(tmp))
            settings = dict(integrator="path_tracing", renderer_seed=137, path_bounces=2,
                            path_samples=2, adjoint_bounces=2, adjoint_spp=8, point_hit_batch_size=1,
                            adjoint_shadow_footprint_samples=0,
                            emitter_response_matrix=np.eye(3).tolist(), logging=4)
            try:
                renderer = pale.Renderer(tmp, "scene.xml", "points.ply", settings)
                try:
                    prior = None
                    for move in (False, True):
                        if move:
                            params = {k: np.ascontiguousarray(v) for k, v in renderer.get_point_parameters().items()}
                            params["position"][0, 0] += 0.3
                            renderer.apply_point_optimization(params)
                        samples = []
                        for sample in (4, 5):
                            renderer.set_forward_path_sampling(2, 1, sample)
                            samples.append(renderer.render_forward()["camera"]["raw"].copy())
                        renderer.set_forward_path_sampling(2, 2, 4)
                        raw = renderer.render_forward()["camera"]["raw"].copy()
                        np.testing.assert_array_equal(raw, np.mean(samples, axis=0))
                        if prior is not None:
                            self.assertFalse(np.array_equal(raw, prior))
                        prior = raw
                        target = np.zeros_like(raw)
                        renderer.upload_training_targets({"camera": target})
                        options = dict(denoise_forward=False, denoise_adjoint_source=False, alpha_loss_weight=0.)
                        paired, _ = renderer.render_rgb_loss_backward(["camera"], options)
                        source = np.zeros_like(raw)
                        source[..., :3] = compute_l2_grad(raw[..., :3], target[..., :3])
                        independent, _ = renderer.render_backward({"camera": source})
                        for key in ("position", "rotation", "scale", "opacity", "albedo", "emission"):
                            np.testing.assert_allclose(paired[key], independent[key], rtol=2e-5, atol=2e-7, err_msg=key)
                finally:
                    del renderer
            finally:
                os.chdir(cwd)

    def test_direct_emission_gradient_matches_finite_difference(self):
        import pale

        cwd = Path.cwd()
        with TemporaryDirectory() as tmp:
            write_scene(Path(tmp))
            settings = dict(integrator="direct", surfel_bsdf="lambertian", logging=4,
                            renderer_seed=137, emitter_samples=8, path_samples=64, adjoint_spp=256,
                            emitter_response_matrix=np.eye(3).tolist())
            try:
                r = pale.Renderer(tmp, "scene.xml", "points.ply", settings)
                try:
                    raw = r.render_forward()["camera"]["raw"]
                    source = np.zeros_like(raw)
                    source[..., 0] = 1.0
                    gradients, _ = r.render_backward({"camera": source})
                    params = {k: np.ascontiguousarray(v) for k, v in r.get_point_parameters().items()}
                    amplitude = params["emission"][1, 0]
                    values = []
                    for change in (-0.5, 0.5):
                        params["emission"][1, 0] = amplitude + change
                        r.apply_point_optimization(params)
                        values.append(r.render_forward()["camera"]["raw"][..., 0].sum(dtype=np.float64))
                    difference = values[1] - values[0]
                    self.assertGreater(difference, 0.0)
                    # Replay and the finite difference use independent area samples.
                    np.testing.assert_allclose(gradients["emission"][1, 0], difference, rtol=0.02)
                finally:
                    del r
            finally:
                os.chdir(cwd)

    def test_native_rejects_retired_keys_before_loading_scene(self):
        import pale

        for key in RETIRED:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Unknown renderer setting"):
                pale.Renderer(".", settings={key: 1})

    def test_forward_and_replay(self):
        import pale

        results = {}
        cwd = Path.cwd()
        with TemporaryDirectory() as tmp:
            for mode in ("direct", "hybrid", "path_tracing"):
                with self.subTest(mode=mode):
                    write_scene(Path(tmp), old_ply=mode == "hybrid")
                    cfg = OptimizationConfig(renderer_settings=RendererSettingsConfig(
                        integrator=mode, path_bounces=1, path_samples=1, adjoint_spp=128,
                        emitter_samples=4, emitter_response_matrix=np.eye(3).tolist(), logging=4))
                    options = cfg.renderer_settings.as_dict(cfg) | {"debug_images": True, "debug_all_surfels": True}
                    try:
                        r = pale.Renderer(tmp, "scene.xml", "points.ply", options)
                        try:
                            raw = r.render_forward()["camera"]["raw"].copy()
                            self.assertGreater(raw[..., :3].sum(), 0)
                            gradients, images = r.render_backward({"camera": np.ones_like(raw)})
                            self.assertTrue(np.isfinite(gradients["position"]).all())
                            self.assertGreater(gradients["emission"][1].sum(), 0)
                            self.assertGreater(gradients["opacity"][0], 0)
                            self.assertIn("camera", images["debug"])
                            self.assertNotIn("shape", r.get_point_parameters())
                            self.assertNotIn("shape", gradients)
                            self.assertNotIn("power", gradients)
                            self.assertEqual(r.get_backward_allocation_stats()["debug_image_bytes"], 25 * 11 * 4)
                            results[mode] = (raw, gradients)
                            r.set_forward_path_sampling(1, 2, 4)
                            batch = r.render_forward()["camera"]["raw"].copy()
                            self.assertTrue(np.isfinite(batch).all())
                            if mode == "direct":
                                camera = r.get_primal_activity_stats()["camera_surface_score"].copy()
                                images = []
                                for index in (4, 5):
                                    r.set_forward_path_sampling(1, 1, index)
                                    images.append(r.render_forward()["camera"]["raw"].copy())
                                np.testing.assert_allclose(batch, np.mean(images, axis=0), atol=1e-6)
                                np.testing.assert_allclose(camera, r.get_primal_activity_stats()["camera_surface_score"])
                        finally:
                            del r
                    finally:
                        os.chdir(cwd)
        # A diffuse primary surface and a single scatter have no hybrid continuation.
        np.testing.assert_allclose(results["direct"][0], results["hybrid"][0], atol=1e-6)
        for key in ("albedo", "emission", "opacity", "position"):
            np.testing.assert_allclose(results["direct"][1][key], results["hybrid"][1][key], atol=2e-5, rtol=2e-5)


class OidnTrainingTests(unittest.TestCase):
    def setUp(self):
        import pale

        if not pale.SUPPORTS_OIDN_TRAINING:
            self.skipTest("pale built without training OIDN")

    def test_hdr_snapshot_and_local_residual(self):
        import pale
        from io_utils import read_rgb_exr
        from losses import compute_l2_grad, compute_l2_loss
        from training_helpers import save_rgb_snapshots

        raw = np.random.default_rng(731).uniform(24, 40, (64, 96, 3)).astype(np.float32)
        pred = pale.denoise_training_rgb(raw)
        self.assertLess(np.mean((pred - 32) ** 2), np.mean((raw - 32) ** 2))
        self.assertGreater(float(pred.mean()), 30.)
        target = pred.copy()
        target[31, 47, 1] += 8.
        expected = (pred - target) / pred.size
        # A one-pixel reference change stays local, even at a sharp edge.
        np.testing.assert_allclose(compute_l2_grad(raw, target, denoise_adjoint_source=True), expected)
        self.assertAlmostEqual(compute_l2_loss(raw, target, denoise_forward=True),
                               compute_l2_loss(pred, target))
        # Matching the raw sample does not force the OIDN estimate to match.
        self.assertGreater(compute_l2_loss(raw, raw, denoise_forward=True), 0.)
        with TemporaryDirectory() as tmp:
            save_rgb_snapshots(Path(tmp), "final", "camera", {"camera": {"raw": raw}}, target,
                               save_rgb=False, save_rgb_denoised=True, save_linear_raw=True)
            restored = read_rgb_exr(Path(tmp) / "linear_denoised_final_camera.exr")
            self.assertEqual(restored.dtype, np.float32)
            np.testing.assert_array_equal(restored, pred)
            np.testing.assert_array_equal(read_rgb_exr(Path(tmp) / "linear_raw_final_camera.exr"), raw)

    def test_native_loss_and_replay_match_explicit_source(self):
        import pale
        from losses import compute_l2_grad, compute_l2_loss

        cwd = Path.cwd()
        with TemporaryDirectory() as tmp:
            write_scene(Path(tmp))
            settings = dict(integrator="path_tracing", surfel_bsdf="lambertian", logging=4,
                            renderer_seed=137, path_bounces=2, adjoint_bounces=2,
                            path_samples=1, adjoint_spp=1, emitter_response_matrix=np.eye(3).tolist())
            try:
                r = pale.Renderer(tmp, "scene.xml", "points.ply", settings)
                try:
                    raw = r.render_forward()["camera"]["raw"].copy()
                    pred = pale.denoise_training_rgb(raw[..., :3])
                    target = np.random.default_rng(24).uniform(.1, .7, raw.shape).astype(np.float32)
                    r.upload_training_targets({"camera": target})
                    raw_loss = compute_l2_loss(raw[..., :3], target[..., :3])
                    alpha = raw[..., 3] - target[..., 3]
                    relative = dict(rgb_huber_delta=.1, rgb_relative_anchor=.1, rgb_relative_floor=.02)
                    modes = ({}, {"rgb_target_scale": .2}, {"rgb_huber_delta": .2},
                             relative, dict(relative, rgb_relative_huber_tail="sqrt"))
                    for invalid in (dict(relative, rgb_relative_huber_tail="unknown"),
                                    dict(rgb_huber_delta=.1, rgb_relative_huber_tail="sqrt")):
                        with self.assertRaises(ValueError):
                            r.evaluate_loss_from_current_forward(["camera"], invalid)
                    for forward, adjoint, hdr in product((False, True), (True, False), modes):
                        rgb = dict(denoise_forward=forward, denoise_adjoint_source=adjoint, **hdr)
                        opts = dict(rgb, alpha_loss_weight=.25)
                        expected = compute_l2_loss(pred if forward else raw[..., :3], target[..., :3], **hdr)
                        self.assertAlmostEqual(compute_l2_loss(raw[..., :3], target[..., :3], **rgb), expected)
                        r.render_forward()
                        values = r.evaluate_loss_from_current_forward(["camera"], opts)
                        self.assertAlmostEqual(values["rgb_loss_values"]["camera"], expected, places=6)
                        # Evaluating a denoised loss leaves the framebuffer untouched.
                        values = r.evaluate_loss_from_current_forward(["camera"])
                        self.assertAlmostEqual(values["rgb_loss_values"]["camera"], raw_loss, places=6)
                        native, info = r.render_rgb_loss_backward(["camera"], opts)
                        self.assertAlmostEqual(info["rgb_loss_values"]["camera"], expected, places=6)
                        self.assertAlmostEqual(info["l2_loss_values"]["camera"], raw_loss, places=6)
                        self.assertAlmostEqual(info["alpha_loss_values"]["camera"], .125 * np.mean(alpha**2), places=6)
                        source = np.empty_like(raw)
                        source[..., :3] = compute_l2_grad(pred if adjoint else raw[..., :3], target[..., :3], **hdr)
                        np.testing.assert_allclose(compute_l2_grad(raw[..., :3], target[..., :3], **rgb), source[..., :3])
                        source[..., 3] = .25 * alpha / alpha.size
                        explicit, _ = r.render_backward({"camera": source})
                        for key in ("position", "rotation", "scale", "albedo", "opacity", "emission"):
                            np.testing.assert_allclose(native[key], explicit[key], rtol=2e-4, atol=2e-7, err_msg=key)
                        # With one lamp and identity RGB response the same-path
                        # red emission derivative would be raw red / lamp red.
                        same_path = np.sum(raw[..., 0] * source[..., 0]) / 40.
                        self.assertGreater(abs(native["emission"][1, 0] - same_path), 1.e-8)
                    step = r.render_training_step(["camera"], opts)
                    self.assertAlmostEqual(step["rgb_loss_values"]["camera"], expected, places=6)
                finally:
                    del r
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()

"""Renderer integration tests; run with a rebuilt pale module on PYTHONPATH."""

import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pale


class MedianDepthTest(unittest.TestCase):
    def setUp(self):
        self.original_directory = Path.cwd()
        self.temporary_directory = tempfile.TemporaryDirectory(prefix="pale-median-test-")
        self.root = Path(self.temporary_directory.name)
        self.renderer = None
        (self.root / "scene.xml").write_text('''<scene version="3.0.0">
  <sensor type="perspective" id="camera">
    <string name="camera_model" value="pinhole_intrinsics"/>
    <float name="near_clip" value="0.01"/><float name="far_clip" value="100"/>
    <float name="fx" value="4"/><float name="fy" value="4"/>
    <float name="cx" value="2"/><float name="cy" value="2"/>
    <transform name="to_world">
      <lookat origin="0,0,0" target="0,0,-1" up="0,1,0"/>
    </transform>
    <film type="hdrfilm">
      <integer name="width" value="4"/><integer name="height" value="4"/>
    </film>
  </sensor>
</scene>
''')
        properties = "x y z rot_w rot_x rot_y rot_z su sv albedo_r albedo_g albedo_b opacity beta shape power".split()
        (self.root / "points.ply").write_text(
            "ply\nformat ascii 1.0\nelement vertex 2\n"
            + "".join(f"property float {name}\n" for name in properties)
            + "end_header\n"
            + "0 0 -1.0 1 0 0 0 1 1 0.5 0.5 0.5 0.4 0 0 0\n"
            + "0 0 -1.2 1 0 0 0 1 1 0.5 0.5 0.5 0.5 0 0 0\n"
        )

    def tearDown(self):
        self.renderer = None
        os.chdir(self.original_directory)
        self.temporary_directory.cleanup()

    def render(self, batch_size, opacity=None, **options):
        self.renderer = None
        settings = {
            "logging": 5, "integrator": "path_tracing", "path_bounces": 1, "path_samples": 1,
            "adjoint_bounces": 1, "adjoint_spp": 1,
            "point_hit_batch_size": batch_size, "local_layer_depth_epsilon": 0.05,
            "max_splat_events_per_ray": 8, "max_local_surfel_hits": 8,
        }
        settings.update(options)
        self.renderer = pale.Renderer(str(self.root), "scene.xml", "points.ply", settings)
        if opacity is not None:
            for index in range(2):
                self.renderer.set_point_opacity(opacity, index)
        camera = self.renderer.get_camera_names()[0]
        return self.renderer.render_forward()[camera]

    def test_front_depth_is_independent_and_matches_two_opacity_crossings(self):
        for batch in (1, 6):
            low, high = [self.render(batch, median_depth_threshold=t,
                                     median_depth_retain_last_hit=False)["median_depth"]
                         for t in (.35, .65)]
            expected = np.where(high > 0, low, 0)
            self.assertAlmostEqual(float(expected[2, 2]), 1.)
            original = self.render(batch, median_depth_threshold=.9, median_depth_retain_last_hit=True)
            self.assertNotIn("front_depth", original)
            camera = self.renderer.get_camera_names()[0]
            depth = self.renderer.render_forward(camera, front_depth=True)[camera]
            np.testing.assert_array_equal(depth["front_depth"], expected)
            for key in ("median_depth", "mean_depth", "visible_normal", "image"):
                np.testing.assert_array_equal(depth[key], original[key])
            self.assertNotIn("front_depth", self.renderer.render_forward()[camera])
            # .4 + .6*.4 = .64. Crossing only the lower threshold is insufficient.
            self.renderer.set_point_opacity(.4, 1)
            weak = self.renderer.render_forward(front_depth=True)[camera]
            self.assertGreater(float(weak["median_depth"][2, 2]), 0.)
            np.testing.assert_array_equal(weak["front_depth"], 0.)

    def test_front_depth_rejects_truncated_rays_without_coverage(self):
        out = self.render(1, max_splat_events_per_ray=1, median_depth_retain_last_hit=False)
        self.assertAlmostEqual(float(out["median_depth"][2, 2]), 1.)
        camera = self.renderer.get_camera_names()[0]
        np.testing.assert_array_equal(self.renderer.render_forward(front_depth=True)[camera]["front_depth"], 0.)

    def test_threshold_selects_first_crossing_and_fallback_preserves_it(self):
        # Weights are .4 and .3: .1 selects the front, .5 the back, .9 no hit.
        for batch in (1, 6):
            for retain in (False, True):
                for threshold, expected in ((.1, 1.), (.4, 1.), (.5, 1.2), (.9, 1.2 if retain else 0.)):
                    with self.subTest(batch=batch, retain=retain, threshold=threshold):
                        out = self.render(batch, median_depth_threshold=threshold,
                                          median_depth_retain_last_hit=retain)
                        self.assertAlmostEqual(float(out["median_depth"][2, 2]), expected, places=5)

    def test_transparent_ray_fallback_does_not_change_rgb_or_mean(self):
        for batch in (1, 6):
            with self.subTest(batch=batch):
                strict = self.render(batch, opacity=.1, median_depth_retain_last_hit=False)
                fallback = self.render(batch, opacity=.1)
                self.assertEqual(float(strict["median_depth"][2, 2]), 0.)
                self.assertAlmostEqual(float(fallback["median_depth"][2, 2]), 1.2, places=5)
                self.assertEqual(float(fallback["median_world_position"][2, 2, 3]), 1.)
                for key in ("image", "mean_depth"):
                    np.testing.assert_allclose(fallback[key], strict[key], atol=1e-6)

    def test_zero_opacity_does_not_create_depth(self):
        for batch in (1, 6):
            out = self.render(batch, opacity=0., median_depth_retain_last_hit=True)
            np.testing.assert_array_equal(out["median_depth"], 0.)
            np.testing.assert_array_equal(out["median_world_position"], 0.)

    def test_empty_rays_do_not_create_depth(self):
        for batch in (1, 6):
            self.render(batch, median_depth_retain_last_hit=True)
            for index in range(2):
                self.renderer.set_point_translation(100., 0, index)
            camera = self.renderer.get_camera_names()[0]
            out = self.renderer.render_forward()[camera]
            np.testing.assert_array_equal(out["median_depth"], 0.)
            np.testing.assert_array_equal(out["median_world_position"], 0.)

    def test_existing_traversal_limit_fallback_is_preserved(self):
        for batch in (1, 6):
            out = self.render(batch, opacity=.1, max_splat_events_per_ray=1,
                              median_depth_retain_last_hit=False)
            self.assertAlmostEqual(float(out["median_depth"][2, 2]), 1., places=5)

    def test_ninth_hit_regularizer_gradients_match_finite_differences(self):
        # Hit 9 crosses 50% coverage. It is closer than RayEpsilon to hit 8,
        # so restarting at the end of the core batch would lose it.
        path = self.root / "points.ply"
        header = path.read_text().split("end_header")[0].replace("element vertex 2", "element vertex 9")
        depths = (1., 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 1.8000005)
        path.write_text(header + "end_header\n" + "".join(
            f"0 0 {-z} 1 0 0 0 .1 .1 .5 .5 .5 .08 0 0 0\n" for z in depths))
        options = dict(use_depth_distortion=True, depth_distortion_weight=1.,
                       use_normal_consistency=True, normal_consistency_weight=1.,
                       normal_consistency_mode="pgsr")
        # With a budget of eight, the ninth hit belongs to the lighting
        # slab but must contribute to neither regularizer.
        for batch, limit in ((8, 16), (1, 16), (8, 8)):
            with self.subTest(batch=batch, limit=limit):
                image = self.render(batch, max_splat_events_per_ray=limit, max_local_surfel_hits=20,
                                    point_hit_batch_lookahead=True, local_layer_depth_epsilon=.005,
                                    depth_distort_world_space=True, median_depth_retain_last_hit=False)
                self.assertAlmostEqual(float(image["visible_normal"][2, 2, 3]), 1 - .92**min(limit, 9), places=6)
                r = self.renderer
                r.upload_training_targets({"camera": image["raw"]})
                # Only the central ray hits the discs. Tilting the last disc
                # changes its normal while keeping its depth and coverage fixed.
                r.set_point_rotation_degrees(12., 1, 8)
                r.render_forward_surface_regularizer_loss_and_adjoint(["camera"], options)
                grads = r.render_surface_regularizers_backward_from_current_adjoint(["camera"], True)

                def difference(setter, value, step, key):
                    setter(value + step)
                    plus = r.render_forward_surface_regularizer_loss_and_adjoint(["camera"], options)[key]
                    setter(value - step)
                    minus = r.render_forward_surface_regularizer_loss_and_adjoint(["camera"], options)[key]
                    setter(value)
                    return (plus - minus) / (2 * step)

                opacity = difference(lambda x: r.set_point_opacity(x, 8), .08, .001,
                                     "total_depth_distortion_loss_weighted")
                # The renderer reports derivatives per radian.
                rotation = difference(lambda x: r.set_point_rotation_degrees(np.rad2deg(x), 1, 8),
                                      np.deg2rad(12.), np.deg2rad(.1), "total_normal_loss_weighted")
                if limit >= 9:
                    self.assertGreater(abs(opacity), 1e-3)
                    self.assertGreater(abs(rotation), 1e-3)
                else:
                    np.testing.assert_allclose([opacity, rotation], 0., atol=1e-7)
                np.testing.assert_allclose(
                    [grads["depth_distortion"]["opacity"][8], grads["normal_consistency"]["rotation"][8, 1]],
                    [opacity, rotation], rtol=2e-3, atol=1e-6)

    def write_layers(self, layers, members, opacity, *, light=False, backlight=False):
        # The central ray intersects every disc through its center. Members
        # fit in one slab, with a large gap to the next slab.
        path = self.root / "points.ply"
        header = path.read_text().split("end_header")[0]
        # A lamp behind the camera exercises the same light-bucket replay as
        # GGX training. It has no influence on the center ray's coverage.
        lamp = "0.65 0.35 1.3 0 0 0 0 0 0 1 .9 .8 0 0 0 35\n" if light else ""
        if backlight:
            lamp = f"0 0 {-1 - layers * .2} 1 0 0 0 .1 .1 1 .9 .8 1 0 0 1\n"
        header = header.replace("element vertex 2\n", f"element vertex {layers * members + bool(lamp)}\n")
        path.write_text(header + "end_header\n" + "".join(
            f"0 0 {-1 - layer * .2 - member * .0004} 1 0 0 0 1 1 .5 .5 .5 {opacity} 0 0 0\n"
            for layer in range(layers) for member in range(members)) + lamp)

    def test_raise_layer_limit_without_reloading(self):
        layers = pale.MAX_SPLAT_EVENTS_PER_RAY
        # Cross 65% after the first twelve layers, within the compiled budget.
        opacity = .07 if layers == 16 else .02
        self.write_layers(layers, 1, opacity)
        self.render(8, max_splat_events_per_ray=12)
        before = self.renderer.render_forward(front_depth=True)["camera"]
        self.assertEqual(float(before["front_depth"][2, 2]), 0.)
        self.renderer.set_traversal_sampling_options({"max_splat_events_per_ray": layers})
        after = self.renderer.render_forward(front_depth=True)["camera"]
        front = next(i for i in range(layers) if 1 - (1 - opacity)**(i + 1) >= .35)
        self.assertAlmostEqual(float(after["visible_normal"][2, 2, 3]), 1 - (1 - opacity)**layers, places=5)
        self.assertAlmostEqual(float(after["front_depth"][2, 2]), 1 + .2 * front, places=4)

    def test_large_slabs_cross_batches_and_coverage_replay_windows(self):
        members = pale.MAX_LOCAL_SURFEL_HITS
        count = 4 * members
        self.write_layers(4, members, .01, light=True)
        self.render(8, max_splat_events_per_ray=pale.MAX_SPLAT_EVENTS_PER_RAY, max_local_surfel_hits=8,
                    point_hit_batch_lookahead=True, adjoint_shadow_footprint_samples=0,
                    path_light_samples=1, adjoint_spp=8)
        self.renderer.set_traversal_sampling_options({"max_local_surfel_hits": members})
        raw = self.renderer.render_forward()["camera"]["raw"]
        self.assertAlmostEqual(float(raw[2, 2, 3]), 1 - .99**count, places=5)
        adjoint = np.zeros_like(raw)
        adjoint[2, 2, 3] = 1.
        gradients, _ = self.renderer.render_backward({"camera": adjoint})
        np.testing.assert_allclose(gradients["opacity"][:count], .99**(count - 1), rtol=2e-5)
        np.testing.assert_array_equal(gradients["opacity"][count:], 0.)

    def test_partial_camera_cache_preserves_dense_alpha_and_adjoint(self):
        # A slab of 20 members fits in the active-ray cache. Four such slabs
        # require a traversal restart. Check both pure-cloud gathers, including
        # the fallback when the image fills the initial sparse cache.
        self.write_layers(4, 20, .01, light=True)
        settings = dict(max_splat_events_per_ray=16, max_local_surfel_hits=20,
                        point_hit_batch_lookahead=True, adjoint_shadow_footprint_samples=0,
                        path_light_samples=1, path_samples=8, adjoint_spp=8)
        for batch_size in (1, 8):
            with self.subTest(batch_size=batch_size):
                image = self.render(batch_size, **settings)["raw"].copy()
                self.assertAlmostEqual(float(image[2, 2, 3]), 1 - .99**80, places=5)
                target = image.copy()
                target[2, 2, 3] = 0.
                self.renderer.upload_training_targets({"camera": target})
                options = dict(denoise_forward=False, denoise_adjoint_source=False,
                               alpha_loss_weight=16., alpha_loss_absolute=True)
                gradients, _ = self.renderer.render_rgb_loss_backward(["camera"], options)
                np.testing.assert_allclose(gradients["opacity"][:80], .99**79, rtol=2e-5)
                np.testing.assert_array_equal(gradients["opacity"][80:], 0.)

    def test_batched_cache_overflow_reaches_light_through_transparent_slabs(self):
        # Three 20-member slabs exceed 48 records per ray. Every forward draw
        # must pass through all three, even when the gather ran out of records.
        self.write_layers(3, 20, 0., backlight=True)
        self.check_batched_backlight(.05)

    def test_batched_alpha_cache_requires_proven_end_of_geometry(self):
        self.write_layers(2, 1, .5, light=True)
        self.render(8, point_hit_batch_lookahead=True, path_samples=8, adjoint_spp=8,
                    path_light_samples=1, adjoint_shadow_footprint_samples=0)
        options = dict(denoise_forward=False, denoise_adjoint_source=False,
                       alpha_loss_weight=16., alpha_loss_absolute=True, alpha_loss_opacity_only=True)
        # At a limit of two both slabs fit. Even a fully opaque first hit
        # needs the second slab's transmission for its one-sided derivative.
        # With one permitted slab the ray is incomplete, so alpha loss is masked.
        for front, limit, loss, slopes in ((.5, 2, .75, [.5, .5, 0.]),
                                           (0., 2, .5, [.5, 1., 0.]),
                                           (1., 2, 1., [.5, 0., 0.]),
                                           (1., 1, 0., [0., 0., 0.])):
            with self.subTest(front=front, limit=limit):
                self.renderer.set_point_opacity(front, 0)
                self.renderer.set_traversal_sampling_options({"max_splat_events_per_ray": limit})
                target = self.renderer.render_forward()["camera"]["raw"].copy()
                target[2, 2, 3] = 0.
                self.renderer.upload_training_targets({"camera": target})
                gradients, info = self.renderer.render_rgb_loss_backward(["camera"], options)
                self.assertAlmostEqual(info["alpha_loss_values"]["camera"], loss, places=6)
                np.testing.assert_allclose(gradients["opacity"], slopes, atol=1e-6)

    def test_batched_cache_keeps_light_at_far_edge_of_last_slab(self):
        # In float32, 16 + (.01 + RayEpsilon) rounds to 16 + .01. The ninth
        # disc is part of the eighth (last permitted) slab, even on retrace.
        path = self.root / "points.ply"
        header = path.read_text().split("end_header\n")[0].replace("element vertex 2", "element vertex 9")
        path.write_text(header + "end_header\n" + "".join(
            f"0 0 {-z} 1 0 0 0 .1 .1 .5 .5 .5 0 0 0 0\n" for z in (1, 2, 3, 4, 5, 6, 7, 16))
            + "0 0 -16.01 1 0 0 0 .1 .1 1 .9 .8 1 0 0 1\n")
        self.check_batched_backlight(.01)

    def check_batched_backlight(self, epsilon):
        first = self.render(8, local_layer_depth_epsilon=epsilon,
                            max_local_surfel_hits=20, point_hit_batch_lookahead=True,
                            path_samples=8, adjoint_spp=8, path_light_samples=1,
                            adjoint_shadow_footprint_samples=0,
                            emitter_response_matrix=np.eye(3).tolist())["raw"].copy()
        expected = np.zeros_like(first)
        expected[2, 2, :3] = self.renderer.get_point_parameters()["emission"][-1]
        expected[2, 2, 3] = 1.
        np.testing.assert_allclose(first, expected, rtol=2e-6)
        # Repeat after the arena grows to accommodate every active pixel.
        raw = self.renderer.render_forward()["camera"]["raw"].copy()
        np.testing.assert_array_equal(raw, first)

        # Standalone backward retraces from the camera. The paired loss reuses
        # the forward cache. A red residual of 3*N gives a unit L2 cotangent.
        source = np.zeros_like(raw)
        source[2, 2, 0] = -1.
        independent, _ = self.renderer.render_backward({"camera": source})
        target = raw.copy()
        target[2, 2, 0] += raw[..., :3].size
        self.renderer.upload_training_targets({"camera": target})
        paired, _ = self.renderer.render_rgb_loss_backward(
            ["camera"], dict(denoise_forward=False, denoise_adjoint_source=False, alpha_loss_weight=0.))
        self.assertGreater(np.linalg.norm(independent["opacity"][:-1]), 0.)
        self.assertLess(independent["emission"][-1, 0], 0.)
        for key in ("opacity", "emission"):
            np.testing.assert_allclose(paired[key], independent[key], rtol=2e-5, atol=1e-6, err_msg=key)

    def test_limits_are_checked_in_constructor_and_live_updates(self):
        for key, maximum in (("max_splat_events_per_ray", pale.MAX_SPLAT_EVENTS_PER_RAY),
                             ("max_local_surfel_hits", pale.MAX_LOCAL_SURFEL_HITS)):
            for value in (0, maximum + 1):
                with self.assertRaisesRegex(ValueError, key):
                    self.render(8, **{key: value})
        self.render(8)
        with self.assertRaisesRegex(ValueError, "max_local_surfel_hits"):
            self.renderer.set_traversal_sampling_options({"max_splat_events_per_ray": 1,
                                                         "max_local_surfel_hits": pale.MAX_LOCAL_SURFEL_HITS + 1})
        # Invalid updates cannot partially change the layer limit.
        self.assertAlmostEqual(float(self.renderer.render_forward()["camera"]["median_depth"][2, 2]), 1.2, places=5)

    def test_threshold_must_be_inside_unit_interval(self):
        for threshold in (0., 1., -.1, 1.1, float("nan"), float("inf")):
            with self.subTest(threshold=threshold):
                with self.assertRaisesRegex(ValueError, "median_depth_threshold"):
                    self.render(1, median_depth_threshold=threshold)


if __name__ == "__main__":
    unittest.main()

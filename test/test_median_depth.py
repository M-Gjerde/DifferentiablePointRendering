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

    def write_layers(self, layers, members, opacity, *, light=False):
        # The central ray intersects every disc through its center. Members
        # fit in one slab, with a large gap to the next slab.
        path = self.root / "points.ply"
        header = path.read_text().split("end_header")[0]
        # A lamp behind the camera exercises the same light-bucket replay as
        # GGX training. It has no influence on the center ray's coverage.
        lamp = "0.65 0.35 1.3 0 0 0 0 0 0 1 .9 .8 0 0 0 35\n" if light else ""
        header = header.replace("element vertex 2\n", f"element vertex {layers * members + int(light)}\n")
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
        # require a traversal restart. Batch size one enables the primary cache
        # in a pure cloud, including the fallback when the image fills its pool.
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

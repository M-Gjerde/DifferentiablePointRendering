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

    def test_threshold_must_be_inside_unit_interval(self):
        for threshold in (0., 1., -.1, 1.1, float("nan"), float("inf")):
            with self.subTest(threshold=threshold):
                with self.assertRaisesRegex(ValueError, "median_depth_threshold"):
                    self.render(1, median_depth_threshold=threshold)


if __name__ == "__main__":
    unittest.main()

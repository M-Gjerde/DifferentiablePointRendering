"""Integration checks against a rebuilt pale module supplied through PYTHONPATH.

Run from the repository root:
    PYTHONPATH=/path/to/build python -m unittest discover -s test -p 'test_absolute_depth_distortion.py' -v
"""

import os
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pale


class AbsoluteDepthDistortionTest(unittest.TestCase):
    def setUp(self):
        self.original_directory = Path.cwd()
        self.temporary_directory = tempfile.TemporaryDirectory(prefix="pale-depth-test-")
        self.root = Path(self.temporary_directory.name)
        self.renderer = None
        self.scene = self.root / "scene.xml"
        self.scene.write_text('''<scene version="3.0.0">
  <sensor type="perspective" id="camera">
    <string name="camera_model" value="pinhole_intrinsics"/>
    <float name="near_clip" value="0.01"/>
    <float name="far_clip" value="100"/>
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

    def tearDown(self):
        self.renderer = None
        os.chdir(self.original_directory)
        self.temporary_directory.cleanup()

    def make_renderer(self, batch_size=6, **overrides):
        self.renderer = None
        points = self.root / "points.ply"
        properties = (
            "x y z rot_w rot_x rot_y rot_z su sv albedo_r albedo_g "
            "albedo_b opacity beta shape power"
        ).split()
        points.write_text(
            "ply\nformat ascii 1.0\nelement vertex 2\n"
            + "".join(f"property float {name}\n" for name in properties)
            + "end_header\n"
            + "0 0 -1.0 1 0 0 0 1 1 0.5 0.5 0.5 0.4 0 0 0\n"
            + "0 0 -1.2 1 0 0 0 1 1 0.5 0.5 0.5 0.5 0 0 0\n"
        )
        settings = {
            "logging": 5, "path_samples": 1, "path_bounces": 1, "adjoint_spp": 1,
            "depth_distort_weight": 1.0, "depth_distort_world_space": True,
            "point_hit_batch_size": batch_size,
            "local_layer_depth_epsilon": 0.05, "max_splat_events_per_ray": 8,
            "max_local_surfel_hits": 8,
        }
        settings.update(overrides)
        self.renderer = pale.Renderer(str(self.root), str(self.scene), str(points), settings)
        self.camera = self.renderer.get_camera_names()[0]
        return self.renderer

    def loss(self):
        output = self.renderer.render_forward()
        return float(np.asarray(output[self.camera]["depth_distortion"])[2, 2])

    def gradient(self):
        self.loss()
        source = np.zeros((4, 4), dtype=np.float32)
        source[2, 2] = 1.0
        return self.renderer.render_surface_regularizers_backward(
            [self.camera], {self.camera: source}, {}, {}, {}
        )["depth_distortion"]

    def finite_difference(self, setter, value, epsilon=1e-3):
        setter(value + epsilon)
        plus = self.loss()
        setter(value - epsilon)
        minus = self.loss()
        setter(value)
        return (plus - minus) / (2 * epsilon)

    def test_world_space_gap_scaling_and_camera_distance(self):
        for batch_size in (1, 6):
            with self.subTest(batch_size=batch_size):
                renderer = self.make_renderer(batch_size)
                # Central ray: alpha=(0.4,0.5), weights=(0.4,0.3), gap=0.2.
                self.assertAlmostEqual(self.loss(), 0.024, delta=2e-6)
                renderer.set_point_translation(-1.4, 2, 1)
                self.assertAlmostEqual(self.loss(), 0.048, delta=2e-6)
                renderer.set_point_translation(-3.0, 2, 0)
                renderer.set_point_translation(-3.4, 2, 1)
                self.assertAlmostEqual(self.loss(), 0.048, delta=2e-6)

    def test_pgsr_plane_blend_keeps_extraction_depths(self):
        def render(mode):
            renderer = self.make_renderer(normal_consistency_mode=mode, normal_consistency_weight=1.)
            renderer.set_point_rotation_degrees(25., 1, 1)
            return renderer.render_forward(front_depth=True)[self.camera]

        old = render("pgsr")
        plane = render("pgsr_plane")
        self.assertNotIn("plane_depth", old)
        for field in ("front_depth", "median_depth", "mean_depth", "depth_distortion", "visible_normal"):
            np.testing.assert_array_equal(plane[field], old[field])
        # Both centers lie on the central ray. Only the second plane tilts.
        c = math.cos(math.radians(25))
        expected = (.4 + .3 * c * 1.2) / (.4 + .3 * c)
        self.assertAlmostEqual(plane["plane_depth"][2, 2], expected, delta=2e-6)
        self.assertGreater(abs(plane["mean_depth"][2, 2] - expected), .001)

    def test_pgsr_plane_normal_backward(self):
        renderer = self.make_renderer(normal_consistency_mode="pgsr_plane", normal_consistency_weight=1.)
        renderer.set_point_translation(.14, 0, 0)
        renderer.set_point_translation(-.11, 1, 1)
        renderer.set_point_rotation_degrees(14., 1, 1)
        seed = np.zeros((4, 4, 3), dtype=np.float32)
        seed[2, 2] = [.8, .7, -.5]

        def objective():
            normal = renderer.render_forward()[self.camera]["normal_from_depth"]
            return float(np.sum(normal[..., :3].astype(float) * seed))

        objective()
        grad = renderer.render_surface_regularizers_backward(
            [self.camera], {}, {self.camera: np.zeros_like(seed)}, {self.camera: seed}, {}
        )["normal_consistency"]
        for field, setter, values in (
                ("position", renderer.set_point_translation, ((.14, 0., -1.), (0., -.11, -1.2))),
                ("scale", renderer.set_point_scale, ((1., 1.), (1., 1.))),
                ("rotation", lambda x, axis, index: renderer.set_point_rotation_degrees(
                    math.degrees(x), axis, index), ((0., 0., 0.), (None, math.radians(14), None)))):
            for index, initial in enumerate(values):
                for axis, value in enumerate(initial):
                    if value is None:
                        continue
                    with self.subTest(field=field, axis=axis, index=index):
                        eps = .002
                        setter(value + eps, axis, index)
                        plus = objective()
                        setter(value - eps, axis, index)
                        minus = objective()
                        setter(value, axis, index)
                        self.assertAlmostEqual(grad[field][index, axis], (plus - minus) / (2 * eps),
                                               delta=3.e-4)

    def test_pgsr_plane_loss_matches_host_with_image_edges(self):
        from training_helpers import compute_normal_consistency_loss_and_adjoints

        renderer = self.make_renderer(normal_consistency_mode="pgsr_plane", normal_consistency_weight=.25)
        renderer.set_point_rotation_degrees(12., 1, 1)
        image = renderer.render_forward()[self.camera]
        options = dict(use_normal_consistency=True, normal_consistency_weight=.25)
        target = np.zeros((4, 4, 3), dtype=np.float32)
        for contrast in (0., 12.):
            target[2, 3] = contrast
            target[1, 0] = .25 * contrast
            renderer.upload_training_targets({self.camera: target})
            loss, vis, dep = compute_normal_consistency_loss_and_adjoints(
                image["visible_normal"], image["normal_from_depth"], .25, image["world_to_camera_rotation"],
                normal_consistency_mode="pgsr_plane", target_rgb=target)
            native = renderer.render_forward_surface_regularizer_loss_and_adjoint([self.camera], options)
            self.assertAlmostEqual(native["total_normal_loss_weighted"], loss, delta=1.e-6)
            if contrast:
                np.testing.assert_array_equal(vis[2, 2], 0.)
            fused = renderer.render_surface_regularizers_backward_from_current_adjoint(
                [self.camera], True)["normal_consistency"]
            explicit = renderer.render_surface_regularizers_backward(
                [self.camera], {}, {self.camera: vis}, {self.camera: dep}, {})["normal_consistency"]
            for field in ("position", "rotation", "scale", "opacity"):
                np.testing.assert_allclose(fused[field], explicit[field], rtol=2.e-5, atol=1.e-6)

    def test_position_derivatives_and_coincident_depth_subgradient(self):
        for batch_size in (1, 6):
            with self.subTest(batch_size=batch_size):
                renderer = self.make_renderer(batch_size)
                analytic = np.asarray(self.gradient()["position"]).copy()
                for index, value, expected in ((0, -1.0, 0.12), (1, -1.2, -0.12)):
                    numerical = self.finite_difference(
                        lambda z: renderer.set_point_translation(z, 2, index), value)
                    self.assertAlmostEqual(float(analytic[index, 2]), expected, delta=2e-5)
                    self.assertAlmostEqual(float(analytic[index, 2]), numerical, delta=2e-5)
                renderer.set_point_translation(-1.0, 2, 1)
                self.assertAlmostEqual(self.loss(), 0.0, delta=1e-7)
                np.testing.assert_allclose(self.gradient()["position"], 0.0, atol=1e-7)

    def test_active_weight_derivative_through_footprint_scale(self):
        # An off-center footprint makes this sensitive to d loss / d weight,
        # independently of the intentionally suppressed opacity/beta outputs.
        renderer = self.make_renderer()
        renderer.set_point_translation(0.2, 0, 0)
        analytic = float(np.asarray(self.gradient()["scale"])[0, 0])
        numerical = self.finite_difference(lambda s: renderer.set_point_scale(s, 0, 0), 1.0)
        self.assertGreater(abs(numerical), 1e-4)
        self.assertAlmostEqual(analytic, numerical, delta=2e-5)

    def test_ndc_loss_and_gradient(self):
        renderer = self.make_renderer(depth_distort_world_space=False)
        gap = (1000. * .2 / (1000. - .2)) * (1. - 1. / 1.2)
        self.assertAlmostEqual(self.loss(), .4 * .3 * gap**2, delta=2e-8)
        analytic = float(np.asarray(self.gradient()["position"])[1, 2])
        numerical = self.finite_difference(lambda z: renderer.set_point_translation(z, 2, 1), -1.2)
        self.assertAlmostEqual(analytic, numerical, delta=2e-5)

    @staticmethod
    def gaussian_penalty(gap, half_strength=.1):
        root = math.sqrt(math.log(2))
        return half_strength*math.sqrt(math.pi)/(2*root)*math.erf(root*gap/half_strength)

    @staticmethod
    def gaussian_slope(gap, half_strength=.1):
        return 2**(-(gap/half_strength)**2)

    def test_metric_gaussian_camera_distance_and_focal_invariance(self):
        for batch_size in (1, 6):
            with self.subTest(batch_size=batch_size):
                renderer = self.make_renderer(batch_size, depth_distort_gaussian=True)
                renderer.set_point_translation(-1.1, 2, 1)
                expected_loss = .12*self.gaussian_penalty(.1)
                self.assertAlmostEqual(self.loss(), expected_loss, delta=2e-6)
                np.testing.assert_allclose(
                    np.asarray(self.gradient()["position"])[:, 2], [.06, -.06], atol=2e-5)
                # Both planes can now be finite-differenced: there is no
                # detached, geometry-dependent reference depth in the formula.
                for index, value in ((0, -1.), (1, -1.1)):
                    numerical = self.finite_difference(
                        lambda z: renderer.set_point_translation(z, 2, index), value, epsilon=2e-4)
                    self.assertAlmostEqual(numerical, .06 if index==0 else -.06, delta=3e-5)
                renderer.set_point_translation(-5., 2, 0)
                renderer.set_point_translation(-5.1, 2, 1)
                self.assertAlmostEqual(self.loss(), expected_loss, delta=2e-6)
                np.testing.assert_allclose(
                    np.asarray(self.gradient()["position"])[:, 2], [.06, -.06], atol=2e-5)
        # Focal changes can alter visibility in general; this central ray has
        # identical hits and weights, isolating explicit focal dependence.
        self.scene.write_text(self.scene.read_text()
            .replace('name="fx" value="4"', 'name="fx" value="8"')
            .replace('name="fy" value="4"', 'name="fy" value="8"'))
        renderer = self.make_renderer(depth_distort_gaussian=True)
        renderer.set_point_translation(-1.1, 2, 1)
        self.assertAlmostEqual(self.loss(), expected_loss, delta=3e-6)
        np.testing.assert_allclose(np.asarray(self.gradient()["position"])[:, 2], [.06, -.06], atol=3e-5)

    def test_metric_gaussian_loss_half_strength_and_gradients(self):
        for batch_size in (1, 6):
            with self.subTest(batch_size=batch_size):
                renderer = self.make_renderer(batch_size, depth_distort_gaussian=True)
                for gap in (.001, .01, .05, .1, .2, .3, .4):
                    renderer.set_point_translation(-(1.2-gap), 2, 0)
                    self.assertAlmostEqual(self.loss(), .12*self.gaussian_penalty(gap), delta=2e-6)
                    analytic = np.asarray(self.gradient()["position"])
                    expected = .12*self.gaussian_slope(gap)
                    np.testing.assert_allclose(analytic[:, 2], [expected, -expected], atol=2e-5)
                    numerical = self.finite_difference(
                        lambda z: renderer.set_point_translation(z, 2, 0), -(1.2-gap), epsilon=2e-4)
                    self.assertAlmostEqual(float(analytic[0, 2]), numerical, delta=3e-5)
                renderer.set_point_translation(-1.2, 2, 0)
                self.assertAlmostEqual(self.loss(), 0., delta=1e-7)
                np.testing.assert_allclose(self.gradient()["position"], 0., atol=1e-7)

    def test_metric_gaussian_does_not_require_a_surface_depth_reference(self):
        renderer = self.make_renderer(depth_distort_gaussian=True, median_depth_retain_last_hit=False)
        renderer.set_point_opacity(.1, 0)
        renderer.set_point_opacity(.1, 1)
        self.assertAlmostEqual(self.loss(), .1*.09*self.gaussian_penalty(.2), delta=1e-7)
        expected = .1*.09*self.gaussian_slope(.2)
        np.testing.assert_allclose(
            np.asarray(self.gradient()["position"])[:, 2], [expected, -expected], atol=1e-7)
        # No usable median or mean diagnostic, but the geometric pair still exists.
        for index in (0, 1):
            renderer.set_point_opacity(5e-8, index)
        output = renderer.render_forward()[self.camera]
        self.assertEqual(float(np.asarray(output["median_depth"])[2, 2]), 0.)
        self.assertEqual(float(np.asarray(output["mean_depth"])[2, 2]), 0.)
        self.assertGreater(float(np.asarray(output["depth_distortion"])[2, 2]), 0.)
        for index in (0, 1):
            renderer.set_point_opacity(0., index)
        self.assertEqual(self.loss(), 0.)
        np.testing.assert_allclose(self.gradient()["position"], 0., atol=1e-7)

    def test_metric_gaussian_detaches_weights_and_overrides_ndc(self):
        renderer = self.make_renderer(depth_distort_gaussian=True, depth_distort_world_space=False)
        self.assertAlmostEqual(self.loss(), .12*self.gaussian_penalty(.2), delta=2e-6)
        renderer.set_point_translation(.2, 0, 0)
        gradient = self.gradient()
        numerical = self.finite_difference(lambda s: renderer.set_point_scale(s, 0, 0), 1.)
        self.assertGreater(abs(numerical), 1e-4)
        for key in ("scale", "opacity", "beta"):
            np.testing.assert_allclose(gradient[key], 0., atol=1e-7)
        self.assertTrue(np.isfinite(np.asarray(gradient["position"])).all())

    def test_metric_gaussian_range_is_fixed_in_scene_units(self):
        renderer = self.make_renderer(depth_distort_gaussian=True)
        # A 20-metre gap must saturate even at a large camera distance.
        for index, depth in enumerate((100., 120.)):
            renderer.set_point_translation(-depth, 2, index)
            renderer.set_point_scale(100., 0, index)
            renderer.set_point_scale(100., 1, index)
        saturated = .12*.1*math.sqrt(math.pi)/(2*math.sqrt(math.log(2)))
        self.assertAlmostEqual(self.loss(), saturated, delta=2e-6)
        np.testing.assert_allclose(self.gradient()["position"], 0., atol=1e-7)
        # Expose an explicit, physical range control rather than a hidden scale.
        renderer = self.make_renderer(depth_distort_gaussian=True, depth_distort_half_strength_m=.2)
        self.assertAlmostEqual(self.loss(), .12*self.gaussian_penalty(.2, .2), delta=2e-6)
        np.testing.assert_allclose(np.asarray(self.gradient()["position"])[:, 2], [.06, -.06], atol=2e-5)

    def test_metric_gaussian_rejects_invalid_or_obsolete_parameters(self):
        for value in (-1., 0., float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.make_renderer(depth_distort_gaussian=True, depth_distort_half_strength_m=value)
        with self.assertRaisesRegex(ValueError, "metric Gaussian"):
            self.make_renderer(depth_distort_pixel_footprint=True, depth_distort_half_strength_pixels=30.)

    def slab_output(self):
        output = self.renderer.render_forward()[self.camera]
        return (
            float(np.asarray(output["intra_slab_depth"])[2, 2]),
            int(np.asarray(output["intra_slab_depth_active_slab_count"])[2, 2]),
        )

    def test_overlap_distance_is_symmetric_and_independent_of_rendering_slabs(self):
        for normal_distance in (True, False):
            with self.subTest(normal_distance=normal_distance):
                renderer = self.make_renderer(
                    surface_overlap_normal_distance=normal_distance,
                    surface_overlap_depth_tolerance=0.05,
                    local_layer_depth_epsilon=0.001)
                renderer.set_point_translation(-1.08, 2, 1)
                for index in (0, 1):
                    renderer.set_point_rotation_degrees(60.0, 1, index)
                # Normal gap = .04, ray gap = .08. Both front and rear anchors
                # count the other plane only in normal-distance overlap mode.
                scores = renderer.get_surface_overlap_stats([self.camera])
                np.testing.assert_allclose(scores["center_members"], 2 if normal_distance else 1)
                self.assertEqual(self.slab_output()[1], 0)

    def test_overlap_distance_rejects_invalid_tolerances(self):
        for tolerance in (0.0, -1.0, 1e-6, float("nan"), float("inf")):
            with self.subTest(tolerance=tolerance):
                with self.assertRaisesRegex(ValueError, "surface_overlap_depth_tolerance"):
                    self.make_renderer(surface_overlap_depth_tolerance=tolerance)

    def slab_gradient(self):
        self.renderer.render_forward()
        source = np.zeros((4, 4), dtype=np.float32)
        source[2, 2] = 1.0
        return self.renderer.render_surface_regularizers_backward(
            [self.camera], {}, {}, {}, {self.camera: source}, {}
        )["intra_slab_depth"]

    def test_slab_distance_modes_at_grazing_angle_and_backward_membership(self):
        # Gap along the ray is 0.08, but along the common normal it is 0.04.
        # With tolerance 0.05, normal mode groups these planes; ray mode does not.
        for batch_size in (1, 6):
            for mode in (None, "normal_distance", "symmetric_ray_depth"):
                with self.subTest(batch_size=batch_size, mode=mode):
                    mode_settings = {} if mode is None else {"local_layer_depth_mode": mode}
                    renderer = self.make_renderer(
                        batch_size, intra_slab_depth_weight=1.0, **mode_settings)
                    renderer.set_point_translation(-1.08, 2, 1)
                    for index in (0, 1):
                        renderer.set_point_rotation_degrees(60.0, 1, index)
                    loss, count = self.slab_output()
                    gradient = np.asarray(self.slab_gradient()["position"])
                    if mode == "normal_distance":
                        self.assertEqual(count, 1)
                        self.assertAlmostEqual(loss, 0.16, delta=2e-5)
                        np.testing.assert_allclose(gradient[:, 2], [4.0, -4.0], atol=2e-4)
                    else:
                        self.assertEqual(count, 0)
                        self.assertAlmostEqual(loss, 0.0, delta=1e-7)
                        np.testing.assert_allclose(gradient, 0.0, atol=1e-7)

    def test_slab_modes_keep_normal_filter_and_ordered_depth_loss(self):
        for batch_size in (1, 6):
            for mode in ("normal_distance", "symmetric_ray_depth"):
                with self.subTest(batch_size=batch_size, mode=mode):
                    renderer = self.make_renderer(
                        batch_size, local_layer_depth_mode=mode,
                        local_layer_normal_cosine_threshold=0.9)
                    renderer.set_point_translation(-1.03, 2, 1)
                    # Both distances pass, but the normals differ by 60 degrees.
                    renderer.set_point_rotation_degrees(60.0, 1, 1)
                    self.assertEqual(self.slab_output()[1], 0)
                    # Matching normals allow grouping in either mode.
                    renderer.set_point_rotation_degrees(60.0, 1, 0)
                    loss, count = self.slab_output()
                    self.assertEqual(count, 1)
                    self.assertAlmostEqual(loss, 0.0225, delta=2e-5)
                    # Independent ordered-hit distortion retains the same weights.
                    self.assertAlmostEqual(self.loss(), 0.0036, delta=2e-6)

    def test_slab_distance_mode_validation(self):
        with self.assertRaisesRegex(ValueError, "local_layer_depth_mode"):
            self.make_renderer(local_layer_depth_mode="unknown")

    def slab_loss_comparison(self):
        output = self.renderer.render_forward()[self.camera]
        return tuple(float(np.asarray(output[name])[2, 2]) for name in (
            "intra_slab_depth", "intra_slab_ray_depth_preview"))

    def test_ray_depth_preview_mean_and_angle_weighting(self):
        for batch_size in (1, 6):
            for mode in ("normal_distance", "symmetric_ray_depth"):
                with self.subTest(batch_size=batch_size, mode=mode):
                    renderer = self.make_renderer(
                        batch_size, local_layer_depth_mode=mode,
                        local_layer_normal_cosine_threshold=0.1,
                        preview_intra_slab_ray_depth=True)
                    renderer.set_point_translation(-1.03, 2, 1)
                    # At normal incidence the two formulas agree: (gap / 2h)^2.
                    np.testing.assert_allclose(self.slab_loss_comparison(), [.09, .09], atol=2e-6)
                    # Unequal normals change the old weighted target, but not the new mean.
                    renderer.set_point_rotation_degrees(60.0, 1, 1)
                    np.testing.assert_allclose(self.slab_loss_comparison(), [.036, .09], atol=2e-6)
                    # Parallel normals: old loss = cos(angle)^2 * new loss.
                    renderer.set_point_rotation_degrees(60.0, 1, 0)
                    np.testing.assert_allclose(self.slab_loss_comparison(), [.0225, .09], atol=2e-6)
                    renderer.set_point_opacity(.2, 0)
                    renderer.set_point_opacity(.8, 1)
                    np.testing.assert_allclose(self.slab_loss_comparison(), [.0225, .09], atol=2e-6)

    def test_ray_depth_preview_membership_and_zero_cases(self):
        for batch_size in (1, 6):
            for mode in ("normal_distance", "symmetric_ray_depth"):
                with self.subTest(batch_size=batch_size, mode=mode):
                    renderer = self.make_renderer(
                        batch_size, local_layer_depth_mode=mode,
                        local_layer_normal_cosine_threshold=.9,
                        preview_intra_slab_ray_depth=True)
                    renderer.set_point_translation(-1.08, 2, 1)
                    for index in (0, 1):
                        renderer.set_point_rotation_degrees(60.0, 1, index)
                    expected = [.16, .64] if mode == "normal_distance" else [0, 0]
                    np.testing.assert_allclose(self.slab_loss_comparison(), expected, atol=2e-5)
                    # Coincident intersections and then a rejected normal both produce zero.
                    renderer.set_point_translation(-1.0, 2, 1)
                    np.testing.assert_allclose(self.slab_loss_comparison(), [0, 0], atol=1e-7)
                    renderer.set_point_translation(-1.03, 2, 1)
                    renderer.set_point_rotation_degrees(0.0, 1, 1)
                    np.testing.assert_allclose(self.slab_loss_comparison(), [0, 0], atol=1e-7)
                    # A miss must clear the previous preview.
                    for index in (0, 1):
                        renderer.set_point_translation(10.0, 0, index)
                    np.testing.assert_allclose(self.slab_loss_comparison(), [0, 0], atol=1e-7)

    def test_ray_depth_preview_is_opt_in_and_preserves_existing_gradient(self):
        self.make_renderer(intra_slab_depth_weight=1.0)
        self.assertNotIn("intra_slab_ray_depth_preview", self.renderer.render_forward()[self.camera])
        self.renderer.set_point_translation(-1.03, 2, 1)
        before = np.asarray(self.slab_gradient()["position"]).copy()
        self.make_renderer(intra_slab_depth_weight=1.0, preview_intra_slab_ray_depth=True)
        self.renderer.set_point_translation(-1.03, 2, 1)
        np.testing.assert_allclose(self.slab_gradient()["position"], before, atol=1e-7)

    def test_surface_curvature_reports_inverse_radius_without_footprint_penalty(self):
        for batch_size in (1, 6):
            with self.subTest(batch_size=batch_size):
                renderer = self.make_renderer(
                    batch_size, preview_surface_curvature=True, local_layer_depth_epsilon=.1)
                angle = .02
                for index in (0, 1):
                    renderer.set_point_opacity(.9, index)
                    renderer.set_point_scale(.1, 0, index)
                    renderer.set_point_scale(.1, 1, index)
                renderer.set_point_rotation_degrees(float(np.degrees(angle)), 1, 1)
                for radius in (1., 2.):
                    renderer.set_point_translation(-radius, 2, 0)
                    renderer.set_point_translation(radius * np.sin(angle), 0, 1)
                    renderer.set_point_translation(-2 * radius + radius * np.cos(angle), 2, 1)
                    output = renderer.render_forward()[self.camera]
                    curvature = float(np.asarray(output["surface_curvature"])[2, 2])
                    self.assertAlmostEqual(curvature, 1. / radius, delta=2e-4)
                    # Small footprints fit the curved surface without violating the scale loss.
                    self.assertAlmostEqual(float(np.asarray(output["curvature_scale"])[2, 2]), 0., delta=1e-7)

    def test_surface_curvature_distinguishes_flat_missing_and_miss(self):
        self.make_renderer()
        self.assertNotIn("surface_curvature", self.renderer.render_forward()[self.camera])
        renderer = self.make_renderer(preview_surface_curvature=True)
        renderer.set_point_translation(-1., 2, 1)
        renderer.set_point_translation(-.1, 0, 0)
        renderer.set_point_translation(.1, 0, 1)
        for index in (0, 1):
            renderer.set_point_opacity(.9, index)
        def central_curvature():
            return float(np.asarray(renderer.render_forward()[self.camera]["surface_curvature"])[2, 2])
        self.assertAlmostEqual(central_curvature(), 0., delta=1e-7)
        # One visible surfel has no neighbor from which to estimate bending.
        renderer.set_point_translation(10., 0, 1)
        self.assertTrue(np.isnan(central_curvature()))
        renderer.set_point_translation(10., 0, 0)
        self.assertTrue(np.isnan(central_curvature()))


if __name__ == "__main__":
    unittest.main()

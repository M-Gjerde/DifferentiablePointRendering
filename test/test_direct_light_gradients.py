"""Direct-light regressions; run with the rebuilt pale module on PYTHONPATH.

PYTHONPATH=/path/to/build:python python -m unittest discover -s test \
    -p 'test_direct_light_gradients.py' -v
"""

from copy import deepcopy
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pale

from finite_difference import fd_common


class DirectLightGradientsTest(unittest.TestCase):
    def setUp(self):
        self.original_directory = Path.cwd()
        self.temporary_directory = tempfile.TemporaryDirectory(prefix="pale-direct-light-")
        self.root = Path(self.temporary_directory.name)
        self.fixtures = self.root / "GradientTests" / "fd_direct"
        shutil.copytree(fd_common.ASSETS_ROOT / "GradientTests" / "fd_direct", self.fixtures)
        self.suite, self.cases = fd_common.load_suite(
            fd_common.REPO_ROOT / "python/finite_difference/tests_direct.json"
        )
        self.renderer = None

    def tearDown(self):
        self.renderer = None
        os.chdir(self.original_directory)
        self.temporary_directory.cleanup()

    def make_renderer(self, *, lights=1, members=2, **overrides):
        self.renderer = None
        # Duplicate the same emitter, dividing its power so the illumination
        # and its derivatives remain unchanged while event count increases.
        header, body = (self.fixtures / "slab_occlusion.ply").read_text().split("end_header\n")
        rows = [row for row in body.splitlines() if row.strip()]
        if members != 2:
            first, last = (np.array(row.split(), dtype=float) for row in rows[1:3])
            surfaces = []
            for index in range(members):
                surface = first + (last - first) * index / (members - 1)
                surface[12] = 0.2  # Keep deeper members' derivatives measurable.
                if index % 2 == 0:
                    surface[9:12] = 0  # A skipped member must not skip its neighbours.
                surfaces.append(" ".join(map(str, surface)))
            rows = [rows[0], *surfaces, rows[-1]]
        light = rows[0].split()
        light[-1] = str(float(light[-1]) / lights)
        points = self.root / "points.ply"
        points.write_text(
            header.replace("element vertex 4", f"element vertex {members + 1 + lights}")
            + "end_header\n"
            + "\n".join([" ".join(light)] * lights + rows[1:]) + "\n"
        )
        settings = deepcopy(self.cases[0]["settings"])
        settings.update(logging=5, adjoint_passes=1)
        settings.update(overrides)
        if settings.get("share_local_layer_direct_lighting") is None:
            del settings["share_local_layer_direct_lighting"]
        self.renderer = pale.Renderer(
            str(self.root), str(self.fixtures / "fd_direct.xml"), str(points), settings
        )
        return self.renderer

    def test_non_shared_lighting_is_the_default(self):
        from config import OptimizationConfig
        from config_presets.object_level_reconstruction import OptimizationConfig as ObjectConfig
        from config_presets.scene_level_reconstruction import OptimizationConfig as SceneConfig

        for config in (OptimizationConfig(), ObjectConfig(), SceneConfig()):
            self.assertFalse(config.share_local_layer_direct_lighting)
        images = {}
        gradients = {}
        for shared in (None, False, True):
            renderer = self.make_renderer(share_local_layer_direct_lighting=shared)
            rgb = fd_common._render_rgb(renderer, "camera")
            images[shared] = rgb.copy()
            source = np.full_like(rgb, 1.0 / rgb.size)
            gradients[shared], _ = renderer.render_backward({"camera": source})
        np.testing.assert_array_equal(images[None], images[False])
        self.assertGreater(np.max(np.abs(images[True] - images[False])), 1e-6)
        for key in gradients[False]:
            np.testing.assert_allclose(
                gradients[None][key], gradients[False][key], rtol=3e-4, atol=2e-7,
                err_msg=key,
            )

    def test_direct_light_finite_differences(self):
        # Reuse the existing numerical oracle: multiple epsilon levels,
        # per-member/shared lighting, scalar/batched shadow traversal,
        # overlapping slabs, occluders, and every parameter family.
        with patch.object(fd_common, "ASSETS_ROOT", self.root):
            for case in self.cases:
                with self.subTest(case=case["name"]):
                    case = deepcopy(case)
                    if case["stage"] == "shadow_occlusion":
                        # The occluder is also camera-visible: allow transmission
                        # to the receiver instead of always selecting the front
                        # slab. The original single-slab proposal is biased here.
                        case["settings"].update(
                            adjoint_q_null=0.5, adjoint_q_reflect=0.5, adjoint_passes=128
                        )
                    result = fd_common.run_case(case, self.root / "results" / case["name"])
                    self.assertTrue(result["pass"], fd_common.format_result(result))

    def test_many_light_and_spp_invariance(self):
        for shared in (False, True):
            baseline_rgb = None
            baseline_gradients = None
            for lights, spp in ((1, 1), (12, 1), (12, 4)):
                with self.subTest(shared=shared, lights=lights, spp=spp):
                    renderer = self.make_renderer(
                        lights=lights, adjoint_passes=spp,
                        share_local_layer_direct_lighting=shared,
                    )
                    rgb = fd_common._render_rgb(renderer, "camera")
                    objective = fd_common.make_objective(rgb.shape, self.cases[0]["objective"])
                    _, source = objective.evaluate(rgb, gradient=True)
                    gradients, _ = renderer.render_backward({"camera": source})
                    # Emitter rows move the surfel indices but have no trainable
                    # surface gradients. Compare all three actual surfaces.
                    gradients = {key: np.asarray(value)[lights:].copy()
                                 for key, value in gradients.items()}
                    if baseline_rgb is None:
                        baseline_rgb = rgb.copy()
                        baseline_gradients = gradients
                        self.assertGreater(np.linalg.norm(gradients["position"]), 1e-6)
                    else:
                        np.testing.assert_allclose(rgb, baseline_rgb, rtol=2e-5, atol=2e-7)
                        for key, value in gradients.items():
                            np.testing.assert_allclose(
                                value, baseline_gradients[key], rtol=3e-4, atol=2e-7,
                                err_msg=key,
                            )
                    # A new backward pass must clear the directly accumulated
                    # gradients from both camera and light events.
                    zero, _ = renderer.render_backward({"camera": np.zeros_like(source)})
                    for key, value in zero.items():
                        np.testing.assert_array_equal(value, 0, err_msg=key)

    def test_opacity_sampling_uniform_limit_and_disable_restore_fixed(self):
        renderer = self.make_renderer(
            adjoint_passes=32, adjoint_q_null=0.5, adjoint_q_reflect=0.5,
        )
        baseline = None
        for enabled in (False, True, False):
            renderer.set_traversal_sampling_options({
                "adjoint_opacity_sampling": enabled, "adjoint_opacity_uniform_mix": 1.0,
            })
            rgb = fd_common._render_rgb(renderer, "camera")
            gradients, outputs = renderer.render_backward({"camera": np.full_like(rgb, 1.0 / rgb.size)})
            result = {key: np.asarray(value).copy() for key, value in gradients.items()}
            result["rgb"] = rgb.copy()
            result.update({f"stats/{key}": np.asarray(value).copy()
                           for key, value in outputs["gradient_stats"].items()})
            if baseline is None:
                baseline = result
            else:
                for key, value in result.items():
                    np.testing.assert_allclose(value, baseline[key], rtol=3e-4, atol=2e-7, err_msg=key)

    def test_opacity_sampling_cache_and_coalescing_preserve_samples(self):
        for mix in (0.0, 0.2):
            baseline = None
            for cache, coalescing in ((False, False), (True, False), (True, True)):
                with self.subTest(mix=mix, cache=cache, coalescing=coalescing):
                    renderer = self.make_renderer(
                        members=8, adjoint_passes=64, adjoint_opacity_sampling=True,
                        adjoint_opacity_uniform_mix=mix,
                        adjoint_primary_slab_cache=cache,
                        adjoint_primary_sample_coalescing=coalescing,
                    )
                    rgb = fd_common._render_rgb(renderer, "camera")
                    gradients, outputs = renderer.render_backward({"camera": np.full_like(rgb, 1.0 / rgb.size)})
                    result = {key: np.asarray(value).copy() for key, value in gradients.items()}
                    result.update({f"stats/{key}": np.asarray(value).copy()
                                   for key, value in outputs["gradient_stats"].items()})
                    if baseline is None:
                        baseline = result
                    else:
                        for key, value in result.items():
                            if value.dtype.kind in "iu":
                                np.testing.assert_array_equal(value, baseline[key], err_msg=key)
                            else:
                                np.testing.assert_allclose(value, baseline[key], rtol=5e-4, atol=2e-7, err_msg=key)

    def test_opacity_sampling_finite_differences(self):
        self.check_opacity_sampling_finite_differences(0.2)

    def test_pure_opacity_sampling_finite_differences(self):
        self.check_opacity_sampling_finite_differences(0.0)

    def check_opacity_sampling_finite_differences(self, mix):
        selected = {"02_single_opacity_linear", "10_slab_opacity_per_member_light",
                    "20_multi_slab_front_opacity", "21_multi_slab_rear_albedo",
                    "22_multi_slab_rear_translation", "40_slab_occluder_opacity_per_member_light"}
        self.assertEqual(selected & {case["name"] for case in self.cases}, selected)
        with patch.object(fd_common, "ASSETS_ROOT", self.root):
            for original in self.cases:
                if original["name"] not in selected:
                    continue
                with self.subTest(case=original["name"]):
                    case = deepcopy(original)
                    case["settings"].update(adjoint_opacity_sampling=True,
                                            adjoint_opacity_uniform_mix=mix, adjoint_passes=256)
                    result = fd_common.run_case(case, self.root / "results" / case["name"])
                    self.assertTrue(result["pass"], fd_common.format_result(result))

    def test_camera_events_match_first_bounce_targets(self):
        # Debug images route even the first camera slab through the general
        # camera-event kernel. Compare it with the first-bounce producer, with
        # full slabs and black members that still require albedo derivatives.
        for shared in (False, True):
            for enabled, shadow_paths in ((True, 1), (False, 1), (True, 0)):
                with self.subTest(shared=shared, enabled=enabled, shadow_paths=shadow_paths):
                    baseline = None
                    for debug in (False, True):
                        renderer = self.make_renderer(
                            members=8, lights=3, debug_images=debug,
                            share_local_layer_direct_lighting=shared,
                            enable_adjoint_shadow_rays=enabled,
                            adjoint_shadow_path_rays=shadow_paths,
                        )
                        rgb = fd_common._render_rgb(renderer, "camera")
                        source = np.full_like(rgb, 1.0 / rgb.size)
                        gradients, outputs = renderer.render_backward({"camera": source})
                        gradients = {key: np.asarray(value).copy()
                                     for key, value in gradients.items()}
                        self.assertGreater(np.linalg.norm(gradients["albedo"][3]), 1e-6)
                        self.assertGreater(np.linalg.norm(gradients["albedo"][-1]), 1e-6)
                        gradients.update({f"stats/{key}": np.asarray(value).copy()
                                          for key, value in outputs["gradient_stats"].items()})
                        if baseline is None:
                            baseline = gradients
                        else:
                            for key, value in gradients.items():
                                if value.dtype.kind in "iu":
                                    np.testing.assert_array_equal(value, baseline[key], err_msg=key)
                                else:
                                    np.testing.assert_allclose(
                                        value, baseline[key], rtol=3e-4, atol=2e-7, err_msg=key
                                    )

    def test_full_slab_with_skipped_members(self):
        renderer = self.make_renderer(
            members=8, share_local_layer_direct_lighting=False,
            adjoint_q_null=0.5, adjoint_q_reflect=0.5, adjoint_passes=128,
        )
        rgb = fd_common._render_rgb(renderer, "camera")
        objective = fd_common.make_objective(rgb.shape, self.cases[0]["objective"])
        _, source = objective.evaluate(rgb, gradient=True)
        gradients, _ = renderer.render_backward({"camera": source})
        parameters = renderer.get_point_parameters()
        # Exercise a late nonzero member after skipped black members, at full
        # slab capacity, including its own shadow connection.
        for parameter in ("translation_x", "rotation_y"):
            with self.subTest(parameter=parameter):
                rotation = parameter.startswith("rotation_")
                value = 0.0 if rotation else float(parameters["position"][8, 0])
                analytic = fd_common._extract_gradient(gradients, parameter, 8)
                self.assertGreater(abs(analytic), 1e-8)
                for epsilon in ((0.05, 0.015) if rotation else (1e-3, 3e-4)):
                    fd_common._set_parameter(renderer, parameter, value + epsilon, 8)
                    plus, _ = objective.evaluate(fd_common._render_rgb(renderer, "camera"), gradient=False)
                    fd_common._set_parameter(renderer, parameter, value - epsilon, 8)
                    minus, _ = objective.evaluate(fd_common._render_rgb(renderer, "camera"), gradient=False)
                    fd_common._set_parameter(renderer, parameter, value, 8)
                    numerical = (plus - minus) / (2 * epsilon)
                    absolute_tolerance = 5e-9 if rotation else 5e-7
                    self.assertLessEqual(
                        abs(analytic - numerical),
                        absolute_tolerance + 0.06 * max(abs(analytic), abs(numerical)),
                    )

    def test_relative_densification_preserves_photometric_gradients(self):
        renderer = self.make_renderer(lights=12, share_local_layer_direct_lighting=False)
        rgb = fd_common._render_rgb(renderer, "camera")
        target = np.ascontiguousarray(0.7 * rgb + 0.01, dtype=np.float32)
        renderer.upload_training_targets({"camera": target})
        photo, _ = renderer.render_rgb_loss_backward(["camera"])
        relative, outputs = renderer.render_rgb_loss_backward(
            ["camera"], {"densification_relative_error": True,
                         "densification_full_position": True,
                         "densification_radiance_floor": 0.01}
        )
        for key in photo:
            if key != "clone_signal":
                np.testing.assert_allclose(
                    relative[key], photo[key], rtol=3e-4, atol=2e-7, err_msg=key
                )
        clone_signal = np.asarray(outputs["gradient_stats"]["clone_signal_per_camera"]).copy()
        # Independently seed the full adjoint with the frozen relative-MSE
        # cotangent. It must match the auxiliary per-pixel accumulation.
        weight = 1.0 / ((np.sum(rgb * rgb + target * target, axis=2) / 6.0) + 0.01**2)
        source = np.ascontiguousarray((rgb - target) * weight[..., None] / rgb.size)
        fd_common._render_rgb(renderer, "camera")
        expected, _ = renderer.render_backward({"camera": source})
        np.testing.assert_allclose(
            clone_signal[:, 0, :], expected["position"], rtol=5e-4, atol=2e-6
        )


if __name__ == "__main__":
    unittest.main()

"""UV reflectance transfer and standard Blender import regression checks.

Run with the PALE Python environment. Set BLENDER_EXECUTABLE to also exercise
Blender's actual glTF importer and a small Cycles render.
"""
import io
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
import warnings

import numpy as np
import open3d as o3d
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from gltf_export import (SurfelMaterialSampler, export_reconstruction_glb, transfer_surfel_normals,
                         linear_to_srgb8, Z_UP_TO_Y_UP, split_disconnected_vertex_fans,
                         load_surfel_parameters, resolve_uv_parallelism)


def parameters():
    xy = np.array([(x, y) for y in np.linspace(-1, 1, 9) for x in np.linspace(-1, 1, 9)])
    n = len(xy)
    positions = np.column_stack((xy, np.zeros(n)))
    # Color detail exists in the surfels, while the mesh has only four vertices.
    colors = np.column_stack(((xy[:, 0] + 1) * 0.4 + 0.1,
                             (xy[:, 1] + 1) * 0.4 + 0.1, np.full(n, 0.18)))
    return {"position": np.vstack((positions, [0, 0, 2])),
            "rotation": np.tile([1., 0, 0, 0], (n + 1, 1)),
            "scale": np.full((n + 1, 2), 0.6),
            "albedo": np.vstack((colors, [1, 1, 1])),
            "opacity": np.ones(n + 1), "beta": np.zeros(n + 1),
            "power": np.r_[np.zeros(n), 100.]}


def plane():
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]),
        o3d.utility.Vector3iVector([[0, 1, 2], [0, 2, 3]]))
    mesh.paint_uniform_color([0, 0, 1])  # Deliberately wrong/shaded preview colors.
    return mesh


def camera():
    pose = np.diag([1., -1, -1, 1])
    pose[:3, 3] = [0, 0, 3]
    return SimpleNamespace(name="Reference camera", width=64, height=64,
                           fx=50., fy=50., cx=32., cy=32., world_to_camera=np.linalg.inv(pose))


def read_glb(path):
    raw = path.read_bytes()
    magic, version, length = struct.unpack_from("<4sII", raw)
    assert (magic, version, length) == (b"glTF", 2, len(raw))
    size, kind = struct.unpack_from("<I4s", raw, 12)
    assert kind == b"JSON"
    doc = json.loads(raw[20:20 + size])
    bin_size, kind = struct.unpack_from("<I4s", raw, 20 + size)
    assert kind == b"BIN\0"
    binary = raw[28 + size:28 + size + bin_size]
    for view in doc["bufferViews"]:
        assert view.get("byteOffset", 0) % 4 == 0
        assert view.get("byteOffset", 0) + view["byteLength"] <= doc["buffers"][0]["byteLength"]
    return doc, binary


def accessor(doc, binary, index):
    a = doc["accessors"][index]
    view = doc["bufferViews"][a["bufferView"]]
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
    dtype = {5126: "<f4", 5125: "<u4"}[a["componentType"]]
    return np.frombuffer(binary, dtype=dtype, count=a["count"] * width,
                         offset=view.get("byteOffset", 0)).reshape(a["count"], width)


class AlbedoTransferTests(unittest.TestCase):
    def test_large_mesh_uses_bounded_parallel_unwrap(self):
        partitions, threads = resolve_uv_parallelism(2_535_836)
        self.assertGreater(partitions, 1)
        self.assertLessEqual(partitions, 32)
        self.assertGreaterEqual(threads, 1)
        self.assertLessEqual(threads, 8)
        self.assertEqual(resolve_uv_parallelism(2_535_836, partitions=1), (1, 1))
        self.assertEqual(resolve_uv_parallelism(2_535_836, partitions=16, threads=4), (16, 4))
        with self.assertRaises(ValueError):
            resolve_uv_parallelism(100, partitions=-1)

    def test_linear_color_encoding(self):
        np.testing.assert_array_equal(linear_to_srgb8(np.array([0., 0.0031308, 0.18, 1.])),
                                      [0, 10, 118, 255])

    def test_light_color_and_power_do_not_affect_albedo(self):
        p = parameters()
        samples = np.array([[-.5, -.5, 0], [.5, .5, 0]])
        normals = np.tile([0, 0, 1], (2, 1))
        before = SurfelMaterialSampler(p).sample(samples, normals)
        p["position"][-1] = samples[0]
        p["albedo"][-1] = [0, 1, 0]
        p["power"][-1] = 100000
        np.testing.assert_array_equal(before, SurfelMaterialSampler(p).sample(samples, normals))
        self.assertGreater(float(before[1, 0] - before[0, 0]), .3)

    def test_thin_parallel_surfaces_do_not_blend(self):
        p = {"position": np.array([[0, 0, 0], [0, 0, .04]]),
             "rotation": np.array([[1., 0, 0, 0], [1., 0, 0, 0]]),
             "scale": np.full((2, 2), .05), "albedo": np.array([[1., 0, 0], [0., 0, 1]]),
             "opacity": np.ones(2), "beta": np.zeros(2), "power": np.zeros(2)}
        actual = SurfelMaterialSampler(p).sample(p["position"], np.tile([0, 0, 1], (2, 1)))
        np.testing.assert_allclose(actual, p["albedo"], atol=1e-6)

    def test_missing_coverage_is_reported(self):
        sampler = SurfelMaterialSampler(parameters())
        color = sampler.sample(np.array([[100., 100, 0]]), np.array([[0., 0, 1]]))
        self.assertEqual(sampler.fallback_count, 1)
        self.assertTrue(np.isfinite(color).all())

    def test_invalid_parameters_fail(self):
        p = parameters()
        p["albedo"][0, 0] = float("nan")
        with self.assertRaises(ValueError):
            SurfelMaterialSampler(p)

    def test_learned_normals_are_scale_independent_and_preserve_uncovered_vertices(self):
        expected = np.tile([0., 0., 1.], (4, 1))
        # Only the first corner has a disk tilted by 30 degrees. Its opposite
        # orientation must be flipped before blending with the geometric prior.
        n = np.array([.5, 0, np.sqrt(.75)])
        expected[0] = .75 * n + [0., 0., .125]
        expected[0] /= np.linalg.norm(expected[0])
        for scale in (.01, 1., 100.):
            mesh = plane()
            mesh.scale(scale, center=np.zeros(3))
            vertices, faces = np.array(mesh.vertices), np.array(mesh.triangles)
            p = parameters()
            p["opacity"][:] = 0
            p["opacity"][[0, 1, -1]] = 1.
            p["scale"] *= scale
            p["position"][0] = vertices[0]
            p["rotation"][0] = [np.cos(7*np.pi/12), 0., np.sin(7*np.pi/12), 0.]
            p["position"][1] = vertices[1] + [0., 0., .05*scale]  # beyond four voxels
            p["rotation"][1] = p["rotation"][0]
            p["position"][-1] = vertices[2]  # emitter
            p["rotation"][-1] = p["rotation"][0]
            info = transfer_surfel_normals(mesh, p, .01*scale)
            self.assertEqual(info["supported_vertices"], 1)
            np.testing.assert_allclose(np.asarray(mesh.vertex_normals), expected, atol=1e-8)
            np.testing.assert_array_equal(np.asarray(mesh.vertices), vertices)
            np.testing.assert_array_equal(np.asarray(mesh.triangles), faces)

    def test_opposing_slivers_get_unit_normals_without_welding(self):
        mesh = plane()
        vertices = np.vstack((mesh.vertices, [-1., -1., 1e-14], [0., 0., 0.]))
        faces = np.vstack((mesh.triangles, [0, 4, 1], [1, 4, 0], [1, 5, 2], [2, 5, 1]))
        mesh.vertices = o3d.utility.Vector3dVector(vertices)
        mesh.triangles = o3d.utility.Vector3iVector(faces)
        p = parameters()
        p["rotation"][:] = [np.cos(np.pi / 12), 0., np.sin(np.pi / 12), 0.]
        info = transfer_surfel_normals(mesh, p, .01)
        self.assertEqual(info["degenerate_normal_fallbacks"], 2)
        normals = np.asarray(mesh.vertex_normals)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
        np.testing.assert_array_equal(normals[4], normals[0])
        np.testing.assert_allclose(normals[5], [.5, 0., np.sqrt(.75)])
        np.testing.assert_array_equal(np.asarray(mesh.vertices), vertices)
        np.testing.assert_array_equal(np.asarray(mesh.triangles), faces)

    def test_pinched_vertices_split_without_changing_surface(self):
        mesh = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector([[0, 0, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0]]),
            o3d.utility.Vector3iVector([[0, 1, 2], [0, 3, 4]]))
        original_faces = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)].copy()
        mesh.vertex_normals = o3d.utility.Vector3dVector(np.eye(5, 3))
        original_normals = np.asarray(mesh.vertex_normals)[np.asarray(mesh.triangles)].copy()
        self.assertFalse(mesh.is_vertex_manifold())
        self.assertEqual(split_disconnected_vertex_fans(mesh), 1)
        self.assertTrue(mesh.is_vertex_manifold())
        np.testing.assert_array_equal(np.asarray(mesh.vertices)[np.asarray(mesh.triangles)], original_faces)
        np.testing.assert_array_equal(np.asarray(mesh.vertex_normals)[np.asarray(mesh.triangles)], original_normals)

    def test_checkpoint_reader_uses_named_albedo_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "points.ply"
            fields = "power x y z rot_w rot_x rot_y rot_z su sv albedo_b albedo_r albedo_g opacity beta extra".split()
            path.write_text("ply\nformat ascii 1.0\nelement vertex 1\n"
                            + "".join(f"property float {field}\n" for field in fields)
                            + "end_header\n0 1 2 3 1 0 0 0 .1 .2 .3 .1 .2 1 0 99\n")
            result = load_surfel_parameters(path)
            np.testing.assert_allclose(result["albedo"], [[.1, .2, .3]])
            np.testing.assert_allclose(result["position"], [[1, 2, 3]])
            self.assertEqual(result["power"].shape, (1,))


class GlbExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "reconstruction.glb"

    def tearDown(self):
        self.temp.cleanup()

    def test_ggx_export_preserves_learned_normals_on_both_sides_of_uv_seams(self):
        mesh, p = plane(), parameters()
        p["rotation"][:, :] = [np.cos(.2), 0., np.sin(.2), 0.]
        transfer_surfel_normals(mesh, p, .01)
        expected = np.array(mesh.vertex_normals)
        self.assertTrue(np.all(expected[:, 0] > .2))
        export_reconstruction_glb(mesh, p, self.path, texture_size=64, include_lights=False,
                                  preserve_vertex_normals=True, uv_partitions=1)
        doc, binary = read_glb(self.path)
        self.assertEqual(len(doc["images"]), 2)
        primitive = doc["meshes"][0]["primitives"][0]
        attributes = primitive["attributes"]
        xyz = accessor(doc, binary, attributes["POSITION"]) @ Z_UP_TO_Y_UP
        normals = accessor(doc, binary, attributes["NORMAL"]) @ Z_UP_TO_Y_UP
        indices = accessor(doc, binary, primitive["indices"]).reshape(-1, 3)
        for tri in indices:
            for idx in tri:
                original, = np.flatnonzero(np.all(np.asarray(mesh.vertices) == xyz[idx], axis=1))
                np.testing.assert_allclose(normals[idx], expected[original], atol=1e-6)

    def test_texture_coordinates_recover_surfel_albedo(self):
        p = parameters()
        mesh = plane()
        export_reconstruction_glb(mesh, p, self.path, cameras=[camera()], texture_size=128,
                                  uv_partitions=2, uv_threads=2, surfel_bsdf="lambertian",
                                  emitter_response_matrix=np.eye(3))
        doc, binary = read_glb(self.path)
        # Open3D may use fewer partitions on this tiny two-triangle fixture.
        self.assertGreaterEqual(doc["asset"]["extras"]["uv_partitions"], 1)
        self.assertEqual(doc["asset"]["extras"]["uv_threads"], 2)
        primitive = doc["meshes"][0]["primitives"][0]
        self.assertNotIn("COLOR_0", primitive["attributes"])
        self.assertEqual(doc["materials"][0]["extensions"]["KHR_materials_specular"]["specularFactor"], 0)
        self.assertEqual(doc["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["texCoord"], 0)
        image_view = doc["bufferViews"][doc["images"][0]["bufferView"]]
        png = binary[image_view["byteOffset"]:image_view["byteOffset"] + image_view["byteLength"]]
        self.assertEqual(png, self.path.with_name("reconstruction_albedo.png").read_bytes())
        texture = np.asarray(Image.open(io.BytesIO(png)))
        vertices = accessor(doc, binary, primitive["attributes"]["POSITION"]) @ Z_UP_TO_Y_UP
        uvs = accessor(doc, binary, primitive["attributes"]["TEXCOORD_0"])
        triangles = accessor(doc, binary, primitive["indices"]).reshape(-1, 3)
        # Sample several asymmetric positions so a vertical texture flip fails.
        sampler = SurfelMaterialSampler(p)
        for tri in triangles:
            for bary in ([.2, .3, .5], [.6, .3, .1], [.15, .7, .15]):
                xyz = np.array(bary) @ vertices[tri]
                uv = np.array(bary) @ uvs[tri]
                pixel = np.clip((uv * 128).astype(int), 0, 127)
                actual = texture[pixel[1], pixel[0]]
                expected = linear_to_srgb8(sampler.sample(xyz[None], np.array([[0, 0, 1]])))[0]
                np.testing.assert_allclose(actual, expected, atol=4)
        # The source mesh and preview color remain intact.
        np.testing.assert_array_equal(np.asarray(mesh.vertex_colors), [[0, 0, 1]] * 4)
        light_node = next(n for n in doc["nodes"] if n["name"].startswith("Beta emitter"))
        light = doc["meshes"][light_node["mesh"]]["primitives"][0]
        np.testing.assert_allclose(accessor(doc, binary, light["attributes"]["POSITION"])[0], [0, 2, 0])
        np.testing.assert_allclose(light_node["extras"]["emission_amplitudes"],
                                   100 * 5 / (math.pi**2 * .6**2))
        camera_node = next(n for n in doc["nodes"] if "camera" in n)
        transform = np.array(camera_node["matrix"]).reshape(4, 4, order="F")
        np.testing.assert_allclose(transform[:3, 3], [0, 3, 0])
        np.testing.assert_allclose(-transform[:3, 2], [0, -1, 0])

    def test_nonstandard_cameras_are_omitted_explicitly(self):
        cam = camera()
        cam.cx = 10
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            export_reconstruction_glb(plane(), parameters(), self.path, cameras=[cam], texture_size=32,
                                      include_lights=False)
        doc, _ = read_glb(self.path)
        self.assertNotIn("cameras", doc)
        self.assertEqual(doc["asset"]["extras"]["omitted_cameras"], [cam.name])
        self.assertTrue(any("asymmetric" in str(w.message) for w in caught))

    @unittest.skipUnless(os.environ.get("BLENDER_EXECUTABLE"), "Set BLENDER_EXECUTABLE for real import/render validation")
    def test_blender_import_and_linear_irradiance(self):
        p = parameters()
        p["albedo"][:-1] = .18
        export_reconstruction_glb(plane(), p, self.path, cameras=[camera()], texture_size=64)
        script = Path(__file__).with_name("verify_gltf_in_blender.py")
        result = subprocess.run([os.environ["BLENDER_EXECUTABLE"], "--background", "--factory-startup",
                                 "--python-exit-code", "1", "--python", str(script), "--", str(self.path)],
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("BLENDER_GLTF_VERIFIED", result.stdout)


if __name__ == "__main__":
    unittest.main()

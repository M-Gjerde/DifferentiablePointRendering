"""Run: python -m unittest discover -s test -p test_sample_mesh_surfels.py"""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import warnings

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python' / 'dataset_utils'))
import sample_mesh_surfels as sampler


def plane():
    return trimesh.Trimesh(vertices=[[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]],
                           faces=[[0, 1, 2], [0, 2, 3]], process=False)


class MeshSurfelTests(unittest.TestCase):
    def test_even_exact_reproducible_and_covered(self):
        mesh = plane()
        a = sampler.even_samples(mesh, 400, np.random.default_rng(12))
        b = sampler.even_samples(mesh, 400, np.random.default_rng(12))
        np.testing.assert_array_equal(a[0], b[0])
        points, faces, bary, separation = a
        self.assertEqual(points.shape, (400, 3))
        np.testing.assert_allclose(points[:, 2], 0)
        np.testing.assert_allclose(bary.sum(axis=1), 1)
        nearest = cKDTree(points).query(points, k=2)[0][:, 1]
        self.assertGreaterEqual(nearest.min(), separation * (1-1e-10))
        normals = mesh.face_normals[faces]
        radii, missing, _ = sampler.fit_radii(mesh, points, normals, np.random.default_rng(3), -8, .999, 1.2, 16)
        self.assertEqual(missing, 0)
        result = sampler.coverage_report(mesh, points, normals, radii, np.random.default_rng(4), -8, .999, 20000)
        self.assertGreater(result['fraction_at_target'], .999)

    def test_curved_surface_frames(self):
        mesh = trimesh.creation.icosphere(subdivisions=3)
        points, faces, _, _ = sampler.even_samples(mesh, 1000, np.random.default_rng(7))
        normals = mesh.face_normals[faces]
        q = sampler.quaternions(normals)
        rotated = Rotation.from_quat(q[:, [1, 2, 3, 0]]).apply([0, 0, 1])
        np.testing.assert_allclose(rotated, normals, atol=1e-12)
        radii, _, _ = sampler.fit_radii(mesh, points, normals, np.random.default_rng(8), -8, .999, 1.2, 16)
        result = sampler.coverage_report(mesh, points, normals, radii, np.random.default_rng(9), -8, .999, 12000)
        self.assertGreater(result['fraction_at_target'], .995)

    def test_opposite_sheet_not_used_as_coverage(self):
        points = np.array([[0., 0., 0.]])
        chunks = list(sampler.nearest_surface_samples(points, np.array([[0, 0, 1.]]),
                      np.array([[0, 0, .001]]), np.array([[0, 0, -1.]]), 1))
        self.assertFalse(chunks[0][3][0])

    def test_vertex_colors_interpolate_in_linear_space(self):
        mesh = plane()
        mesh.visual.vertex_colors = [[255, 0, 0, 255], [0, 255, 0, 255],
                                     [0, 0, 255, 255], [128, 128, 128, 255]]
        colors = sampler.sample_colors(mesh, np.array([0, 1]), np.array([[1/3]*3, [0, 0, 1]]))
        np.testing.assert_allclose(colors[0], [1/3]*3)
        np.testing.assert_allclose(colors[1], [0.2158605]*3, atol=1e-7)

    def test_obj_materials_and_texture_uv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = np.array([[[255, 0, 0], [0, 255, 0]],
                              [[0, 0, 255], [255, 255, 255]]], dtype=np.uint8)
            Image.fromarray(image).save(root / 'texture.png')
            (root / 'mesh.mtl').write_text('newmtl painted\nKd 1 1 1\nmap_Kd texture.png\n'
                                         'newmtl solid\nKd 0.1234 0.25 0.75\n')
            (root / 'mesh.obj').write_text('mtllib mesh.mtl\n'
                'v 0 0 0\nv 1 0 0\nv 0 1 0\nv 2 0 0\nv 3 0 0\nv 2 1 0\n'
                'vt 0.25 0.25\nvt 0.75 0.25\nvt 0.25 0.75\n'
                'usemtl painted\nf 1/1 2/2 3/3\nusemtl solid\nf 4 5 6\n')
            meshes = sampler.load_meshes(root / 'mesh.obj')
            self.assertEqual(len(meshes), 2)
            for mesh in meshes:
                color = sampler.sample_colors(mesh, np.array([0]), np.array([[1., 0, 0]]))[0]
                if mesh.visual.material.name == 'solid':
                    np.testing.assert_allclose(color, [.1234, .25, .75], atol=1e-6)
                else:
                    np.testing.assert_allclose(color, [0, 0, 1], atol=1e-6)
            np.testing.assert_allclose(sampler.sample_texture(Image.fromarray(image),
                                        np.array([[.25, .75], [1.25, -.25]])), [[1, 0, 0]]*2)
            (root / 'texture.png').unlink()
            with self.assertRaisesRegex(ValueError, 'base-color texture'):
                sampler.load_meshes(root / 'mesh.obj')

    def test_mesh_ply_to_viewer_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mesh = plane()
            mesh.visual.vertex_colors = [128, 64, 255, 255]
            mesh.export(root / 'mesh.ply')
            args = sampler.parse_args([str(root / 'mesh.ply'), str(root / 'surfels.ply'), '-n', '100'])
            with contextlib.redirect_stdout(io.StringIO()):
                data, _ = sampler.convert(args)
            raw = (root / 'surfels.ply').read_bytes()
            header, body = raw.split(b'end_header\n', 1)
            fields = [line.split()[-1].decode() for line in header.splitlines() if line.startswith(b'property')]
            self.assertEqual(fields, sampler.FIELDS)
            loaded = np.frombuffer(body, dtype='<f4').reshape(-1, 16)
            np.testing.assert_array_equal(data, loaded)
            self.assertEqual(len(data), 103)
            np.testing.assert_allclose(data[:, 12], 1)
            np.testing.assert_allclose(data[:100, 14:], 0)
            np.testing.assert_allclose(data[:100, 9:12], np.tile(sampler.srgb_to_linear(np.array([128, 64, 255])/255), (100, 1)), rtol=1e-6)
            np.testing.assert_allclose(data[-3:, 15], args.light_power)
            np.testing.assert_allclose(data[-3:, 2], .5)
            report = json.loads((root / 'surfels.coverage.json').read_text())
            self.assertEqual(report['total_ply_vertices'], 103)
            self.assertEqual(len(report['lights']), 3)
            args.no_light = True
            with contextlib.redirect_stdout(io.StringIO()):
                unlit, _ = sampler.convert(args)
            np.testing.assert_array_equal(unlit, data[:100])
            report = json.loads((root / 'surfels.coverage.json').read_text())
            self.assertEqual(report['lights'], [])
            self.assertTrue((root / 'surfels.coverage.json').exists())

    def test_bump_only_obj_reports_missing_base_color(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'mesh.mtl').write_text('newmtl Dragon\nKd 0.8 0.79 0.77\n'
                                          'map_Bump -bm 1.0 normal.jpg\n')
            (root / 'mesh.obj').write_text('mtllib mesh.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\n'
                                          'vt 0 0\nvt 1 0\nvt 0 1\nusemtl Dragon\nf 1/1 2/2 3/3\n')
            mesh = sampler.load_meshes(root / 'mesh.obj')[0]
            output = io.StringIO()
            with contextlib.redirect_stdout(output), self.assertWarnsRegex(UserWarning, 'normal/bump map but no base-color'):
                sampler.report_color_sources(mesh)
            self.assertIn('constant base color', output.getvalue())
            np.testing.assert_allclose(sampler.sample_colors(mesh, np.array([0]),
                np.array([[1/3, 1/3, 1/3]])), [[.8, .79, .77]])

    def test_footprint_scale_updates_coverage_preserves_model_and_lights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mesh = plane()
            mesh.visual.vertex_colors = [128, 64, 255, 255]
            mesh.export(root / 'mesh.ply')
            args = sampler.parse_args([str(root / 'mesh.ply'), str(root / 'out.ply'), '-n', '100'])
            with contextlib.redirect_stdout(io.StringIO()):
                original, before = sampler.convert(args)
            args.scale = .5
            with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                scaled, after = sampler.convert(args)
            np.testing.assert_allclose(scaled[:100, 7:9], original[:100, 7:9] * .5)
            np.testing.assert_array_equal(scaled[:100, :7], original[:100, :7])
            np.testing.assert_array_equal(scaled[:100, 9:], original[:100, 9:])
            np.testing.assert_array_equal(scaled[100:], original[100:])
            self.assertLess(after[0]['fraction_at_target'], before[0]['fraction_at_target'])
            report = json.loads((root / 'out.coverage.json').read_text())
            self.assertEqual(report['scale'], .5)

    def test_scale_argument_validation(self):
        for value in ('0', '-1', 'nan', 'inf'):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                sampler.parse_args(['in.obj', 'out.ply', '-n', '10', '--scale', value])
        self.assertEqual(sampler.parse_args(['in.obj', 'out.ply', '-n', '10', '--scale', '2']).scale, 2)

    def test_normal_noise_is_bounded_reproducible_and_isotropic(self):
        normals = np.tile([0., 0., 1.], (20000, 1))
        tilted = sampler.perturb_normals(normals, .5, np.random.default_rng(42))
        np.testing.assert_array_equal(tilted, sampler.perturb_normals(normals, .5, np.random.default_rng(42)))
        np.testing.assert_allclose(np.linalg.norm(tilted, axis=1), 1, atol=1e-14)
        angles = np.rad2deg(np.arccos(tilted[:, 2]))
        self.assertGreater(angles.mean(), .25)
        self.assertLessEqual(angles.max(), .5 + 1e-10)
        np.testing.assert_allclose(tilted[:, :2].mean(axis=0), 0, atol=1e-4)
        np.testing.assert_array_equal(sampler.perturb_normals(normals, 0, np.random.default_rng(0)), normals)
        for value in ('-1', '90', 'nan', 'inf'):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                sampler.parse_args(['in.obj', 'out.ply', '-n', '10', '--normal-noise-deg', value])

    def test_normal_noise_changes_only_model_orientations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mesh = plane()
            mesh.visual.vertex_colors = [128, 64, 255, 255]
            mesh.export(root / 'mesh.ply')
            args = sampler.parse_args([str(root / 'mesh.ply'), str(root / 'out.ply'), '-n', '100'])
            with contextlib.redirect_stdout(io.StringIO()):
                noisy, _ = sampler.convert(args)
                args.normal_noise_deg = 0
                flat, _ = sampler.convert(args)
            np.testing.assert_array_equal(noisy[:100, :3], flat[:100, :3])
            np.testing.assert_array_equal(noisy[:100, 7:], flat[:100, 7:])
            np.testing.assert_array_equal(noisy[100:], flat[100:])
            normals = Rotation.from_quat(noisy[:100, [4, 5, 6, 3]]).apply([0, 0, 1])
            self.assertGreater(np.std(normals[:, 0]), 0.001)
            self.assertLessEqual(np.rad2deg(np.arccos(normals[:, 2])).max(), .50001)

    def test_light_uses_all_mesh_bounds_and_custom_power(self):
        a, b = plane(), plane()
        a.apply_translation([10, -3, 2])
        b.apply_translation([10, -3, 4])
        lights = sampler.overhead_lights([a, b], 75)
        self.assertEqual(lights.shape, (3, 16))
        np.testing.assert_allclose(lights[:, 2], 5)
        np.testing.assert_allclose(lights[:, 7:9], .5)
        np.testing.assert_allclose(lights[:, -1], 75)
        offsets = lights[:, :3] - [10.5, -2.5, 3]
        horizontal = np.linalg.norm(offsets[:, :2], axis=1)
        np.testing.assert_allclose(horizontal, offsets[:, 2])  # 45-degree elevation
        azimuths = np.sort(np.mod(np.arctan2(offsets[:, 1], offsets[:, 0]), 2*np.pi))
        np.testing.assert_allclose(np.diff(np.r_[azimuths, azimuths[0]+2*np.pi]), 2*np.pi/3)
        normals = Rotation.from_quat(lights[:, [4, 5, 6, 3]]).apply([0, 0, 1])
        np.testing.assert_allclose(normals, -offsets / np.linalg.norm(offsets, axis=1)[:, None], atol=1e-12)

    def test_gltf_and_glb_embedded_texture_factor_and_transform(self):
        mesh = plane()
        image = Image.fromarray(np.array([[[255, 0, 0], [0, 255, 0]],
                                         [[0, 0, 255], [255, 255, 255]]], dtype=np.uint8))
        mesh.visual = trimesh.visual.TextureVisuals(
            uv=np.tile([.25, .25], (4, 1)),
            material=trimesh.visual.material.PBRMaterial(
                baseColorTexture=image, baseColorFactor=[128, 255, 64, 255]))
        transform = np.eye(4)
        transform[:3, 3] = [3, 4, 5]
        scene = trimesh.Scene()
        scene.add_geometry(mesh, transform=transform)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'model.glb').write_bytes(scene.export(file_type='glb'))
            for name, blob in scene.export(file_type='gltf').items():
                (root / name).write_bytes(blob)
            for path in [root / 'model.glb', root / 'model.gltf']:
                loaded = sampler.load_meshes(path)[0]
                np.testing.assert_allclose(loaded.bounds, [[3, -5, 4], [4, -5, 5]])
                rgb = sampler.sample_colors(loaded, np.array([0]), np.array([[1., 0, 0]]))
                np.testing.assert_allclose(rgb, [[0, 0, 64/255]], atol=1e-6)
                args = sampler.parse_args([str(path), str(root / 'out.ply'), '-n', '40'])
                with contextlib.redirect_stdout(io.StringIO()):
                    data, _ = sampler.convert(args)
                np.testing.assert_allclose(data[:40, 9:12], np.tile([0, 0, 64/255], (40, 1)), atol=1e-6)
                self.assertEqual(data[-1, 15], args.light_power)
                self.assertGreater(data[-1, 2], 5)

    def test_invalid_and_count_allocation(self):
        np.testing.assert_array_equal(sampler.allocate_counts([1, 3], 100), [26, 74])
        with self.assertRaises(ValueError):
            sampler.allocate_counts([1, 1], 1)
        for extra in (['-n', '0'], ['-n', '1', '--target-alpha', '1'], ['-n', '1', '--overlap', 'nan'],
                      ['-n', '1', '--light-power', 'nan'], ['-n', '1', '--light-power', '-1']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                sampler.parse_args(['in.obj', 'out.ply'] + extra)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'points.ply'
            trimesh.points.PointCloud([[0, 0, 0]]).export(path)
            with self.assertRaisesRegex(ValueError, 'mesh faces'):
                sampler.load_meshes(path)


if __name__ == '__main__':
    unittest.main()

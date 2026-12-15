import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from viewer_mesh_export import ascii_surfel_copy, prepare_export, parse_args
from run_config import load_run_config


class ViewerMeshExportTests(unittest.TestCase):
    def test_binary_live_packet_converts_without_rewriting_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "live.ply"
            source.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty float x\nproperty float power\nend_header\n" +
                               struct.pack("<4f", .1, 0, 2.5, 17))
            original = source.read_bytes()
            result = ascii_surfel_copy(source, root / "points.ply")
            self.assertEqual(source.read_bytes(), original)
            text = result.read_text()
            self.assertIn("format ascii 1.0", text)
            np.testing.assert_allclose(np.loadtxt(text.split("end_header\n")[1].splitlines()), [[.1, 0], [2.5, 17]], rtol=1e-6)

    def test_private_scene_preserves_camera_assets_and_frozen_emitter_edits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "dataset"
            source.mkdir()
            (source / "light.obj").write_text("v 0 0 0\n")
            scene = root / "frozen.xml"
            scene.write_text('<scene><sensor type="perspective" id="cam"/><shape type="obj" id="light"><string name="filename" value="light.obj"/><emitter type="area"><float name="power" value="1"/></emitter></shape></scene>')
            points = root / "points.ply"
            points.write_text("ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nend_header\n3\n")
            manifest = dict(source_scene=str(scene), source_scene_base=str(source), asset_root=str(root), pointcloud=str(points), entities=[
                dict(name="light", translation=[1, 2, 3], scale=[1, 1, 1], rotation_xyzw=[0, 0, 0, 1], emitter=dict(color=[.2, .3, .4], power=7))])
            workspace = root / "workspace.json"
            workspace.write_text(json.dumps(manifest))
            config = root / "original_config.json"
            config.write_text(json.dumps(dict(assets_root="old", scene_xml="old.xml", renderer_settings=dict(renderer_seed=17))))
            run, frozen = prepare_export(workspace, root / "export", config)
            exported = ET.parse(run / "scene.xml").getroot()
            self.assertIsNotNone(exported.find("sensor[@id='cam']"))
            light = exported.find("shape[@id='light']")
            self.assertEqual(light.find("string").get("value"), str(source / "light.obj"))
            self.assertEqual(light.find("emitter/float").get("value"), "7")
            self.assertEqual(light.find("transform/translate").get("x"), "1")
            self.assertEqual(load_run_config(run)["renderer_settings"]["renderer_seed"], 17)
            self.assertEqual(frozen.read_bytes(), points.read_bytes())
            self.assertIn('value="1"', scene.read_text())
            self.assertEqual(json.loads(config.read_text())["scene_xml"], "old.xml")

    def test_truncated_binary_packet_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "live.ply"
            source.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 2\nproperty float x\nend_header\n" + struct.pack("<f", 1))
            with self.assertRaisesRegex(ValueError, "Truncated"):
                ascii_surfel_copy(source, root / "points.ply")

    def test_supervisor_arguments_are_consumed_and_extractor_options_preserved(self):
        args, extra = parse_args(["--workspace", "/tmp/workspace.json", "-o", "/tmp/export", "--viewer-session", "/tmp/session", "--no-export-gltf", "--mesh-res", "512"])
        self.assertEqual(args.output, Path("/tmp/export"))
        self.assertEqual(extra, ["--no-export-gltf", "--mesh-res", "512"])


if __name__ == "__main__":
    unittest.main()

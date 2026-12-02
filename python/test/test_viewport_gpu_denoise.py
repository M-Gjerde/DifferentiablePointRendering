"""Exercise the built viewer and OIDN on a real CUDA or HIP rendering device."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import yaml


ROOT = Path(__file__).resolve().parents[2]
VIEWER = os.environ.get("PALE_DENOISE_VIEWER")


@unittest.skipUnless(VIEWER, "set PALE_DENOISE_VIEWER to the GPU-enabled viewer executable")
class ViewportGpuDenoise(unittest.TestCase):
    def render(self, work, preset, spp, seed, denoise=False):
        config = work / "viewer.yaml"
        config.write_text(yaml.safe_dump(dict(preset, path_samples=spp, renderer_seed=seed)))
        image = work / "capture.png"
        args = [Path(VIEWER).resolve(), "--assets", work, "--render-preset", config, "--render-png", image]
        if denoise:
            args.append("--denoise")
        run = subprocess.run(args, cwd=work, capture_output=True, text=True, timeout=180)
        self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
        if denoise:
            self.assertRegex(run.stdout + run.stderr, r"OIDN (CUDA|HIP) denoised")
        with Image.open(image) as result:
            return np.asarray(result.convert("RGBA")).copy()

    def test_quality_and_coverage(self):
        for scene_name, grid in (("CornellBox", 1), ("FoxReflection", 2)):
            with self.subTest(scene=scene_name), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                source = ROOT / "Assets" / "PathTracing" / scene_name
                preset = yaml.safe_load((source / "viewer.yaml").read_text())
                camera = ET.parse(source / preset["scene"])
                film_width = camera.find('.//*[@name="width"]')
                scale = 144 / int(film_width.get("value"))
                for key in ("width", "height", "fx", "fy", "cx", "cy"):
                    item = camera.find(f'.//*[@name="{key}"]')
                    value = float(item.get("value")) * scale
                    item.set("value", str(round(value) if key in ("width", "height") else value))
                camera.write(work / "scene.xml")
                preset.update(scene="scene.xml", pointcloud=str((source / preset["pointcloud"]).resolve()), aa_grid=grid)

                raw = self.render(work, preset, 4, 137)
                filtered = self.render(work, preset, 4, 137, denoise=True)
                reference = self.render(work, preset, 256, 281)
                np.testing.assert_array_equal(raw[..., 3], filtered[..., 3])
                self.assertFalse(np.any(filtered[raw[..., 3] == 0, :3]))

                def linear_foreground(image):
                    rgb = image[..., :3].astype(float) / 255
                    return np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4) * (image[..., 3:] / 255)

                target = linear_foreground(reference)
                raw_error = np.mean((linear_foreground(raw) - target) ** 2)
                filtered_error = np.mean((linear_foreground(filtered) - target) ** 2)
                self.assertLess(filtered_error, raw_error)

    def test_emitter_on_transparent_background(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "scene.xml").write_text(f"""<scene version="3.0.0"><sensor type="perspective" id="camera">
              <string name="camera_model" value="pinhole_intrinsics"/>
              <float name="fx" value="112"/><float name="fy" value="112"/>
              <float name="cx" value="56"/><float name="cy" value="56"/>
              <transform name="to_world"><lookat origin="0,0,2" target="0,0,0" up="0,1,0"/></transform>
              <film type="hdrfilm"><integer name="width" value="112"/><integer name="height" value="112"/>
              <rfilter type="box"/></film></sensor>
              <shape type="obj" id="panel"><string name="filename" value="{work / 'panel.obj'}"/>
              <emitter type="area"><rgb name="color" value=".4,.2,.1"/><float name="power" value=".2"/>
              </emitter></shape></scene>""")
            (work / "panel.obj").write_text("v -0.94 -0.18 0\nv -0.68 -0.18 0\nv -0.68 0.18 0\nv -0.94 0.18 0\n"
                                            "f 1 2 3\nf 1 3 4\n")
            fields = ("x y z rot_w rot_x rot_y rot_z su sv albedo_r albedo_g albedo_b "
                      "opacity beta shape power emission_r emission_g emission_b").split()
            header = ["ply", "format ascii 1.0", "element vertex 1", *(f"property float {f}" for f in fields), "end_header"]
            (work / "lamp.ply").write_text("\n".join(header + ["0 0 0 1 0 0 0 .55 .7 0 0 0 .8 4 0 1 .15 .1 .05", ""]))
            preset = dict(scene="scene.xml", pointcloud="lamp.ply", integrator="path_tracing", path_bounces=1, aa_grid=2)
            raw = self.render(work, preset, 4, 137)
            filtered = self.render(work, preset, 4, 137, denoise=True)
            alpha = raw[..., 3]
            self.assertTrue(np.any(alpha == 0))
            partial = (alpha > 0) & (alpha < 255)
            self.assertTrue(np.any(partial))
            self.assertGreater(int(raw[partial, :3].max()), 20)
            self.assertGreater(int(filtered[partial, :3].max()), 20)
            opaque = alpha == 255
            self.assertGreater(np.count_nonzero(opaque), 50)
            self.assertGreater(int(raw[opaque, :3].max()), 20)
            np.testing.assert_array_equal(raw[opaque, :3], filtered[opaque, :3])
            np.testing.assert_array_equal(alpha, filtered[..., 3])
            self.assertFalse(np.any(filtered[alpha == 0, :3]))


if __name__ == "__main__":
    unittest.main()

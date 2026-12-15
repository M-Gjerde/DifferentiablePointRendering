"""Opt-in real optimizer smoke checks (requires built pale and training dependencies).

PALE_RUN_TRAINING_SMOKE=1 PYTHONPATH=cmake-build-pybind:python python -m unittest \
    discover -s test -p test_viewer_training_optimizer.py -v
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


def run_worker(root, native):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
    from config import OptimizationConfig, RendererSettingsConfig
    from main import main
    config = OptimizationConfig(
        assets_root=root, dataset_path=root, scene_xml=str(root / "scene.xml"),
        scene_xml_is_explicit=True, pointcloud_ply=str(root / "points.ply"),
        pointcloud_ply_is_explicit=True, output_dir=root / "run", output_dir_is_explicit=True,
        viewer_session=root / "session", viewer_live_interval=60,
        iterations=3, use_device_training_step=native, use_position_lr_scene_scale=False,
        densification_use_cloning=False, densification_diagnostics=False,
        densification_interval=0, prune_interval=0, mesh_extraction_interval=0,
        save_final_mesh=False, save_interval=0, save_ply_files_interval=100,
        enable_metrics=False, enable_image_preview=False,
        alpha_loss_start_iteration=0, depth_distort_weight=0, normal_consistency_weight=0,
    )
    main(config, RendererSettingsConfig(photons=32, adjoint_passes=1, logging=5))


@unittest.skipUnless(os.environ.get("PALE_RUN_TRAINING_SMOKE") == "1", "opt-in native optimizer test")
class ViewerOptimizerSmokeTests(unittest.TestCase):
    def check_optimizer(self, native):
        import numpy as np
        from PIL import Image
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
        from viewer_session import atomic_json
        with tempfile.TemporaryDirectory(prefix="pale-viewer-optimizer-") as temporary:
            root = Path(temporary)
            (root / "images").mkdir()
            Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(root / "images/camera.png")
            (root / "scene.xml").write_text('''<scene version="3.0.0">
  <sensor type="perspective" id="camera">
    <string name="camera_model" value="pinhole_intrinsics"/>
    <float name="near_clip" value="0.01"/><float name="far_clip" value="100"/>
    <float name="fx" value="4"/><float name="fy" value="4"/>
    <float name="cx" value="2"/><float name="cy" value="2"/>
    <transform name="to_world"><lookat origin="0,0,0" target="0,0,-1" up="0,1,0"/></transform>
    <film type="hdrfilm"><integer name="width" value="4"/><integer name="height" value="4"/></film>
  </sensor>
</scene>''')
            properties = "x y z rot_w rot_x rot_y rot_z su sv albedo_r albedo_g albedo_b opacity beta shape power".split()
            (root / "points.ply").write_text("ply\nformat ascii 1.0\nelement vertex 2\n" +
                "".join(f"property float {name}\n" for name in properties) + "end_header\n" +
                "0 0 -1 1 0 0 0 .5 .5 .5 .5 .5 .4 0 0 0\n" +
                "0 0 -1.2 1 0 0 0 .5 .5 .5 .5 .5 .5 0 0 0\n")
            session = root / "session"
            atomic_json(session / "command.json", dict(sequence=1, command="pause"))
            environment = dict(os.environ, MPLCONFIGDIR=str(root / "mpl"))
            environment.setdefault("ACPP_APPDB_DIR",str(root/"jit"))
            with (root / "training.log").open("w") as log:
                process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                    "--worker", str(root), str(int(native))], stdout=log, stderr=log, env=environment)
                try:
                    def wait(predicate):
                        deadline = time.monotonic() + 180
                        while time.monotonic() < deadline:
                            try:
                                state = json.loads((session / "status.json").read_text())
                                if predicate(state):
                                    return state
                            except (FileNotFoundError, json.JSONDecodeError):
                                pass
                            if process.poll() is not None:
                                self.fail((root / "training.log").read_text()[-8000:])
                            time.sleep(.05)
                        self.fail("Timed out waiting for optimizer: " + (root / "training.log").read_text()[-8000:])
                    wait(lambda state: state["state"] == "paused")
                    atomic_json(session / "command.json", dict(sequence=2, command="tune",
                        parameters=dict(learning_rate_position=1e-9, alpha_loss_weight=.002)))
                    tuned = wait(lambda state: state["ack"] == 2)
                    self.assertEqual(tuned["parameters"]["learning_rate_position"], 1e-9)
                    atomic_json(session / "command.json", dict(sequence=3, command="resume"))
                    self.assertEqual(process.wait(timeout=180), 0, (root / "training.log").read_text()[-8000:])
                    state = json.loads((session / "status.json").read_text())
                    self.assertEqual(state["state"], "completed")
                    self.assertEqual(state["iteration"], 3)
                    self.assertEqual(state["saved_iteration"], 3)
                    self.assertGreater(state["loss"],0)  # The tuned coverage term actually participates.
                    self.assertTrue((root / "run/points/iter_00001_points.ply").exists())
                    self.assertTrue((root / "run/points_final.ply").exists())
                    self.assertEqual(json.loads((session / "live.json").read_text())["iteration"], 3)
                    history = [json.loads(line) for line in (root / "run/parameter_changes.jsonl").read_text().splitlines()]
                    self.assertEqual(history[0]["iteration"], 1)
                finally:
                    if process.poll() is None:
                        process.kill()  # Only this test-owned subprocess.
                        process.wait()

    def test_native_optimizer(self):
        self.check_optimizer(True)

    def test_host_optimizer(self):
        self.check_optimizer(False)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        run_worker(Path(sys.argv[2]), bool(int(sys.argv[3])))
    else:
        unittest.main()

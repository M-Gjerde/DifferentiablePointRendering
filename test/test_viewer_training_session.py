import json
import math
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from viewer_session import ViewerSession, TUNABLE_FIELDS, atomic_json, validate_patch, materialize_workspace
from config import OptimizationConfig, parse_args, resolve_learning_rates
from config_checkpoint import configure_checkpoint


class ViewerSessionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.config = SimpleNamespace(output_dir=self.root / "run", scene_xml=self.root / "scene.xml",
                                      resume_iteration_offset=0, iterations=1000,
                                      **{key: 0.1 for key in TUNABLE_FIELDS})
        self.config.output_dir.mkdir()
        self.session = ViewerSession(self.root / "session", 0.1)
        self.session.configure(self.config)

    def tearDown(self):
        self.session.finish()
        self.temporary.cleanup()

    def command(self, sequence, command, **extra):
        atomic_json(self.session.directory / "command.json", dict(sequence=sequence, command=command, **extra))

    def test_live_interval_defaults_to_ten_seconds_and_accepts_overrides(self):
        self.assertEqual(parse_args(argv=[]).viewer_live_interval, 10.0)
        self.assertEqual(parse_args(argv=["--viewer-live-interval", "2.5"]).viewer_live_interval, 2.5)
        session = ViewerSession(self.root / "default-session")
        session.finish()
        self.assertEqual(session.interval, 10.0)

    def test_activity_is_visible_before_native_work_and_clears_on_first_completed_iteration(self):
        path = self.session.directory / "status.json"
        self.session.set_activity("Rendering initial camera images")
        self.assertEqual(json.loads(path.read_text())["activity"], "Rendering initial camera images")
        self.session.boundary(self.config, 0)
        self.session.set_activity("Running first optimizer step (iteration 1)")
        state = json.loads(path.read_text())
        self.assertEqual((state["activity"], state["iteration"]), ("Running first optimizer step (iteration 1)", 0))
        self.session.progress(1, {}, 5, 87.06)
        state = json.loads(path.read_text())
        self.assertNotIn("activity", state)
        self.assertEqual(state["iteration"], 1)

    def test_transactional_tuning_and_ack(self):
        self.command(1, "tune", parameters={"learning_rate_position": 1e-9, "alpha_loss_weight": 0.3})
        changed = self.session.boundary(self.config, 17)
        self.assertEqual(changed["learning_rate_position"], 1e-9)
        self.assertEqual(self.config.alpha_loss_weight, .3)
        self.assertEqual(self.session.state["applied_at_iteration"], 18)
        self.assertEqual(self.session.boundary(self.config, 18), {})
        history = (self.config.output_dir / "parameter_changes.jsonl").read_text().splitlines()
        self.assertEqual(len(history), 1)
        self.command(2, "tune", parameters={"alpha_loss_weight": 2, "learning_rate_scale": -1})
        self.assertEqual(self.session.boundary(self.config, 19), {})
        self.assertEqual(self.config.alpha_loss_weight, .3)
        self.assertEqual(self.session.state["ack"], 2)
        self.assertTrue(self.session.state["command_error"])

    def test_rejects_nonfinite_or_unsupported_parameters(self):
        for patch in ({"alpha_loss_weight": math.nan}, {"alpha_loss_weight": True},
                      {"iterations": 2}, {}, {"alpha_loss_weight": "1"}):
            with self.assertRaises(ValueError):
                validate_patch(patch)

    def test_fixed_emitters_reject_live_emission_updates_before_recording_any_changes(self):
        self.config.emitter_reconstruction_output = self.root / "emitter_run"
        self.config.learning_rate_emission = 0.0
        self.session.configure(self.config)
        self.command(1, "tune", parameters={"learning_rate_emission": 0.01, "alpha_loss_weight": 0.5})
        self.assertEqual(self.session.boundary(self.config, 17), {})
        self.assertIn("fixed emitter", self.session.state["command_error"])
        self.assertEqual(self.config.learning_rate_emission, 0.0)
        self.assertEqual(self.config.alpha_loss_weight, 0.1)
        self.assertFalse((self.config.output_dir / "parameter_changes.jsonl").exists())

        patch = {"learning_rate_emission": 0.0, "alpha_loss_weight": 0.5}
        self.command(2, "tune", parameters=patch)
        self.assertEqual(self.session.boundary(self.config, 18), patch)
        self.assertEqual(self.session.state["command_error"], "")
        self.assertEqual(self.config.alpha_loss_weight, 0.5)

    def test_emitter_fit_can_still_tune_emission(self):
        self.config.emitter_reconstruction = True
        self.config.emitter_reconstruction_output = None
        self.command(1, "tune", parameters={"learning_rate_emission": 0.01})
        self.session.boundary(self.config, 17)
        self.assertEqual(self.config.learning_rate_emission, 0.01)

    def test_pause_resume_and_stop_at_boundary(self):
        self.command(1, "pause")
        complete = threading.Event()
        thread = threading.Thread(target=lambda: (self.session.boundary(self.config, 9), complete.set()))
        thread.start()
        deadline = time.monotonic() + 2
        while self.session.state["ack"] != 1 and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertEqual(self.session.state["state"], "paused")
        self.assertFalse(complete.is_set())
        self.command(2, "resume")
        thread.join(2)
        self.assertTrue(complete.is_set())
        self.command(3, "stop")
        self.session.boundary(self.config, 10)
        self.assertTrue(self.session.stop_requested)
        self.session.finish()
        self.assertEqual(json.loads((self.session.directory / "status.json").read_text())["state"], "stopped")

    def test_live_publication_owns_data_and_changes_topology(self):
        def arrays(count):
            return (np.ones((count, 3)), np.tile([1, 0, 0, 0], (count, 1)), np.ones((count, 2)),
                    np.ones((count, 3)), np.ones(count), np.ones(count), np.zeros(count))
        values = arrays(3)
        self.session.publish(7, values)
        values[0][:] = 99
        self.session._thread.join()
        manifest = json.loads((self.session.directory / "live.json").read_text())
        self.assertEqual(manifest["iteration"], 7)
        raw = Path(manifest["pointcloud"]).read_bytes()
        header, payload = raw.split(b"end_header\n", 1)
        self.assertIn(b"binary_little_endian", header)
        self.assertIn(b"property float rot_w", header)
        self.assertIn(b"property float su", header)
        data = np.frombuffer(payload, dtype="<f4").reshape(3, header.count(b"property float "))
        self.assertTrue(np.all(data[:, :3] == 1))
        self.session._last_preview = 0
        self.session.publish(8, arrays(5))
        self.session._thread.join()
        self.assertEqual(json.loads((self.session.directory / "live.json").read_text())["points"], 5)
        self.assertTrue(Path(manifest["pointcloud"]).exists())
        self.assertEqual(list(self.session.directory.glob("*.tmp")), [])

    def test_nonfinite_loss_is_reported(self):
        self.session.progress(12, {"total_loss_value": math.nan}, 5, .1)
        self.session._write_status(force=True)
        self.assertIsNone(json.loads((self.session.directory / "status.json").read_text())["loss"])

    def test_live_diagnostic_metadata_is_frozen_with_model(self):
        values=(np.ones((2,3)),np.tile([1,0,0,0],(2,1)),np.ones((2,2)),
                np.ones((2,3)),np.ones(2),np.zeros(2),np.zeros(2))
        metadata=dict(densification_origin=np.array([1,2]),primitive_age=np.array([17,8]))
        self.session.publish(20,values,metadata=metadata)
        metadata["primitive_age"][:]=0
        self.session._thread.join()
        manifest=json.loads((self.session.directory/"live.json").read_text())
        header,data=Path(manifest["pointcloud"]).read_bytes().split(b"end_header\n",1)
        self.assertIn(b"property float primitive_age",header)
        fields = [line.split()[-1] for line in header.splitlines() if line.startswith(b"property float ")]
        rows = np.frombuffer(data, dtype="<f4").reshape(2, len(fields))
        np.testing.assert_array_equal(rows[:, fields.index(b"densification_origin")], [1, 2])
        np.testing.assert_array_equal(rows[:, fields.index(b"primitive_age")], [17, 8])

    def test_checkpoint_restores_only_changes_that_generated_saved_iteration(self):
        run = self.config.output_dir
        (run / "points").mkdir()
        (run / "points/iter_00100_points.ply").write_text("saved checkpoint")
        atomic_json(run / "run_config.json", dict(optimization_config=dict(
            learning_rate=2, learning_rate_position=.00032, alpha_loss_weight=.1,
            scene_xml=str(self.root / "scene.xml"), dataset_path=str(self.root),
            target_color_space="linear", viewer_session="old session must not be inherited")))
        (run / "parameter_changes.jsonl").write_text(
            json.dumps(dict(iteration=50, parameters=dict(learning_rate_position=1e-9, alpha_loss_weight=.3))) + "\n" +
            json.dumps(dict(iteration=101, parameters=dict(alpha_loss_weight=.9))) + '\n{"interrupted":')
        config = OptimizationConfig(checkpoint=run, iterations=200)
        configure_checkpoint(config, set())
        resolve_learning_rates(config)
        self.assertEqual(config.resume_iteration_offset, 100)
        self.assertEqual(config.alpha_loss_weight, .3)
        self.assertAlmostEqual(config.learning_rate_position, 1e-9)
        self.assertIsNone(config.viewer_session)
        self.assertNotEqual(config.output_dir, run)

    def test_forced_final_publication_bypasses_throttle(self):
        self.session.interval = 60
        arrays = (np.ones((1, 3)), np.array([[1, 0, 0, 0]]), np.ones((1, 2)),
                  np.ones((1, 3)), np.ones(1), np.ones(1), np.zeros(1))
        self.session.publish(1, arrays)
        self.session.publish(2, arrays, force=True)
        self.session._thread.join()
        self.assertEqual(json.loads((self.session.directory / "live.json").read_text())["iteration"], 2)

    def test_workspace_preserves_emitters_without_editing_inputs(self):
        source = self.root / "scene.xml"
        original = '<scene><sensor id="cam"/><shape type="obj" id="light"><string name="filename" value="light.obj"/><emitter type="area"><float name="power" value="1"/></emitter></shape></scene>'
        source.write_text(original)
        (self.root / "light.obj").write_text("v 0 0 0\n")
        bundle = self.root / "workspace.json"
        points = self.root / "edited.ply"
        points.write_text("private working data")
        atomic_json(bundle, dict(source_scene=str(source), pointcloud=str(points), asset_root=str(self.root), entities=[
            dict(name="light", translation=[1, 2, 3], scale=[2, 3, 4], rotation_xyzw=[0, 0, 0, 1],
                 emitter=dict(color=[.2, .4, .8], power=7))]))
        destination = self.root / "seed" / "scene.xml"
        state = materialize_workspace(bundle, destination)
        shape = ET.parse(destination).getroot().find("shape")
        self.assertEqual(shape.find("transform/translate").get("x"), "1")
        self.assertEqual(shape.find("emitter/float").get("value"), "7")
        self.assertEqual(shape.find("string").get("value"), str(self.root / "light.obj"))
        self.assertEqual(state["pointcloud"], str(points))
        self.assertEqual(source.read_text(), original)
        self.assertEqual(points.read_text(), "private working data")


if __name__ == "__main__":
    unittest.main()

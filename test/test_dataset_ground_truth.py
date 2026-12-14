import importlib.util
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))


@unittest.skipUnless(importlib.util.find_spec("imageio"),"requires training image dependencies")
class DatasetGroundTruthTests(unittest.TestCase):
    def test_viewer_launch_preserves_existing_output(self):
        from config import OptimizationConfig,RendererSettingsConfig
        from run_setup import prepare_run
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            (root/"images").mkdir()
            (root/"scene.xml").write_text("<scene/>")
            (root/"points.ply").write_text("points")
            output=root/"run";output.mkdir()
            sentinel=output/"keep.txt";sentinel.write_text("existing result")
            config=OptimizationConfig(dataset_path=root,output_dir=output,
                                      output_dir_is_explicit=True,viewer_session=root/"session")
            with self.assertRaisesRegex(ValueError,"fresh output directory"):
                prepare_run(config,RendererSettingsConfig())
            self.assertEqual(sentinel.read_text(),"existing result")

    def test_local_gt_optional_explicit_override_and_opt_out(self):
        from io_utils import configure_paths_from_dataset_folder
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            (root/"images").mkdir()
            (root/"scene.xml").write_text("<scene/>")
            (root/"points.ply").write_text("points")
            config=SimpleNamespace(dataset_path=root,scene_xml_is_explicit=False,
                                   pointcloud_ply_is_explicit=False,ground_truth=None)
            configure_paths_from_dataset_folder(config)
            self.assertIsNone(config.ground_truth)
            (root/"gt.ply").write_text("ground truth")
            configure_paths_from_dataset_folder(config)
            self.assertEqual(config.ground_truth,root/"gt.ply")
            config.ground_truth=root/"explicit.ply"
            configure_paths_from_dataset_folder(config)
            self.assertEqual(config.ground_truth,root/"explicit.ply")
            config.ground_truth=None;config.auto_dataset_ground_truth=False
            configure_paths_from_dataset_folder(config)
            self.assertIsNone(config.ground_truth)


if __name__=="__main__": unittest.main()

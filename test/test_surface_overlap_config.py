import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from config import RendererSettingsConfig, parse_args


class SurfaceOverlapConfigTest(unittest.TestCase):
    def parse(self, *args):
        with patch.object(sys, "argv", ["train", *args]):
            return parse_args()

    def test_default_and_comparison_mode_are_independent_of_rendering(self):
        default = RendererSettingsConfig().as_dict(self.parse())
        self.assertTrue(default["surface_overlap_normal_distance"])
        self.assertEqual(default["surface_overlap_depth_tolerance"], 0.005)
        changed = RendererSettingsConfig().as_dict(self.parse(
            "--no-surface-overlap-normal-distance",
            "--surface-overlap-depth-tolerance", "0.02",
            "--local-layer-depth-epsilon", "0.001"))
        self.assertFalse(changed["surface_overlap_normal_distance"])
        self.assertEqual(changed["surface_overlap_depth_tolerance"], 0.02)
        self.assertEqual(changed["local_layer_depth_epsilon"], 0.001)
        self.assertEqual(changed["local_layer_depth_mode"], default["local_layer_depth_mode"])

    def test_invalid_tolerances_are_rejected(self):
        for tolerance in ("0", "-1", "1e-6", "nan", "inf"):
            with self.subTest(tolerance=tolerance), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    self.parse("--surface-overlap-depth-tolerance", tolerance)


if __name__ == "__main__":
    unittest.main()

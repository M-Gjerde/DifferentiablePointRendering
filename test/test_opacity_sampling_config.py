from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from config import OptimizationConfig, RendererSettingsConfig


class OpacitySamplingConfigTest(unittest.TestCase):
    def test_training_toggle_and_mixture_reach_native_settings(self):
        config = OptimizationConfig()
        defaults = RendererSettingsConfig().as_dict(config)
        self.assertTrue(defaults["adjoint_opacity_sampling"])
        self.assertEqual(defaults["adjoint_opacity_uniform_mix"],
                         RendererSettingsConfig().adjoint_opacity_uniform_mix)
        for enabled in (False, True):
            for mix in (0.0, 0.2, 1.0):
                settings = RendererSettingsConfig(
                    adjoint_opacity_sampling=enabled, adjoint_opacity_uniform_mix=mix
                ).as_dict(config)
                self.assertIs(settings["adjoint_opacity_sampling"], enabled)
                self.assertEqual(settings["adjoint_opacity_uniform_mix"], mix)
                for key, value in defaults.items():
                    if key not in ("adjoint_opacity_sampling", "adjoint_opacity_uniform_mix"):
                        self.assertEqual(settings[key], value)

    def test_invalid_mixtures_fail_before_renderer_creation(self):
        for mix in (-0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(mix=mix), self.assertRaisesRegex(ValueError, "uniform_mix"):
                RendererSettingsConfig(adjoint_opacity_uniform_mix=mix).as_dict(OptimizationConfig())


if __name__ == "__main__":
    unittest.main()

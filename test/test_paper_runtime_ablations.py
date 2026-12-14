"""Verify pinned paper settings and explicit ablation overrides without training."""
from dataclasses import asdict, fields
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
from config import OptimizationConfig, RendererSettingsConfig
from train_paper_runtime_ablations import pinned_configs
import train_runtime_ablations as runtime


class PaperRuntimeTests(unittest.TestCase):
    def saved(self):
        config = OptimizationConfig()
        config.depth_distort_weight = 0.00025
        config.normal_consistency_weight = 0.002
        config.densification_grad_abs_min = 0.0005
        config.densification_grad_abs_min_final = 0.0005
        config.position_lr_scale_init = 30
        config.learning_rate = 2
        config.learning_rate_position = 0.000123  # Already resolved in saved config.
        values = asdict(config)
        values.pop('adjoint_spp')  # Older paper runs predate this field.
        return json.loads(json.dumps(dict(optimization_config=values,
            renderer_settings=RendererSettingsConfig(adjoint_passes=4).as_dict(config)), default=str))

    def test_all_paper_settings_preserved_except_declared_overrides(self):
        saved = self.saved()
        config, renderer = pinned_configs(saved, '/dataset', '/new', 16, False, 20000)
        changed = {'dataset_path', 'output_dir', 'output_dir_is_explicit', 'scene_xml_is_explicit',
                   'pointcloud_ply_is_explicit', 'iterations', 'adjoint_spp',
                   'share_local_layer_direct_lighting', 'enable_metrics', 'enable_image_preview',
                   'mesh_extraction_interval', 'save_final_mesh', 'ground_truth'}
        for field in fields(OptimizationConfig):
            if field.name not in changed:
                self.assertEqual(str(getattr(config, field.name)),
                                 str(saved['optimization_config'][field.name]), field.name)
        self.assertEqual(config.adjoint_spp, 16)
        self.assertEqual(renderer.adjoint_passes, 16)
        self.assertEqual(config.learning_rate_position, 0.000123)
        self.assertFalse(config.save_final_mesh)
        self.assertEqual(config.mesh_extraction_interval, 0)
        self.assertIsNone(config.ground_truth)

    def test_only_sampling_and_visibility_differ_between_variants(self):
        variants = [pinned_configs(self.saved(), '/dataset', '/output', spp, shared, 20000)
                    for spp, shared in ((16, False), (2, False), (2, True))]
        baseline = asdict(variants[0][0])
        for config, renderer in variants[1:]:
            differences = {k for k, v in asdict(config).items() if baseline[k] != v}
            self.assertLessEqual(differences, {'adjoint_spp', 'share_local_layer_direct_lighting'})
            self.assertEqual(renderer.adjoint_passes, 2)

    def test_resume_rejects_mixing_pinned_and_unpinned_training(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            args = runtime.parse_args([])
            old = dict(scene='plant', spp=16, shared_local_visibility=False, ground_truth=None)
            runtime.write_json_atomic(output / 'summary.json', dict(
                config_sha256=runtime.config_digest(), iterations=args.iterations,
                geometry=dict(samples=args.geometry_samples, seed=args.geometry_seed,
                              scale=args.geometry_scale), runs=[old]))
            with self.assertRaisesRegex(ValueError, 'pinned paper configuration'):
                runtime.restore_completed_runs(output, [dict(old, paper_config_sha256='new')], args)


if __name__ == '__main__':
    unittest.main()

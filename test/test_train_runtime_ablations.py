"""CPU-only orchestration checks; no renderer or real training required."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'python'))
import train_runtime_ablations as runtime
import config


class RuntimeSuiteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for scene in runtime.SCENES:
            dataset = self.root / f'{scene}_pbdr'
            (dataset / 'images').mkdir(parents=True)
            for filename in ('scene.xml', 'points.ply', 'images/view.exr'):
                (dataset / filename).touch()
        self.args = ['--dataset-root', str(self.root), '--output-root', str(self.root / 'out')]

    def fake_train(self, command, **kwargs):
        self.assertIn('--no-save-final-mesh', command)
        run_dir = Path(command[command.index('-o') + 1])
        run_dir.mkdir()
        (run_dir / 'points_final.ply').write_text('ply\nelement vertex 3\nend_header\n')
        self.events.append('train')
        return type('Result', (), {'returncode': 0})()

    def fake_export(self, run):
        self.assertEqual(self.events[:6], ['train'] * 6)
        self.events.append('export')
        mesh = Path(run['mesh'])
        mesh.parent.mkdir()
        mesh.write_text('mesh')

    def test_training_finishes_before_export_and_export_time_is_excluded(self):
        self.events = []
        ticks = iter(range(100))
        with patch.object(runtime.subprocess, 'run', side_effect=self.fake_train), \
             patch.object(runtime, 'export_mesh', side_effect=self.fake_export), \
             patch.object(runtime.time, 'perf_counter', side_effect=lambda: next(ticks)), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runtime.main(self.args), 0)
        summary = json.loads((self.root / 'out/summary.json').read_text())
        self.assertEqual(summary['total_training_seconds'], 6)
        self.assertGreater(summary['suite_wall_seconds'], 12)
        self.assertEqual([(r['scene'], r['spp']) for r in summary['runs']],
                         [('plant', 2), ('workbench', 2), ('plant', 16), ('workbench', 16),
                          ('plant', 2), ('workbench', 2)])
        self.assertTrue(all(r['export_seconds'] == 1 for r in summary['runs']))
        self.assertTrue(all(r['Plant (CD)'] is None and r['Workbench (CD)'] is None
                            for r in summary['table_rows']))

    def test_missing_mesh_fails_suite_without_losing_training_times(self):
        self.events = []
        with patch.object(runtime.subprocess, 'run', side_effect=self.fake_train), \
             patch.object(runtime, 'export_mesh', side_effect=RuntimeError('missing mesh')), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runtime.main(self.args), 1)
        summary = json.loads((self.root / 'out/summary.json').read_text())
        self.assertEqual(len(self.events), 6)
        self.assertTrue(all(r['runtime_seconds'] is not None for r in summary['runs']))
        self.assertTrue(all(r['export_status'] == 'failed' for r in summary['runs']))

    def test_dry_run_and_existing_output_protection(self):
        with patch.object(runtime.subprocess, 'run') as process, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runtime.main(self.args + ['--dry-run']), 0)
            process.assert_not_called()
        self.assertFalse((self.root / 'out').exists())
        (self.root / 'out').mkdir()
        (self.root / 'out/summary.json').touch()
        with self.assertRaises(FileExistsError):
            runtime.main(self.args)
        existing = self.root / 'out/summary.json'
        existing.write_text('preserve me')
        with patch.object(runtime.subprocess, 'run') as process, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runtime.main(self.args + ['--dry-run']), 0)
            process.assert_not_called()
        self.assertEqual(existing.read_text(), 'preserve me')

    def test_overwrite_reruns_suite_and_preserves_unrelated_folders(self):
        output = self.root / 'out'
        output.mkdir()
        (output / 'summary.json').write_text('old summary')
        old_variant = output / 'plant_16spp_shared_visibility'
        old_variant.mkdir()
        (old_variant / 'keep.txt').write_text('old variant')
        self.events = []
        with patch.object(runtime.subprocess, 'run', side_effect=self.fake_train), \
             patch.object(runtime, 'export_mesh', side_effect=self.fake_export), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runtime.main(self.args + ['--overwrite']), 0)
        summary = json.loads((output / 'summary.json').read_text())
        self.assertEqual(len(summary['runs']), 6)
        self.assertEqual((old_variant / 'keep.txt').read_text(), 'old variant')

    def test_shared_visibility_is_isolated_in_commands_outputs_and_table(self):
        _, runs = runtime.build_runs(runtime.parse_args(self.args))
        self.assertEqual(len({r['output_dir'] for r in runs}), 6)
        self.assertEqual(len({r['log'] for r in runs}), 6)
        for index, run in enumerate(runs):
            shared = index >= 4
            self.assertEqual(run['shared_local_visibility'], shared)
            if shared:
                self.assertEqual(run['spp'], 2)
                self.assertEqual(run['command'][run['command'].index('--adjoint-spp') + 1], '2')
            flag = '--share-local-layer-direct-lighting' if shared else '--no-share-local-layer-direct-lighting'
            self.assertIn(flag, run['command'])
            with patch.object(sys, 'argv', ['main.py', flag]):
                self.assertEqual(config.parse_args().share_local_layer_direct_lighting, shared)
            run.update(status='completed', runtime_minutes=index + 1, cd=index + 1)
        rows = runtime.table_rows(runs)
        self.assertEqual([r['Plant (CD)'] for r in rows], [1, 3, 5])
        self.assertEqual([r['Workbench (CD)'] for r in rows], [2, 4, 6])
        self.assertTrue(all('average_cd' not in r and 'cd_scene_count' not in r for r in rows))
        self.assertEqual([r['plant_minutes'] for r in rows], [1, 3, 5])
        self.assertEqual([r['workbench_minutes'] for r in rows], [2, 4, 6])

    def test_training_cli_accepts_spp(self):
        with patch.object(sys, 'argv', ['main.py', '--adjoint-spp', '16']):
            self.assertEqual(config.parse_args().adjoint_spp, 16)
        with patch.object(sys, 'argv', ['main.py', '--adjoint-spp', '0']), \
             contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            config.parse_args()

    def test_resume_adds_ground_truth_without_retraining_or_reexporting(self):
        args = runtime.parse_args(self.args)
        output, runs = runtime.build_runs(args)
        output.mkdir()
        for run in runs:
            directory = Path(run['output_dir'])
            (directory / 'mesh').mkdir(parents=True)
            (directory / 'points_final.ply').write_text('saved points')
            Path(run['mesh']).write_text('saved mesh')
            run.update(status='completed', export_status='completed',
                       runtime_seconds=60, runtime_minutes=1)
        runtime.write_json_atomic(output / 'summary.json', dict(
            runs=runs, iterations=args.iterations, config_sha256=runtime.config_digest(),
            geometry=dict(samples=args.geometry_samples, seed=args.geometry_seed,
                          scale=args.geometry_scale)))
        gt_args = []
        for scene in runtime.SCENES:
            gt = self.root / f'{scene}_gt.ply'
            gt.write_text('reference mesh')
            gt_args.extend([f'--{scene}-gt', str(gt)])

        def evaluate(run, args):
            self.assertEqual(run['ground_truth'], str(self.root / f"{run['scene']}_gt.ply"))
            run['cd'] = 0.25

        with patch.object(runtime.subprocess, 'run') as train, \
             patch.object(runtime, 'export_mesh') as export, \
             patch.object(runtime, 'evaluate_run', side_effect=evaluate) as evaluation, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runtime.main(self.args + ['--resume'] + gt_args), 0)
        train.assert_not_called()
        export.assert_not_called()
        self.assertEqual(evaluation.call_count, 6)
        summary = json.loads((output / 'summary.json').read_text())
        self.assertEqual(summary['total_training_seconds'], 360)
        self.assertEqual([row['Plant (CD)'] for row in summary['table_rows']], [0.25] * 3)
        self.assertEqual([row['Workbench (CD)'] for row in summary['table_rows']], [0.25] * 3)

    def test_resume_only_trains_missing_shared_trials(self):
        args = runtime.parse_args(self.args)
        output, runs = runtime.build_runs(args)
        output.mkdir()
        for index, run in enumerate(runs[:4]):
            directory = Path(run['output_dir'])
            directory.mkdir()
            (directory / 'points_final.ply').write_text('saved points')
            run.update(status='completed', runtime_seconds=60 * (index + 1),
                       runtime_minutes=index + 1)
        # Previous suite used shared lighting at 16 SPP, then was interrupted.
        for run in runs[4:]:
            run['spp'] = 16
        previous = dict(runs=runs, iterations=args.iterations,
                        config_sha256=runtime.config_digest(),
                        geometry=dict(samples=args.geometry_samples, seed=args.geometry_seed,
                                      scale=args.geometry_scale))
        runtime.write_json_atomic(output / 'summary.json', previous)
        self.events = []
        with patch.object(runtime.subprocess, 'run', side_effect=self.fake_train) as train, \
             patch.object(runtime, 'export_mesh') as export, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runtime.main(self.args + ['--resume']), 0)
        self.assertEqual(train.call_count, 2)
        for call in train.call_args_list:
            command = call.args[0]
            self.assertIn('--share-local-layer-direct-lighting', command)
            self.assertEqual(command[command.index('--adjoint-spp') + 1], '2')
        self.assertEqual(export.call_count, 6)
        summary = json.loads((output / 'summary.json').read_text())
        self.assertEqual([r['runtime_minutes'] for r in summary['runs'][:4]], [1, 2, 3, 4])
        for run in summary['runs'][:4]:
            self.assertEqual((Path(run['output_dir']) / 'points_final.ply').read_text(), 'saved points')
        self.assertEqual(len(list(output.glob('summary.before_resume.*.json'))), 1)


if __name__ == '__main__':
    unittest.main()

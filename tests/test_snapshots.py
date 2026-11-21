"""Tests for completed-run snapshots: atomic output directories, the manifest, and result comparison."""
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.provenance import file_sha256
from pipeline.run_cache import RunCache
from pipeline.snapshots import MANIFEST, begin, compare, finish


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = self.root / 'config.yaml'
        self.config.write_text('seed: 1\n')

    def finish(self, work, output, resolved=None):
        return finish(work, output, experiment='tests', configs={'config': self.config},
                      resolved=resolved or {'seed': 1}, seeds={'base': 1},
                      inputs={'dataset': {'path': 'data.parquet', 'sha256': 'abc'}},
                      cache=RunCache(self.root / 'cache', 'off'))

    def test_a_completed_run_is_renamed_into_place_with_a_manifest(self):
        output = self.root / 'results' / 'run'
        work = begin(output)
        self.assertTrue(work.is_dir() and not output.exists())
        self.assertEqual(work.parent, output.parent)                     # same filesystem: rename is atomic
        umask = os.umask(0)
        os.umask(umask)
        self.assertEqual(stat.S_IMODE(work.stat().st_mode), 0o777 & ~umask)
        (work / 'summary.json').write_text('{"recall": 0.5}\n')
        manifest = self.finish(work, output)
        self.assertTrue(output.is_dir() and not work.exists())
        saved = json.loads((output / MANIFEST).read_text())
        self.assertEqual(saved['experiment_key'], manifest['experiment_key'])
        self.assertEqual(saved['files'], {'summary.json': {'sha256': file_sha256(output / 'summary.json'),
                                                           'bytes': (output / 'summary.json').stat().st_size}})
        self.assertEqual(saved['configs']['config']['sha256'], file_sha256(self.config))
        self.assertIn('pipeline/snapshots.py', saved['code']['files'])
        self.assertEqual(saved['cache']['mode'], 'off')
        for field in ('seeds', 'inputs', 'libraries', 'command', 'created_utc', 'resolved_config'):
            self.assertIn(field, saved)

    def test_existing_outputs_are_refused_and_interrupted_runs_leave_no_output(self):
        output = self.root / 'run'
        output.mkdir()
        with self.assertRaises(FileExistsError):
            begin(output)
        other = self.root / 'interrupted'
        work = begin(other)
        (work / 'batches_keep.json').write_text('[]')
        # The run stops here (an exception or a kill) and never calls finish().
        self.assertFalse(other.exists())
        self.assertTrue(work.name.startswith('.interrupted.partial-'))

    def test_the_experiment_key_identifies_configuration_and_inputs(self):
        keys = []
        for name, resolved in (('a', {'seed': 1}), ('b', {'seed': 1}), ('c', {'seed': 2})):
            keys.append(self.finish(begin(self.root / name), self.root / name, resolved)['experiment_key'])
        self.assertEqual(keys[0], keys[1])
        self.assertNotEqual(keys[0], keys[2])

    def test_compare_ignores_timings_cache_and_provenance_but_not_results(self):
        def write(directory, recall, seconds, array, extra=False):
            directory.mkdir()
            summary = {'recall': recall, 'timing': {'training_seconds': seconds}, 'cache': {'mode': 'use'},
                       'provenance': {'code_version': seconds},
                       'updates': [{'after_batch': 3, 'seconds': seconds, 'wall_seconds': seconds}]}
            (directory / 'summary.json').write_text(json.dumps(summary))
            (directory / 'batches_keep.json').write_text(json.dumps([{'confusion_matrix': [[1, 2], [3, 4]]}]))
            np.savez(directory / 'predictions.npz', keep=array)
            (directory / 'report.md').write_text(f'took {seconds} s')
            if extra:
                (directory / MANIFEST).write_text('{}')
                (directory / 'replay_plan.npz').write_bytes(b'')
        write(self.root / 'a', 0.5, 1.0, np.array([0.1, 0.2]))
        write(self.root / 'b', 0.5, 9.0, np.array([0.1, 0.2]), extra=True)
        differences, notes = compare(self.root / 'a', self.root / 'b')
        self.assertEqual(differences, [])
        self.assertEqual(notes, ['replay_plan.npz: only in B'])
        write(self.root / 'c', 0.6, 1.0, np.array([0.1, 0.2 + 1e-12]))
        differences, _ = compare(self.root / 'a', self.root / 'c')
        self.assertEqual(differences, ['predictions.npz:keep: arrays differ', 'summary.json.recall: 0.5 against 0.6'])


if __name__ == '__main__':
    unittest.main()

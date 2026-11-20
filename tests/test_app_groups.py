"""Tests for the shared four-way app groups, using a small sorted Parquet file."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import pandas as pd

from pipeline.app_groups import DEFAULT_PATH, GROUPS, AppGroups, dataset_sha256, split_validation_apps
from pipeline.parquet_replay import sort_parquet
from pipeline.partitioning import FEATURE_COLUMNS

REAL_DATA = Path('data-cleaning/output/flows_sorted.parquet')


def make_sorted_parquet(root):
    apps = [(f'benign-{i}', 0, 'Benign') for i in range(20)]
    apps += [(f'alpha-{i}', 1, 'Alpha') for i in range(10)]
    apps += [(f'bravo-{i}', 1, 'Bravo') for i in range(10)]
    apps += [(f'charlie-{i}', 1, 'Charlie') for i in range(4)]
    rows = []
    for app_no, (app_id, label, family) in enumerate(apps):
        for occurrence in range(3):
            row = {feature: float(app_no * 100 + occurrence + column) for column, feature in enumerate(FEATURE_COLUMNS)}
            row.update(timestamp=pd.Timestamp('2020-01-01') + pd.Timedelta(seconds=occurrence * 100 + app_no),
                       app_id=app_id, category='Adware' if label else 'Benign', family=family,
                       benign_set='' if label else 'Benign2017', is_routine=False, y=label)
            rows.append(row)
    source, dest = root / 'raw.parquet', root / 'sorted.parquet'
    pd.DataFrame(rows).to_parquet(source, index=False, row_group_size=16)
    sort_parquet(source, dest, chunk_rows=32)
    return dest


class AppGroupsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = make_sorted_parquet(self.root)
        self.groups = AppGroups.create(self.data, unseen_families=('Charlie',))

    def test_four_disjoint_groups_cover_every_app(self):
        sets = [self.groups.group(name) for name in GROUPS]
        self.assertTrue(all(sets))
        self.assertEqual(sum(len(s) for s in sets), len(frozenset().union(*sets)))
        self.assertEqual(frozenset().union(*sets), set(self.groups.apps))
        for name in GROUPS:
            self.assertEqual({self.groups.apps[a][1] for a in self.groups.group(name)}, {0, 1}, name)

    def test_unseen_family_only_in_replay(self):
        self.assertIn('Charlie', self.groups.unseen_families)
        for name in ('training', 'validation', 'detector_calibration'):
            self.assertNotIn('Charlie', self.groups.families(name))
        self.assertIn('Charlie', self.groups.families('replay'))

    def test_creation_is_deterministic_and_matches_partitions(self):
        again = AppGroups.create(self.data, unseen_families=('Charlie',))
        self.assertEqual(again.to_json(), self.groups.to_json())
        parts = self.groups.partitions(self.data)
        self.assertEqual(parts.training_apps, self.groups.training)

    def test_save_load_round_trip_and_no_silent_overwrite(self):
        path = self.groups.save(self.root / 'splits' / 'groups.json')
        loaded = AppGroups.load(path)
        self.assertEqual(loaded, self.groups)
        self.assertEqual(loaded.signature(), self.groups.signature())
        with self.assertRaises(FileExistsError):
            self.groups.save(path)
        self.groups.save(path, overwrite=True)

    def test_batches_contain_only_the_requested_group_in_time_order(self):
        for name in GROUPS:
            batches = list(self.groups.batches(self.data, name, batch_size=7))
            apps = set().union(*(set(b.metadata.app_id) for b in batches))
            self.assertEqual(apps, set(self.groups.group(name)))
            self.assertEqual(sum(len(b.labels) for b in batches), self.groups.flow_count(name))
            times = pd.concat([b.metadata.timestamp for b in batches])
            self.assertTrue(times.is_monotonic_increasing)
            self.assertNotIn('y', batches[0].features.columns)
            self.assertNotIn('app_id', batches[0].features.columns)

    def test_rejects_overlap_unseen_leak_and_missing_class(self):
        app = next(iter(self.groups.replay))
        with self.assertRaisesRegex(ValueError, 'both'):
            replace(self.groups, validation=self.groups.validation | {app})
        adware = {a for a in self.groups.validation if self.groups.apps[a][1] == 1}
        with self.assertRaisesRegex(ValueError, 'both benign and adware'):
            replace(self.groups, validation=self.groups.validation - adware,
                    training=self.groups.training | adware)

    def test_unseen_family_in_non_replay_group_is_rejected(self):
        data = self.groups.to_json()
        charlie = next(a for a in data['groups']['replay'] if data['apps'][a][0] == 'Charlie')
        data['groups']['replay'].remove(charlie)
        data['groups']['validation'].append(charlie)
        self.assertTrue(any(data['apps'][a][0] == 'Charlie' for a in data['groups']['replay']))
        with self.assertRaisesRegex(ValueError, 'only in replay'):
            AppGroups.from_json(data)

    def test_dataset_and_model_checks(self):
        self.groups.check_dataset(self.data)
        other = self.root / 'other.parquet'
        other.write_bytes(self.data.read_bytes() + b'x')
        with self.assertRaisesRegex(ValueError, 'does not match'):
            self.groups.check_dataset(other)

        class Model:
            app_partition_signature = self.groups.signature()
        self.groups.check_model(Model())
        Model.app_partition_signature = {**Model.app_partition_signature, 'training_apps_sha256': 'x'}
        with self.assertRaises(ValueError):
            self.groups.check_model(Model())
        self.assertEqual(self.groups.dataset_sha256, dataset_sha256(self.data))

    def test_legacy_assignment_layout(self):
        legacy = self.groups.assignments()
        self.assertEqual(set(legacy['train_apps']), self.groups.training)
        self.assertEqual(set(legacy['detector_calibration_apps']), self.groups.detector_calibration)
        self.assertEqual(legacy['unseen_families'], ['Charlie'])

    def test_unknown_format_version_rejected(self):
        data = self.groups.to_json()
        data['format_version'] = 99
        with self.assertRaisesRegex(ValueError, 'format'):
            AppGroups.from_json(data)

    def test_split_validation_apps_needs_two_apps_per_class(self):
        with self.assertRaises(ValueError):
            split_validation_apps({'b1': 0, 'b2': 0, 'a1': 1})


class CommittedAppGroupsTest(unittest.TestCase):
    """The committed groups file is valid and, when the local dataset exists, still reproducible."""

    def test_committed_file_is_valid(self):
        groups = AppGroups.load(DEFAULT_PATH)
        self.assertEqual([len(groups.group(n)) for n in GROUPS], [579, 121, 122, 982])
        self.assertEqual(sorted(groups.unseen_families), ['Selfmite'])
        stored = json.loads(DEFAULT_PATH.read_text())['summary']
        self.assertEqual(stored, groups.summary())

    @unittest.skipUnless(REAL_DATA.exists(), 'local cleaned dataset not available')
    def test_committed_file_matches_local_dataset(self):
        groups = AppGroups.load(DEFAULT_PATH).check_dataset(REAL_DATA)
        recreated = AppGroups.create(REAL_DATA, **{k: v for k, v in groups.settings.items()
                                                   if k != 'requested_unseen_families'},
                                     unseen_families=groups.settings['requested_unseen_families'])
        self.assertEqual(recreated.to_json(), groups.to_json())


if __name__ == '__main__':
    unittest.main()

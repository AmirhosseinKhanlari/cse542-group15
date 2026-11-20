"""Tests for the shared app groups, using a small sorted Parquet file and hand-built groups."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import pandas as pd

from pipeline.app_groups import (ALL_GROUPS, DEFAULT_PATH, GROUPS, AppGroups, dataset_sha256, package_id,
                                 split_validation_apps)
from pipeline.parquet_replay import sort_parquet
from pipeline.partitioning import FEATURE_COLUMNS

REAL_DATA = Path('data-cleaning/output/flows_sorted.parquet')
V2_PATH = DEFAULT_PATH.parent / 'app_groups_v2.json'
V3_PATH = DEFAULT_PATH.parent / 'app_groups_v3.json'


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


def small_groups():
    """Hand-built groups: replay has 12 benign, 6 Alpha (known) and 4 Zeta (unseen) apps."""
    apps = {f'b{i}': ('Benign', 0, 10) for i in range(20)}
    apps.update({f'A{i}': ('Alpha', 1, 10) for i in range(10)})
    apps.update({f'Z{i}': ('Zeta', 1, 10) for i in range(4)})
    replay = {f'b{i}' for i in range(8, 20)} | {f'A{i}' for i in range(4, 10)} | {f'Z{i}' for i in range(4)}
    return AppGroups({'b0', 'b1', 'b2', 'b3', 'A0', 'A1'}, {'b4', 'b5', 'A2'}, {'b6', 'b7', 'A3'}, replay, apps,
                     {'partition_seed': 42}, 'hash')


class FinalTestGroupTest(unittest.TestCase):
    def setUp(self):
        self.v1 = small_groups()
        self.v2 = self.v1.with_final_test(seed=1)

    def test_training_and_validation_unchanged_and_replay_split_three_ways(self):
        v1, v2 = self.v1, self.v2
        self.assertEqual((v2.training, v2.validation), (v1.training, v1.validation))
        self.assertEqual(v2.signature(), v1.signature())
        moved = v2.detector_calibration - v1.detector_calibration
        self.assertEqual(moved | v2.replay | v2.final_test, v1.replay)
        count = lambda apps, prefix: sum(a.startswith(prefix) for a in apps)
        self.assertEqual([count(moved, 'b'), count(v2.final_test, 'b'), count(v2.replay, 'b')], [4, 4, 4])
        self.assertEqual([count(moved, 'A'), count(v2.final_test, 'A'), count(v2.replay, 'A')], [2, 2, 2])
        self.assertEqual([count(moved, 'Z'), count(v2.final_test, 'Z'), count(v2.replay, 'Z')], [0, 2, 2])
        self.assertEqual(v2.unseen_families, {'Zeta'})

    def test_save_load_and_v1_format_is_unchanged(self):
        self.assertEqual(self.v1.to_json()['format_version'], 1)
        self.assertNotIn('final_test', self.v1.to_json()['groups'])
        self.assertNotIn('final_test', self.v1.summary())
        data = self.v2.to_json()
        self.assertEqual(data['format_version'], 2)
        self.assertEqual(AppGroups.from_json(data), self.v2)
        self.assertEqual(data['settings']['final_test']['seed'], 1)
        self.assertEqual(self.v1.with_final_test(seed=1).to_json(), data)    # deterministic

    def test_rejects_bad_final_test_groups(self):
        with self.assertRaisesRegex(ValueError, 'already'):
            self.v2.with_final_test()
        with self.assertRaisesRegex(ValueError, 'empty|no final test'):
            self.v1.final_test_batches('unused.parquet')
        zeta = next(a for a in self.v2.final_test if a.startswith('Z'))
        with self.assertRaisesRegex(ValueError, 'only in replay or final_test'):
            replace(self.v2, final_test=self.v2.final_test - {zeta},
                    detector_calibration=self.v2.detector_calibration | {zeta})
        with self.assertRaisesRegex(ValueError, 'both'):
            replace(self.v2, final_test=self.v2.final_test | {next(iter(self.v2.replay))})
        tiny = replace(self.v1, replay=self.v1.replay - {'A4', 'A5', 'A6', 'A7'},
                       training=self.v1.training | {'A4', 'A5', 'A6', 'A7'})
        with self.assertRaisesRegex(ValueError, 'too few'):
            tiny.with_final_test()

    def test_check_partitions_counts_final_test(self):
        class Parts:
            training_apps = self.v2.training
            replay_apps = self.v1.validation | self.v1.detector_calibration | self.v1.replay
        self.v2.check_partitions(Parts())

    def test_final_test_needs_explicit_confirmation(self):
        with self.assertRaisesRegex(ValueError, 'final_evaluation=True'):
            self.v2.final_test_batches('unused.parquet')


def package_groups():
    """Hand-built capture-level groups in which several packages span groups."""
    def benign(*ids):
        return {i: ('Benign', 0, 10) for i in ids}
    def adware(family, *ids):
        return {i: (family, 1, 10) for i in ids}
    training = ['t-be-com.train', 't-be-com.shared_train', 't-ad-alpha-h1', 't-ad-alpha-h2']
    validation = ['v-be-com.val', 'v-be-com.shared_val', 'v-ad-alpha-h3']
    calibration = ['c-be-com.cal', 'c2-be-com.shared_cal_replay', 'c-ad-alpha-h4', 'c3-be-com.shared_train']
    replay = ['r-be-com.rep', 'r2-be-com.shared_cal_replay', 'r-ad-alpha-h5', 'r-ad-zeta-z1',
              'r-be-com.shared_rep_final', 'r-be-com.shared_val']
    final = ['f-be-com.fin', 'f2-be-com.shared_rep_final', 'f-ad-alpha-h6', 'f-ad-zeta-z2', 'f3-be-com.shared_train']
    apps = {}
    for ids in (training, validation, calibration, replay, final):
        apps.update(benign(*[i for i in ids if '-be-' in i]))
        apps.update(adware('Alpha', *[i for i in ids if '-ad-alpha-' in i]))
        apps.update(adware('Zeta', *[i for i in ids if '-ad-zeta-' in i]))
    return AppGroups(training, validation, calibration, replay, apps, {}, 'hash', final_test=final)


class PackageIdentityTest(unittest.TestCase):
    def setUp(self):
        self.capture = package_groups()
        self.package = self.capture.package_disjoint()

    def test_package_id(self):
        self.assertEqual(package_id('07_05_2017-be-2016-com.antivirus'), 'com.antivirus')
        self.assertEqual(package_id('08_07_2017-be-2015-OK-1-com.modiface.hairstyles'), 'com.modiface.hairstyles')
        self.assertEqual(package_id('06_14_2017-ad-dowgin-gdata-41172f215cdf0086a58d6fd023b3bc3b'),
                         '41172f215cdf0086a58d6fd023b3bc3b')

    def test_capture_groups_report_shared_packages(self):
        shared = self.capture.package_overlap()
        self.assertIn('com.shared_train', shared[('training', 'final_test')])
        self.assertIn('com.shared_cal_replay', shared[('detector_calibration', 'replay')])
        self.assertEqual(self.capture.identity('c-be-com.cal'), 'c-be-com.cal')

    def test_package_disjoint_excludes_and_consolidates_without_touching_training(self):
        g = self.package
        self.assertEqual((g.training, g.validation), (self.capture.training, self.capture.validation))
        self.assertEqual(g.excluded, {'c3-be-com.shared_train', 'r-be-com.shared_val', 'f3-be-com.shared_train'})
        self.assertIn('r2-be-com.shared_cal_replay', g.detector_calibration)         # moved to calibration
        self.assertIn('f2-be-com.shared_rep_final', g.replay)                        # moved out of final test
        self.assertEqual(g.final_test, {'f-be-com.fin', 'f-ad-alpha-h6', 'f-ad-zeta-z2'})
        self.assertEqual(g.package_overlap(evaluation_only=True), {})
        self.assertEqual(g.identity('c-be-com.cal'), 'com.cal')
        self.assertEqual(g.summary()['identity_unit'], 'package')
        self.assertEqual(AppGroups.from_json(g.to_json()), g)
        with self.assertRaisesRegex(ValueError, 'already'):
            g.package_disjoint()
        with self.assertRaisesRegex(ValueError, 'not used'):
            g.batches('unused.parquet', 'excluded')

    def test_package_identity_rejects_shared_packages(self):
        with self.assertRaisesRegex(ValueError, 'packages are shared'):
            replace(self.package, replay=self.package.replay | {'c3-be-com.shared_train'},
                    excluded=self.package.excluded - {'c3-be-com.shared_train'})

    def test_family_checks(self):
        apps = dict(self.capture.apps, **{'c-ad-beta-b1': ('Beta', 1, 10)})
        with self.assertRaisesRegex(ValueError, 'absent from training'):
            AppGroups(self.capture.training, self.capture.validation,
                      self.capture.detector_calibration | {'c-ad-beta-b1'}, self.capture.replay, apps, {}, 'hash',
                      final_test=self.capture.final_test)
        with self.assertRaisesRegex(ValueError, 'held-out families'):
            replace(self.capture, settings={'requested_unseen_families': ['Alpha']})


class CommittedAppGroupsTest(unittest.TestCase):
    """The committed groups file is valid and, when the local dataset exists, still reproducible."""

    def test_committed_file_is_valid(self):
        groups = AppGroups.load(DEFAULT_PATH)
        self.assertEqual([len(groups.group(n)) for n in GROUPS], [579, 121, 122, 982])
        self.assertEqual(sorted(groups.unseen_families), ['Selfmite'])
        stored = json.loads(DEFAULT_PATH.read_text())['summary']
        self.assertEqual(stored, groups.summary())

    def test_committed_v2_file_is_derived_from_v1(self):
        v1 = AppGroups.load(DEFAULT_PATH)
        v2 = AppGroups.load(V2_PATH)
        self.assertEqual([len(v2.group(n)) for n in v2.present_groups], [579, 121, 448, 328, 328])
        self.assertFalse(v2.excluded)
        self.assertEqual((v2.training, v2.validation), (v1.training, v1.validation))
        self.assertEqual(v2.signature(), v1.signature())
        self.assertEqual(sorted(v2.unseen_families), ['Selfmite'])
        self.assertEqual(v2.families('detector_calibration'), v1.families('training'))
        self.assertEqual(v1.with_final_test(**{k: v for k, v in v2.settings['final_test'].items()
                                               if k != 'source_groups_sha256'}).to_json(), v2.to_json())

    def test_committed_v3_file_is_package_disjoint_and_derived_from_v2(self):
        v1, v2, v3 = AppGroups.load(DEFAULT_PATH), AppGroups.load(V2_PATH), AppGroups.load(V3_PATH)
        self.assertEqual(v3.identity_unit, 'package')
        self.assertEqual([len(v3.group(n)) for n in ALL_GROUPS], [579, 121, 450, 320, 310, 24])
        self.assertEqual((v3.training, v3.validation), (v1.training, v1.validation))
        self.assertEqual(v3.signature(), v1.signature())
        self.assertEqual(v3.package_overlap(evaluation_only=True), {})
        self.assertEqual(set(v3.package_overlap()), {('training', 'validation')})   # historical, documented
        self.assertTrue(v3.final_test <= v2.final_test)                             # the reserve only shrank
        self.assertEqual({v3.apps[a][1] for a in v3.excluded}, {0})
        self.assertEqual(sorted(v3.unseen_families), ['Selfmite'])
        self.assertEqual(v2.package_disjoint().to_json(), v3.to_json())
        self.assertEqual(len(set().union(*v2.package_overlap().values())), 42)

    @unittest.skipUnless(REAL_DATA.exists(), 'local cleaned dataset not available')
    def test_committed_file_matches_local_dataset(self):
        groups = AppGroups.load(DEFAULT_PATH).check_dataset(REAL_DATA)
        recreated = AppGroups.create(REAL_DATA, **{k: v for k, v in groups.settings.items()
                                                   if k != 'requested_unseen_families'},
                                     unseen_families=groups.settings['requested_unseen_families'])
        self.assertEqual(recreated.to_json(), groups.to_json())


if __name__ == '__main__':
    unittest.main()

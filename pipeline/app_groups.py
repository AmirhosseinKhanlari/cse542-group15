"""The app groups used by the real-data experiments, in one place.

Every app belongs to exactly one group:

- training: the classifier learns from these apps.
- validation: used to choose the model and decision threshold.
- detector_calibration: new-but-normal apps (known families only) used to
  set the drift detector's thresholds.
- replay: apps for day-to-day experiments; may contain adware families absent
  from training (unseen families).
- final_test (optional): apps reserved for the final evaluation only; may
  contain unseen families. Reading it needs an explicit opt-in (see
  `pipeline.reserve`).
- excluded (optional): captures removed from evaluation because their package
  also appears in training or validation. Never read by experiments.

"App" here means one capture (one recording file, `app_id`). Several captures
can record the same Android package (benign) or the same APK hash (adware);
`package_id` extracts that identity. With `identity_unit: package` (v3), the
detector calibration, replay and final test groups share no package with any
other group, so "new app" means a package the model and detector never saw.

`AppGroups.create` builds the first four groups from the sorted Parquet file
in three deterministic steps (see `create`). `with_final_test` then moves
replay apps into detector calibration and final test, and `package_disjoint`
makes the evaluation groups package-disjoint; neither touches training, so
existing models stay valid. `save` writes a small JSON file kept in Git, and
`load` reads and checks it. Experiments get rows with `batches(data, group)`.

Group membership, family and label are evaluation metadata. They select
rows; they are never model features.
"""
import argparse
import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from .app_partitioning import AppDisjointPartitions, app_batches

GROUPS = ('training', 'validation', 'detector_calibration', 'replay')   # always present and nonempty
OPTIONAL_GROUPS = ('final_test', 'excluded')                            # may be empty
ALL_GROUPS = (*GROUPS, *OPTIONAL_GROUPS)
UNSEEN_ALLOWED = ('replay', 'final_test', 'excluded')
EVALUATION_GROUPS = ('detector_calibration', 'replay', 'final_test')    # package-disjoint in v3
IDENTITY_UNITS = ('capture', 'package')
FORMAT_VERSION = 2          # version 1 files have no optional groups; both are read


def package_id(app_id):
    """Package (benign) or APK hash (adware) recorded by a capture.

    Capture IDs look like `07_05_2017-be-2016-com.antivirus` or
    `06_14_2017-ad-dowgin-gdata-41172f...`: date, collection prefixes, then the
    package name or APK hash. Package names cannot contain '-', so the identity
    is the last '-'-separated part.
    """
    return str(app_id).rsplit('-', 1)[-1]
DEFAULT_PATH = Path(__file__).resolve().parent.parent / 'splits' / 'app_groups.json'
DEFAULT_SETTINGS = {'partition_seed': 42, 'train_fraction': 0.3, 'requested_unseen_families': [],
                    'held_out_fraction': 0.2, 'held_out_seed': 42, 'validation_seed': 20261103}


def dataset_sha256(path):
    """SHA-256 of the dataset file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def apps_sha256(apps):
    """Order-independent hash of app IDs, matching the model signature format."""
    data = json.dumps(sorted(apps), ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def reserve_held_out_apps(replay_apps, app_info, known_families, *, fraction=0.2, seed=42):
    """Take about `fraction` of the apps of each (label, family) out of replay.

    Only benign apps and adware apps of known families are eligible, so unseen
    families stay entirely in replay. Each (label, family) keeps at least one
    app on both sides. Returns the reserved app IDs.
    """
    by_kind = defaultdict(list)
    for app in sorted(replay_apps):
        family, label = app_info[app][:2]
        if label == 0 or family in known_families:
            by_kind[(label, family)].append(app)
    rng = random.Random(seed)
    reserved = set()
    for kind in sorted(by_kind):
        apps = by_kind[kind]
        if len(apps) < 2:
            raise ValueError(f'cannot keep held-out and replay apps for {kind}')
        rng.shuffle(apps)
        reserved.update(apps[:max(1, min(len(apps) - 1, round(fraction * len(apps))))])
    return reserved


def split_validation_apps(app_labels, seed=20261103):
    """Split held-out apps by class into validation and detector calibration apps."""
    rng = random.Random(seed)
    validation, detector_calibration = set(), set()
    for label in (0, 1):
        apps = sorted(app for app, y in app_labels.items() if y == label)
        if len(apps) < 2:
            raise ValueError(f'need at least two held-out apps for class {label}')
        rng.shuffle(apps)
        n = max(1, min(len(apps) - 1, len(apps) // 2))
        validation.update(apps[:n])
        detector_calibration.update(apps[n:])
    return validation, detector_calibration


@dataclass(frozen=True)
class AppGroups:
    training: frozenset
    validation: frozenset
    detector_calibration: frozenset
    replay: frozenset
    apps: dict = field(repr=False)  # app_id -> (family, label, flow count)
    settings: dict = field(default_factory=dict)
    dataset_sha256: str | None = None
    final_test: frozenset = frozenset()
    excluded: frozenset = frozenset()

    def __post_init__(self):
        for name in ALL_GROUPS:
            object.__setattr__(self, name, frozenset(getattr(self, name)))
        self.check()

    @property
    def present_groups(self):
        """Group names in use: the four core groups, plus optional groups that are not empty."""
        return (*GROUPS, *(name for name in OPTIONAL_GROUPS if getattr(self, name)))

    @property
    def identity_unit(self):
        return self.settings.get('identity_unit', 'capture')

    def identity(self, app):
        """Identity used to keep apps apart: the capture itself, or its package (v3)."""
        return package_id(app) if self.identity_unit == 'package' else app

    # ----- creation ---------------------------------------------------------

    @classmethod
    def create(cls, data, *, partition_seed=42, train_fraction=0.3, unseen_families=(),
               held_out_fraction=0.2, held_out_seed=42, validation_seed=20261103, parts=None):
        """Build the four groups from the sorted Parquet file.

        1. `AppDisjointPartitions` splits whole apps into training apps and
           the rest (stratified by class, ~`train_fraction` of flows).
        2. About `held_out_fraction` of the remaining benign and known-family
           adware apps are taken out of replay.
        3. Those held-out apps are split by class in half: validation apps and
           detector calibration apps.

        With the defaults this reproduces the 579 / 121 / 122 / 982 split
        used by the 2026-11-03/04 experiments.
        """
        if parts is None:
            parts = AppDisjointPartitions(data, seed=partition_seed, unseen_families=unseen_families,
                                          train_fraction=train_fraction)
        apps = {str(app): (str(family), int(label), int(count))
                for app, (family, label, count) in parts.apps.items()}
        known = set(parts.summary['training']['adware_families'])
        held_out = reserve_held_out_apps(parts.replay_apps, apps, known,
                                         fraction=held_out_fraction, seed=held_out_seed)
        validation, detector_calibration = split_validation_apps(
            {app: apps[app][1] for app in held_out}, seed=validation_seed)
        settings = {'partition_seed': partition_seed, 'train_fraction': train_fraction,
                    'requested_unseen_families': sorted(unseen_families),
                    'held_out_fraction': held_out_fraction, 'held_out_seed': held_out_seed,
                    'validation_seed': validation_seed}
        return cls(parts.training_apps, validation, detector_calibration, parts.replay_apps - held_out,
                   apps, settings, dataset_sha256(data))

    def with_final_test(self, *, calibration_fraction=1 / 3, final_fraction=1 / 3, unseen_final_fraction=0.5,
                        seed=20261120):
        """New groups with replay apps moved into detector calibration and a final test group.

        Training and validation are unchanged, so models trained on these
        training apps remain valid. Replay apps are split per (label, family):
        about `calibration_fraction` join detector calibration, about
        `final_fraction` form the final test, and the rest stay in replay; each
        part gets at least one app. Unseen-family apps never join calibration:
        about `unseen_final_fraction` of them go to the final test, the rest
        stay in replay.
        """
        if self.final_test:
            raise ValueError('these groups already have a final test group')
        unseen = self.unseen_families
        by_kind = defaultdict(list)
        for app in sorted(self.replay):
            family, label = self.apps[app][:2]
            by_kind[(label, family)].append(app)
        rng = random.Random(seed)
        to_calibration, to_final = set(), set()
        for kind in sorted(by_kind):
            apps = by_kind[kind]
            rng.shuffle(apps)
            label, family = kind
            if label == 1 and family in unseen:
                n_final = round(unseen_final_fraction * len(apps))
                if not 1 <= n_final < len(apps):
                    raise ValueError(f'cannot keep unseen family {family} in both replay and final test')
                to_final.update(apps[:n_final])
                continue
            n_cal = max(1, round(calibration_fraction * len(apps)))
            n_final = max(1, round(final_fraction * len(apps)))
            if n_cal + n_final >= len(apps):
                raise ValueError(f'too few replay apps to split {kind} three ways ({len(apps)})')
            to_calibration.update(apps[:n_cal])
            to_final.update(apps[n_cal:n_cal + n_final])
        settings = {**self.settings, 'final_test': {
            'calibration_fraction': calibration_fraction, 'final_fraction': final_fraction,
            'unseen_final_fraction': unseen_final_fraction, 'seed': seed,
            'source_groups_sha256': hashlib.sha256(
                json.dumps(self.to_json(), sort_keys=True).encode()).hexdigest()}}
        return AppGroups(self.training, self.validation, self.detector_calibration | to_calibration,
                         self.replay - to_calibration - to_final, self.apps, settings, self.dataset_sha256,
                         final_test=to_final)

    def package_disjoint(self, precedence=EVALUATION_GROUPS):
        """New groups whose evaluation groups share no package with any other group.

        Training and validation are unchanged, so models trained on these
        training captures remain valid. In detector calibration, replay and
        final test:
        - captures whose package also appears in training or validation move
          to `excluded` (never used);
        - a package spread over several of these groups moves entirely to the
          first of them in `precedence`. With the default order, the final
          test only ever loses captures, never gains them.
        """
        if self.excluded:
            raise ValueError('these groups already have excluded captures')
        held = {package_id(a) for a in self.training | self.validation}
        spread = defaultdict(set)
        for name in EVALUATION_GROUPS:
            for app in self.group(name):
                spread[package_id(app)].add(name)
        new = {name: set(self.group(name)) for name in EVALUATION_GROUPS}
        excluded = set()
        for name in EVALUATION_GROUPS:
            for app in self.group(name):
                package = package_id(app)
                if package in held:
                    new[name].discard(app)
                    excluded.add(app)
                    continue
                target = next(group for group in precedence if group in spread[package])
                if target != name:
                    new[name].discard(app)
                    new[target].add(app)
        settings = {**self.settings, 'identity_unit': 'package', 'package_disjoint': {
            'precedence': list(precedence),
            'source_groups_sha256': hashlib.sha256(
                json.dumps(self.to_json(), sort_keys=True).encode()).hexdigest()}}
        return AppGroups(self.training, self.validation, new['detector_calibration'], new['replay'], self.apps,
                         settings, self.dataset_sha256, final_test=new['final_test'], excluded=excluded)

    # ----- persistence ------------------------------------------------------

    def to_json(self):
        return {'format_version': 2 if self.final_test or self.excluded else 1,
                'dataset_sha256': self.dataset_sha256,
                'settings': self.settings,
                'summary': self.summary(),
                'groups': {name: sorted(getattr(self, name)) for name in self.present_groups},
                'apps': {app: list(info) for app, info in sorted(self.apps.items())}}

    def save(self, path=DEFAULT_PATH, *, overwrite=False):
        path = Path(path)
        if path.exists() and not overwrite:
            raise FileExistsError(f'{path} exists; pass overwrite=True to replace it')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=1, ensure_ascii=False) + '\n')
        return path

    @classmethod
    def from_json(cls, data):
        if data.get('format_version') not in (1, FORMAT_VERSION):
            raise ValueError(f"unsupported app group format: {data.get('format_version')!r}")
        groups = data['groups']
        apps = {app: (str(info[0]), int(info[1]), int(info[2])) for app, info in data['apps'].items()}
        return cls(*(groups[name] for name in GROUPS), apps, data.get('settings', {}),
                   data.get('dataset_sha256'), final_test=groups.get('final_test', ()),
                   excluded=groups.get('excluded', ()))

    @classmethod
    def load(cls, path=DEFAULT_PATH):
        return cls.from_json(json.loads(Path(path).read_text()))

    # ----- checks -----------------------------------------------------------

    def check(self):
        """Raise ValueError unless the groups form a valid, leak-free split."""
        sets = [getattr(self, name) for name in ALL_GROUPS]
        for i, name in enumerate(ALL_GROUPS):
            if not sets[i] and name in GROUPS:
                raise ValueError(f'{name} group is empty')
            for other, other_set in zip(ALL_GROUPS[i + 1:], sets[i + 1:]):
                both = sets[i] & other_set
                if both:
                    raise ValueError(f'{len(both)} apps are in both {name} and {other}, e.g. {sorted(both)[0]}')
        grouped = frozenset().union(*sets)
        if grouped != set(self.apps):
            raise ValueError('every app must be in exactly one group')
        for name in self.present_groups:
            if name == 'excluded':
                continue
            labels = {self.apps[app][1] for app in getattr(self, name)}
            if labels != {0, 1}:
                raise ValueError(f'{name} group must contain both benign and adware apps')
        known = self.families('training')
        for name in ALL_GROUPS:
            if name in UNSEEN_ALLOWED or name == 'training':
                continue
            # Validation and detector calibration may only hold families the model was trained on.
            # (Checked directly, so a family placed entirely outside replay cannot slip through.)
            outside = self.families(name) - known
            if outside:
                raise ValueError(f'adware families {sorted(outside)} are absent from training, so they may '
                                 f'appear only in replay or final_test, found in {name}')
        requested = set(self.settings.get('requested_unseen_families', ()))
        for name in ('training', 'validation', 'detector_calibration'):
            leaked = self.families(name) & requested
            if leaked:
                raise ValueError(f'held-out families {sorted(leaked)} found in {name}')
        if self.identity_unit not in IDENTITY_UNITS:
            raise ValueError(f'identity_unit must be one of {IDENTITY_UNITS}, got {self.identity_unit!r}')
        if self.identity_unit == 'package':
            shared = self.package_overlap(evaluation_only=True)
            if shared:
                (left, right), packages = next(iter(shared.items()))
                raise ValueError(f'{sum(map(len, shared.values()))} packages are shared between an evaluation '
                                 f'group and another group, e.g. {packages[0]} in {left} and {right}')
        return self

    def package_overlap(self, evaluation_only=False):
        """{(group, group): sorted packages present in both}, over groups in use (excluded ignored).

        With evaluation_only, only pairs involving detector calibration, replay or
        final test are reported (training and validation may share packages).
        """
        names = [name for name in self.present_groups if name != 'excluded']
        packages = {name: {package_id(a) for a in self.group(name)} for name in names}
        out = {}
        for i, left in enumerate(names):
            for right in names[i + 1:]:
                if evaluation_only and left not in EVALUATION_GROUPS and right not in EVALUATION_GROUPS:
                    continue
                both = packages[left] & packages[right]
                if both:
                    out[(left, right)] = sorted(both)
        return out

    def check_dataset(self, data):
        """Raise ValueError if `data` is not the file these groups were built from."""
        if self.dataset_sha256 is None:
            raise ValueError('app groups do not record a dataset hash')
        actual = dataset_sha256(data)
        if actual != self.dataset_sha256:
            raise ValueError(f'dataset {data} does not match the app groups (sha256 {actual[:12]}…, '
                             f'expected {self.dataset_sha256[:12]}…)')
        return self

    def partitions(self, data):
        """Rebuild the training/remainder `AppDisjointPartitions` from the saved settings and check it."""
        parts = AppDisjointPartitions(data, seed=self.settings.get('partition_seed', 42),
                                      unseen_families=self.settings.get('requested_unseen_families', ()),
                                      train_fraction=self.settings.get('train_fraction', 0.3))
        return self.check_partitions(parts) and parts

    def check_partitions(self, parts):
        """Raise ValueError unless `parts` has the same training apps and remainder."""
        rest = self.validation | self.detector_calibration | self.replay | self.final_test | self.excluded
        if self.training != parts.training_apps or rest != parts.replay_apps:
            raise ValueError('app groups do not match the app-disjoint partition')
        return self

    def check_model(self, model):
        """Raise ValueError unless `model` was trained on exactly these training apps."""
        expected = self.signature()
        actual = getattr(model, 'app_partition_signature', None)
        if actual != expected:
            raise ValueError('model was not trained on this dataset and these training apps')
        return self

    # ----- queries ----------------------------------------------------------

    @property
    def known_families(self):
        return self.families('training')

    @property
    def unseen_families(self):
        return frozenset((self.families('replay') | self.families('final_test')) - self.families('training'))

    def group(self, name):
        if name not in ALL_GROUPS:
            raise ValueError(f'unknown group {name!r}; expected one of {ALL_GROUPS}')
        return getattr(self, name)

    def families(self, name):
        """Adware families present in a group."""
        return {self.apps[app][0] for app in self.group(name) if self.apps[app][1] == 1}

    def flow_count(self, name, label=None):
        return sum(count for app in self.group(name) for _, y, count in [self.apps[app]]
                   if label is None or y == label)

    def signature(self):
        """Model signature for these training apps, as stored by `BaselineClassifier`."""
        return {'dataset_sha256': self.dataset_sha256, 'training_apps_sha256': apps_sha256(self.training)}

    def summary(self):
        out = {}
        for name in self.present_groups:
            out[name] = {'apps': len(self.group(name)), 'flows': self.flow_count(name),
                         'benign_flows': self.flow_count(name, 0), 'adware_flows': self.flow_count(name, 1),
                         'adware_families': sorted(self.families(name))}
        out['unseen_families'] = sorted(self.unseen_families)
        if self.identity_unit != 'capture':
            out['identity_unit'] = self.identity_unit
        return out

    def assignments(self):
        """The legacy `app_assignments.json` layout written by earlier experiments."""
        return {'train_apps': sorted(self.training), 'validation_apps': sorted(self.validation),
                'detector_calibration_apps': sorted(self.detector_calibration),
                'replay_apps': sorted(self.replay),
                'validation_app_families': sorted(self.families('validation')),
                'detector_calibration_app_families': sorted(self.families('detector_calibration')),
                'unseen_families': sorted(self.unseen_families),
                'validation_split_seed': self.settings.get('validation_seed')}

    # ----- rows -------------------------------------------------------------

    def batches(self, data, name, batch_size=10000, *, allow_reserved=False):
        """Chronological batches of flows from one group.

        Excluded captures are never read. Reserved final-test captures raise
        `ReservedDataError` unless `allow_reserved` (see `pipeline.reserve`).
        """
        if name == 'excluded':
            raise ValueError('excluded captures are not used by experiments')
        return app_batches(data, self.group(name), batch_size, allow_reserved=allow_reserved)

    def training_batches(self, data, batch_size=10000):
        return self.batches(data, 'training', batch_size)

    def validation_batches(self, data, batch_size=10000):
        return self.batches(data, 'validation', batch_size)

    def detector_calibration_batches(self, data, batch_size=10000):
        return self.batches(data, 'detector_calibration', batch_size)

    def replay_batches(self, data, batch_size=10000):
        return self.batches(data, 'replay', batch_size)

    def final_test_batches(self, data, batch_size=10000, *, final_evaluation=False):
        """Final-test flows, for the final evaluation only. Pass final_evaluation=True to confirm."""
        if not self.final_test:
            raise ValueError('these app groups have no final test group')
        if not final_evaluation:
            raise ValueError('the final test group is reserved; pass final_evaluation=True only for the '
                             'final, frozen evaluation')
        return self.batches(data, 'final_test', batch_size, allow_reserved=True)


def main():
    parser = argparse.ArgumentParser(description='Create or check the shared app groups.')
    sub = parser.add_subparsers(dest='command', required=True)
    create = sub.add_parser('create', help='build groups from the sorted Parquet file and save them')
    create.add_argument('--data', default='data-cleaning/output/flows_sorted.parquet')
    create.add_argument('--output', default=str(DEFAULT_PATH))
    create.add_argument('--partition-seed', type=int, default=42)
    create.add_argument('--train-fraction', type=float, default=0.3)
    create.add_argument('--unseen-family', action='append', default=[])
    create.add_argument('--held-out-fraction', type=float, default=0.2)
    create.add_argument('--held-out-seed', type=int, default=42)
    create.add_argument('--validation-seed', type=int, default=20261103)
    check = sub.add_parser('check', help='validate a saved groups file, optionally against the dataset')
    check.add_argument('--groups', default=str(DEFAULT_PATH))
    check.add_argument('--data', help='also verify the dataset hash')
    reserve = sub.add_parser('reserve', help='move replay apps into detector calibration and a final test group')
    reserve.add_argument('--source', default=str(DEFAULT_PATH))
    reserve.add_argument('--output', required=True)
    reserve.add_argument('--calibration-fraction', type=float, default=1 / 3)
    reserve.add_argument('--final-fraction', type=float, default=1 / 3)
    reserve.add_argument('--unseen-final-fraction', type=float, default=0.5)
    reserve.add_argument('--seed', type=int, default=20261120)
    disjoint = sub.add_parser('package-disjoint',
                              help='make detector calibration, replay and final test package-disjoint')
    disjoint.add_argument('--source', required=True)
    disjoint.add_argument('--output', required=True)
    overlap = sub.add_parser('overlap', help='list packages shared between groups')
    overlap.add_argument('--groups', default=str(DEFAULT_PATH))
    args = parser.parse_args()
    if args.command == 'overlap':
        shared = AppGroups.load(args.groups).package_overlap()
        for (left, right), packages in shared.items():
            print(f'{left} & {right}: {len(packages)} packages, e.g. {", ".join(packages[:3])}')
        print(f'{len(set().union(*shared.values())) if shared else 0} packages appear in more than one group')
        return
    if args.command == 'create':
        groups = AppGroups.create(args.data, partition_seed=args.partition_seed,
                                  train_fraction=args.train_fraction, unseen_families=args.unseen_family,
                                  held_out_fraction=args.held_out_fraction, held_out_seed=args.held_out_seed,
                                  validation_seed=args.validation_seed)
    elif args.command == 'reserve':
        groups = AppGroups.load(args.source).with_final_test(
            calibration_fraction=args.calibration_fraction, final_fraction=args.final_fraction,
            unseen_final_fraction=args.unseen_final_fraction, seed=args.seed)
    elif args.command == 'package-disjoint':
        groups = AppGroups.load(args.source).package_disjoint()
    else:  # check
        groups = AppGroups.load(args.groups)
        if args.data:
            groups.check_dataset(args.data)
    if args.command != 'check':
        print(f'Wrote {groups.save(args.output)}')
    print(json.dumps(groups.summary(), indent=2))


if __name__ == '__main__':
    main()

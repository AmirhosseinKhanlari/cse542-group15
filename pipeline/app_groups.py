"""The four app groups used by the real-data experiments, in one place.

Every app belongs to exactly one group:

- training: the classifier learns from these apps.
- validation: used to choose the model and decision threshold.
- detector_calibration: new-but-normal apps (known families only) used to
  set the drift detector's thresholds.
- replay: the final test, replayed in time order; it may contain adware
  families absent from training (unseen families).

`AppGroups.create` builds the groups from the sorted Parquet file in three
deterministic steps (see `create`). `save` writes them to a small JSON file
kept in Git (default `splits/app_groups.json`), and `load` reads and checks
that file. Experiments get rows with `batches(data, group)`.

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

GROUPS = ('training', 'validation', 'detector_calibration', 'replay')
FORMAT_VERSION = 1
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

    def __post_init__(self):
        for name in GROUPS:
            object.__setattr__(self, name, frozenset(getattr(self, name)))
        self.check()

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

    # ----- persistence ------------------------------------------------------

    def to_json(self):
        return {'format_version': FORMAT_VERSION,
                'dataset_sha256': self.dataset_sha256,
                'settings': self.settings,
                'summary': self.summary(),
                'groups': {name: sorted(getattr(self, name)) for name in GROUPS},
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
        if data.get('format_version') != FORMAT_VERSION:
            raise ValueError(f"unsupported app group format: {data.get('format_version')!r}")
        groups = data['groups']
        apps = {app: (str(info[0]), int(info[1]), int(info[2])) for app, info in data['apps'].items()}
        return cls(*(groups[name] for name in GROUPS), apps, data.get('settings', {}),
                   data.get('dataset_sha256'))

    @classmethod
    def load(cls, path=DEFAULT_PATH):
        return cls.from_json(json.loads(Path(path).read_text()))

    # ----- checks -----------------------------------------------------------

    def check(self):
        """Raise ValueError unless the groups form a valid, leak-free split."""
        sets = [getattr(self, name) for name in GROUPS]
        for i, name in enumerate(GROUPS):
            if not sets[i]:
                raise ValueError(f'{name} group is empty')
            for other, other_set in zip(GROUPS[i + 1:], sets[i + 1:]):
                both = sets[i] & other_set
                if both:
                    raise ValueError(f'{len(both)} apps are in both {name} and {other}, e.g. {sorted(both)[0]}')
        grouped = frozenset().union(*sets)
        if grouped != set(self.apps):
            raise ValueError('every app must be in exactly one group')
        for name in GROUPS:
            labels = {self.apps[app][1] for app in getattr(self, name)}
            if labels != {0, 1}:
                raise ValueError(f'{name} group must contain both benign and adware apps')
        unseen = set(self.unseen_families)
        for name in ('training', 'validation', 'detector_calibration'):
            leaked = self.families(name) & unseen
            if leaked:
                raise ValueError(f'unseen families {sorted(leaked)} must appear only in replay, found in {name}')
        return self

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
        if (self.training != parts.training_apps
                or self.validation | self.detector_calibration | self.replay != parts.replay_apps):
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
        return frozenset(self.families('replay') - self.families('training'))

    def group(self, name):
        if name not in GROUPS:
            raise ValueError(f'unknown group {name!r}; expected one of {GROUPS}')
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
        for name in GROUPS:
            out[name] = {'apps': len(self.group(name)), 'flows': self.flow_count(name),
                         'benign_flows': self.flow_count(name, 0), 'adware_flows': self.flow_count(name, 1),
                         'adware_families': sorted(self.families(name))}
        out['unseen_families'] = sorted(self.unseen_families)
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

    def batches(self, data, name, batch_size=10000):
        """Chronological batches of flows from one group."""
        return app_batches(data, self.group(name), batch_size)

    def training_batches(self, data, batch_size=10000):
        return self.batches(data, 'training', batch_size)

    def validation_batches(self, data, batch_size=10000):
        return self.batches(data, 'validation', batch_size)

    def detector_calibration_batches(self, data, batch_size=10000):
        return self.batches(data, 'detector_calibration', batch_size)

    def replay_batches(self, data, batch_size=10000):
        return self.batches(data, 'replay', batch_size)


def main():
    parser = argparse.ArgumentParser(description='Create or check the shared four-way app groups.')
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
    args = parser.parse_args()
    if args.command == 'create':
        groups = AppGroups.create(args.data, partition_seed=args.partition_seed,
                                  train_fraction=args.train_fraction, unseen_families=args.unseen_family,
                                  held_out_fraction=args.held_out_fraction, held_out_seed=args.held_out_seed,
                                  validation_seed=args.validation_seed)
        print(f'Wrote {groups.save(args.output)}')
    else:
        groups = AppGroups.load(args.groups)
        if args.data:
            groups.check_dataset(args.data)
    print(json.dumps(groups.summary(), indent=2))


if __name__ == '__main__':
    main()

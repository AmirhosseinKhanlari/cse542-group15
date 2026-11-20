"""Seeded app-disjoint splits over an existing globally sorted Parquet file."""
import random
from collections import Counter

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .interfaces import Batch
from .parquet_replay import ParquetPartitions, _positive
from .partitioning import FEATURE_COLUMNS, LABEL_COLUMN, METADATA_COLUMNS
from .reserve import check_not_reserved


class AppDisjointPartitions:
    """Scan app metadata, then lazily filter chronological batches by assigned app."""

    def __init__(self, path, *, seed=42, unseen_families=(), train_fraction=0.3):
        if not 0 < train_fraction < 1:
            raise ValueError('train_fraction must be between 0 and 1')
        self.path = path
        self.seed = seed
        self.train_fraction = train_fraction
        source = ParquetPartitions(path)  # Validates sorted marker and schema.
        self.total_count = source.total_count
        apps = {}
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=65536, columns=['app_id', 'family', 'y'], use_threads=False):
            frame = batch.to_pandas()
            if frame[['app_id', 'family', 'y']].isna().any().any():
                raise ValueError('app_id, family and label must not be missing')
            if not frame['y'].isin([0, 1]).all():
                raise ValueError('labels must be 0 (benign) or 1 (adware)')
            if (frame['app_id'].astype(str).str.len() == 0).any() or (frame['family'].astype(str).str.len() == 0).any():
                raise ValueError('app_id and family must not be empty')
            counts = frame.groupby(['app_id', 'family', 'y'], observed=True, sort=False).size()
            for (app_id, family, label), count in counts.items():
                label = int(label)
                if app_id in apps and apps[app_id][:2] != (family, label):
                    raise ValueError(f'app {app_id!r} has inconsistent family or label')
                old = apps.get(app_id, (family, label, 0))
                apps[app_id] = (family, label, old[2] + int(count))
        adware_families = {family for family, label, _ in apps.values() if label == 1}
        held_out = set(unseen_families)
        if held_out - adware_families:
            raise ValueError(f'unknown adware families: {sorted(held_out - adware_families)}')
        rng = random.Random(seed)
        selected = set()
        for label in (0, 1):
            group = sorted(app for app, (_, y, _) in apps.items() if y == label)
            if len(group) < 2:
                raise ValueError(f'need at least two apps for class {label} to ensure both partitions')
            forced_replay = {app for app in group if label == 1 and apps[app][0] in held_out}
            eligible = [app for app in group if app not in forced_replay]
            if not eligible:
                raise ValueError(f'no training apps remain for class {label}')
            rng.shuffle(eligible)
            max_selected = len(eligible) if forced_replay else len(eligible) - 1
            if max_selected < 1:
                raise ValueError(f'cannot preserve both partitions for class {label}')
            target = train_fraction * sum(apps[app][2] for app in group)
            count, best_size, best_error = 0, None, float('inf')
            for size, app in enumerate(eligible[:max_selected], 1):
                count += apps[app][2]
                error = abs(count - target)
                if error < best_error:
                    best_size, best_error = size, error
            selected.update(eligible[:best_size])
        self.apps = apps  # app_id -> (family, label, flow count)
        self.training_apps = frozenset(selected)
        self.replay_apps = frozenset(apps) - self.training_apps
        self.train_count = sum(apps[app][2] for app in self.training_apps)
        def describe(ids):
            by_class = Counter()
            for app in ids:
                by_class[apps[app][1]] += apps[app][2]
            return {'flows': sum(by_class.values()), 'apps': len(ids),
                    'benign_flows': by_class[0], 'adware_flows': by_class[1],
                    'adware_families': sorted({apps[a][0] for a in ids if apps[a][1] == 1})}
        train, replay = describe(self.training_apps), describe(self.replay_apps)
        self.summary = {'seed': seed, 'target_train_fraction': train_fraction,
                        'training': train, 'replay': replay,
                        'known_replay_families': sorted(set(train['adware_families']) & set(replay['adware_families'])),
                        'unseen_replay_families': sorted(set(replay['adware_families']) - set(train['adware_families'])),
                        'requested_unseen_families': sorted(held_out),
                        'training_app_ids': sorted(self.training_apps), 'replay_app_ids': sorted(self.replay_apps)}

    def _batches(self, ids, batch_size, allow_reserved=False):
        return app_batches(self.path, ids, batch_size, allow_reserved=allow_reserved)

    def training_batches(self, batch_size=10000, allow_reserved=False):
        return self._batches(self.training_apps, batch_size, allow_reserved)

    def replay_batches(self, batch_size=10000, allow_reserved=False):
        return self._batches(self.replay_apps, batch_size, allow_reserved)


def app_batches(path, ids, batch_size=10000, *, allow_reserved=False):
    """Chronological `Batch` objects containing only flows from `ids`.

    Raises `ReservedDataError` immediately if `ids` include reserved final-test
    captures, unless reading them is explicitly allowed (see `pipeline.reserve`).
    """
    _positive(batch_size, 'batch_size')
    ids = frozenset(ids)
    check_not_reserved(ids, allow=allow_reserved, context='app_batches')
    return _app_batches(path, ids, batch_size)


def _app_batches(path, ids, batch_size):
    columns = [*FEATURE_COLUMNS, LABEL_COLUMN, *METADATA_COLUMNS]
    value_set = pa.array(sorted(ids), type=pa.string())
    pending, size, batch_id = [], 0, 0
    for raw in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=columns, use_threads=False):
        app = raw.column(raw.schema.get_field_index('app_id'))
        mask = pc.is_in(pc.cast(app, pa.string()), value_set=value_set)
        filtered = raw.filter(mask)
        if not filtered.num_rows:
            continue
        pending.append(filtered)
        size += filtered.num_rows
        if size >= batch_size:
            table = pa.Table.from_batches(pending)
            emit, rest = table.slice(0, batch_size), table.slice(batch_size)
            pending = rest.to_batches()
            size -= batch_size
            yield _to_batch(emit, batch_id)
            batch_id += 1
    if size:
        yield _to_batch(pa.Table.from_batches(pending), batch_id)


def _to_batch(table, batch_id):
    frame = table.to_pandas()
    return Batch(batch_id, frame.loc[:, FEATURE_COLUMNS].reset_index(drop=True),
                 frame[LABEL_COLUMN].reset_index(drop=True),
                 frame.loc[:, METADATA_COLUMNS].reset_index(drop=True))

"""CESNET-TLS22 adapters of the coordinator contracts (workload stream, frozen forest, prediction files, labels)."""
import hashlib

import numpy as np
import pandas as pd

from pipeline.kernel.contracts import Batch, Output, Release
from pipeline.workload import generate

TAG_VALIDATION = 0x7A1


class WorkloadSource:
    """Batches of any ingestion strategy (`pipeline.workload.ingest.open_stream`) as coordinator batches."""

    def __init__(self, stream):
        self.stream = stream

    def __len__(self):
        return len(self.stream)

    def __iter__(self):
        for b in self.stream:
            yield Batch(b.t, b.day, np.arange(b.offset, b.offset + len(b.row_uid), dtype=np.int64), b.row_uid, b.X)

    @property
    def stats(self):
        return self.stream.stats

    def close(self):
        if hasattr(self.stream, 'close'):
            self.stream.close()


class FrozenForest:
    """A `MulticlassForest` artifact in the global label space. Never changes (B0); version 0 is the artifact."""

    def __init__(self, forest, record, columns):
        self.forest, self.record, self.columns = forest, record, list(columns)

    def predict(self, batch):
        # The forest validates features by name, as in M1 (same DataFrame path, so predictions are bitwise equal).
        prediction, score = self.forest.predict_global(pd.DataFrame(batch.X, columns=self.columns))
        return Output(prediction, score)

    def state(self):
        return {}

    def version_info(self):
        return {'model_key': self.record['model_key'], 'sha256': self.record['sha256']}

    @staticmethod
    def digest(output):
        return hashlib.sha256(output.prediction.astype('<i2').tobytes()).hexdigest()


class PredictionFiles:
    """Stream predictions, max probabilities and row IDs into fixed-size .npy files (bounded memory)."""

    def __init__(self, directory, rows):
        self.pred = np.lib.format.open_memmap(directory / 'predictions.npy', mode='w+', dtype=np.int16, shape=(rows,))
        self.score = np.lib.format.open_memmap(directory / 'max_probability.npy', mode='w+', dtype=np.float32,
                                               shape=(rows,))
        self.uid = np.lib.format.open_memmap(directory / 'row_uid.npy', mode='w+', dtype=np.uint32, shape=(rows,))

    def write(self, batch, output):
        lo, hi = int(batch.rows[0]) if len(batch.rows) else 0, int(batch.rows[-1]) + 1 if len(batch.rows) else 0
        self.pred[lo:hi], self.score[lo:hi], self.uid[lo:hi] = output.prediction, output.score, batch.row_uid

    def close(self):
        for a in (self.pred, self.score, self.uid):
            a.flush()


class MemorySink:
    def __init__(self):
        self.outputs = []

    def write(self, batch, output):
        self.outputs.append(output)

    def close(self):
        pass


class WorkloadLabelSource:
    """Labels of a workload's label plan (`LabelOracle`), released with ReplayPlan semantics."""

    def __init__(self, oracle, workload, origin_groups=False):
        self.oracle = oracle
        self.origin_groups = origin_groups          # M4: each label's origin batch as its group (gate clusters)
        batch = np.load(workload.path / 'stream' / 'label_plan_batch.npy')
        self.delay = oracle.plan.delay
        self._planned = {int(t): oracle.positions[batch == t] for t in np.unique(batch)}

    def planned_rows(self, t):
        return self._planned.get(t, np.empty(0, np.int64))

    def release(self, t):
        rows, uid, y = self.oracle.release(t)
        groups = np.full(len(rows), t - self.delay, dtype=np.int64) if self.origin_groups else None
        return Release(t, t - self.delay, rows, uid, y, groups)


def hash_partition(seed, fraction):
    """Deterministic validation partition by row identity: identical in every arm, independent of order and caps."""
    s = generate.salt(seed, TAG_VALIDATION)
    return lambda row_uid, rows: generate.uid_fraction_below(row_uid, s, fraction)

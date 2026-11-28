"""Exact nearest-neighbour familiarity d1 and its batch summaries.

d1(q) = min over reference rows x of the number of valid query features whose bin differs from x (missing
query values, i.e. negative bins, are skipped; out-of-vocabulary bins are valid and never match). The bitmap
index requires complete references, so every row shares exactly valid(q) features with q and
d1 = valid(q) - max_x matches(q, x). `mantis_bench appmax` with bounds [0, rows] returns exactly that maximum
(full scan, no k-stop, no radius; verified in rust/flow_index/tests/familiarity_d1.rs).

Statuses are kept apart from distances and never imputed:
NO_VALID (-2): the query has no valid feature. NO_NEIGHBOR (-1): no row within a requested radius.
"""
from types import SimpleNamespace

import numpy as np

NO_VALID = -2
NO_NEIGHBOR = -1
BANDS = ((3, 5), (6, 9), (10, 19), (20, 29), (30, 30))      # PPI_LEN bands (inclusive), PLAN section 10
BAND_NAMES = tuple(f'{a}-{b}' if a != b else f'{a}' for a, b in BANDS)


def d1_from_appmax(maxima, valid):
    """int16 d1 from appmax output for one whole-reference app; NO_VALID where valid == 0."""
    m = np.asarray(maxima).reshape(len(valid), -1)
    if m.shape[1] != 1:
        raise ValueError('expected a single app spanning the whole reference')
    v = np.asarray(valid, dtype=np.int64)
    if (m[:, 0] > v).any():
        raise ValueError('match count exceeds the valid feature count')
    return np.where(v == 0, NO_VALID, v - m[:, 0]).astype(np.int16)


def apply_radius(d1, radius):
    """Report NO_NEIGHBOR for queries whose nearest row lies beyond `radius` (no distance is invented)."""
    d1 = np.asarray(d1).astype(np.int16)
    return np.where((d1 >= 0) & (d1 > radius), NO_NEIGHBOR, d1).astype(np.int16)


def d1_oracle(reference, queries):
    """Independent check through the M4-Q NumPy oracle (`cesnet_tls22_knn_bench.distance_histogram`)."""
    from experiments.cesnet_tls22_knn_bench import distance_histogram
    hist = distance_histogram(np.asarray(reference), np.asarray(queries))
    d1 = (hist > 0).argmax(axis=1).astype(np.int16)
    d1[(np.asarray(queries) < 0).all(axis=1)] = NO_VALID
    return d1


def length_band(ppi_len):
    """Band index 0..4 of each PPI_LEN; -1 outside every band (CESNET guarantees PPI_LEN >= 3)."""
    L = np.asarray(ppi_len)
    out = np.full(L.shape, -1, dtype=np.int8)
    for i, (a, b) in enumerate(BANDS):
        out[(L >= a) & (L <= b)] = i
    return out


def band_thresholds(d1, bands, q=0.95):
    """Per-band tau = q-quantile (method 'higher') of the calibration d1 values; flows with a status excluded."""
    d1, bands = np.asarray(d1), np.asarray(bands)
    tau = np.full(len(BANDS), np.nan)
    for i in range(len(BANDS)):
        x = d1[(bands == i) & (d1 >= 0)]
        if len(x):
            tau[i] = np.quantile(x, q, method='higher')
    return tau


def unfamiliar(d1, tau_per_flow, radius=None):
    """OOD(q) = d1(q) > tau. NO_NEIGHBOR counts as unfamiliar only when the radius is at least tau (then d1 >
    radius >= tau holds); NO_VALID is never unfamiliar. NaN tau (an empty calibration band) never fires."""
    d1 = np.asarray(d1)
    tau = np.asarray(tau_per_flow, dtype=float)
    out = (d1 >= 0) & (d1 > tau)
    if radius is not None:
        nn = d1 == NO_NEIGHBOR
        if (nn & ~(radius >= tau)).any():
            raise ValueError('a flow without a neighbour inside the radius has tau above the radius')
        out |= nn
    return out


def summarize_batch(d1, tau_per_flow, radius=None):
    """Batch familiarity: distance statistics over flows with a measured d1, plus explicit status counts."""
    d1 = np.asarray(d1)
    flags = unfamiliar(d1, tau_per_flow, radius)
    measured = d1[d1 >= 0].astype(float)
    n_valid = int((d1 != NO_VALID).sum())
    out = {
        'flows': int(len(d1)), 'flows_with_valid_features': n_valid,
        'no_valid_features': int((d1 == NO_VALID).sum()), 'no_neighbor_within_radius': int((d1 == NO_NEIGHBOR).sum()),
        'unfamiliar': int(flags.sum()), 'unfamiliar_fraction': float(flags.sum() / n_valid) if n_valid else float('nan'),
    }
    if len(measured):
        out.update(mean_d1=float(measured.mean()), median_d1=float(np.median(measured)),
                   p90_d1=float(np.quantile(measured, 0.9)), max_d1=int(measured.max()))
    else:
        out.update(mean_d1=float('nan'), median_d1=float('nan'), p90_d1=float('nan'), max_d1=None)
    # Distances beyond the radius are unknown: the statistics above are then over the measured flows only.
    out['distance_stats_cover_all_valid_flows'] = out['no_neighbor_within_radius'] == 0
    return out


def topk_from_cells(cells, k):
    """(mean of the k smallest distances, first non-empty level) per query from `[queries, classes, levels]` cells.
    Cells up to the k-th neighbour level are exact in k-stop output; levels beyond it are never read."""
    c = np.asarray(cells, dtype=np.int64).sum(axis=1)
    levels = np.arange(c.shape[1])
    before = np.cumsum(c, axis=1) - c
    take = np.clip(k - before, 0, None)
    take = np.minimum(c, take)
    got = take.sum(axis=1)
    if (got < k).any():
        raise ValueError('fewer than k reference rows within the radius')
    return (take * levels).sum(axis=1) / k, (c > 0).argmax(axis=1).astype(np.int16)


class Familiarity:
    """One plain-token bitmap index over a complete reference; d1 for any query batch (`mantis_bench appmax`)."""

    def __init__(self, binary, workdir, reference_bins=None, counts=None, tag=None, mode='heap', batch=8, built=None):
        """Builds the index from `reference_bins`, or reuses `built` (the dict a previous build returned)."""
        from hsim.similarity import RustBackend
        self.backend = RustBackend(binary, workdir, layout='plain', grouping='tokens', mode=mode, batch=batch)
        if built is None:
            ref = np.ascontiguousarray(reference_bins, dtype=np.int8)
            holder = SimpleNamespace(bins=ref, bounds=np.array([0, len(ref)], dtype=np.int64), n_rows=len(ref))
            built = self.backend.build(holder, counts, tag)
        self.built = built
        self.rows, self.features = (int(x) for x in np.load(built['reference'], mmap_mode='r').shape)
        self.calls = []

    def mean_topk(self, queries, tag, k=10):
        """Mean of the k smallest distances per query, from the existing k-stop class-distance cells
        (`mantis_bench query --cells`, configuration k:F, i.e. radius = feature count: never censored). Also returns
        the first non-empty level (d1), as a cross-check against `d1`."""
        import subprocess
        q = np.ascontiguousarray(queries, dtype=np.int8)
        w = self.backend.workdir
        qp, vp, cp = w / f'{tag}.q.npy', w / f'{tag}.votes.npy', w / f'{tag}.cells.npy'
        np.save(qp, q)
        cmd = [self.backend.binary, 'query', '--index', self.built['index'], '--mode', self.backend.mode,
               '--queries', str(qp), '--configs', f'{k}:{self.features}', '--batch', str(self.backend.batch),
               '--warmup', '0', '--singles', '0', '--votes', str(vp), '--cells', str(cp)]
        p = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        metrics = dict(line.partition(' ')[::2] for line in p.stdout.splitlines())
        if p.returncode != 0 or metrics.get('outcome') != 'completed':
            raise RuntimeError(f'{cmd} failed: {p.stderr[-2000:]}')
        cells = np.load(cp)
        for f in (qp, vp, cp):
            f.unlink()
        self.calls.append({'tag': tag, 'queries': len(q), 'kind': f'kstop_top{k}', **metrics})
        return topk_from_cells(cells, k)

    def d1(self, queries, tag):
        q = np.ascontiguousarray(queries, dtype=np.int8)
        if q.ndim != 2 or q.shape[1] != self.features:
            raise ValueError('query width differs from the reference')
        maxima, valid, metrics = self.backend.query(self.built, q, tag)
        self.calls.append({'tag': tag, 'queries': len(q), **metrics})
        return d1_from_appmax(maxima, valid)

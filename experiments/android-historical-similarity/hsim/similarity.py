"""Exact per-app maxima of S(q,x) = M/V (P6, P16).

* `per_app_max_numpy`: the oracle. Missing-aware (V varies per pair), exhaustive.
* `RustBackend`: `mantis_bench appmax` over a plain or class-grouped RRR index (`rust/flow_index/src/mantis.rs`).
  The bitmap index needs complete references; then V = valid(q) for every row and S_a = maxM_a / valid(q).

Neither backend prunes (no k-stop): a global top-k can stop before every app's maximum is known.
"""
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np


def per_app_max_numpy(ref_bins, bounds, queries, block=64):
    """float64 (queries, apps): max over each app's rows of M/V; NaN when no row of the app shares a valid
    feature with the query (or the app has no rows)."""
    ref = np.asarray(ref_bins)
    q = np.asarray(queries)
    bounds = np.asarray(bounds, dtype=np.int64)
    apps = len(bounds) - 1
    out = np.full((len(q), apps), np.nan)
    nonempty = np.flatnonzero(bounds[1:] > bounds[:-1])
    if not len(nonempty) or not len(q):
        return out
    starts = bounds[:-1][nonempty]
    rvalid = ref >= 0
    for i in range(0, len(q), block):
        qb = q[i:i + block]
        M = np.zeros((len(qb), len(ref)), dtype=np.int32)
        V = np.zeros((len(qb), len(ref)), dtype=np.int32)
        for f in range(ref.shape[1]):
            qv = qb[:, f:f + 1] >= 0
            both = qv & rvalid[None, :, f]
            V += both
            M += both & (qb[:, f:f + 1] == ref[None, :, f])
        S = np.where(V > 0, M / np.maximum(V, 1), -np.inf)
        best = np.maximum.reduceat(S, starts, axis=1)
        out[i:i + len(qb)][:, nonempty] = np.where(np.isfinite(best), best, np.nan)
    return out


def global_max(scores, eligible):
    """S_global: max over eligible apps (NaN if none has a valid comparison)."""
    s = np.where(eligible[None, :], scores, np.nan)
    with np.errstate(all='ignore'):
        allnan = np.isnan(s).all(axis=1)
        g = np.nanmax(np.where(allnan[:, None], 0.0, s), axis=1)
    g[allnan] = np.nan
    return g


def scores_from_counts(maxima, valid, app_rows=None):
    """S_a = maxM_a / valid(q) for complete references; NaN for queries with no valid feature and for apps
    without reference rows (`app_rows == 0`, e.g. apps made ineligible by the cap)."""
    valid = np.asarray(valid, dtype=float)[:, None]
    with np.errstate(invalid='ignore', divide='ignore'):
        s = np.asarray(maxima, dtype=float) / valid
    s[np.broadcast_to(valid == 0, s.shape)] = np.nan
    if app_rows is not None:
        s[:, np.asarray(app_rows) == 0] = np.nan
    return s


def _time_l(stderr):
    """macOS `/usr/bin/time -l` maximum resident set size (bytes) and peak memory footprint, if present."""
    out = {}
    for name, pat in (('max_rss_bytes', r'(\d+)\s+maximum resident set size'),
                      ('peak_footprint_bytes', r'(\d+)\s+peak memory footprint')):
        m = re.search(pat, stderr)
        if m:
            out[name] = int(m.group(1))
    return out


class RustBackend:
    """Build an index over a Reference and answer per-app maxima with `mantis_bench appmax`."""

    def __init__(self, binary, workdir, layout='plain', grouping='tokens', mode='heap', batch=8):
        self.binary, self.workdir = str(binary), Path(workdir)
        self.layout, self.grouping, self.mode, self.batch = layout, grouping, mode, batch
        self.workdir.mkdir(parents=True, exist_ok=True)

    def _run(self, args):
        cmd = ['/usr/bin/time', '-l', self.binary, *args]
        t = time.perf_counter()
        p = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        wall = time.perf_counter() - t
        metrics = {}
        for line in p.stdout.splitlines():
            k, _, v = line.partition(' ')
            metrics[k] = v
        if p.returncode != 0 or metrics.get('outcome') != 'completed':
            raise RuntimeError(f'{cmd} failed: {p.stderr[-2000:]}')
        metrics.update(_time_l(p.stderr), wall_seconds=wall)
        return metrics

    def build(self, reference, counts, tag):
        if (reference.bins < 0).any():
            raise ValueError('the Rust bitmap backend requires complete references; use per_app_max_numpy')
        if reference.n_rows == 0:
            raise ValueError('empty reference')
        rp, cp = self.workdir / f'{tag}.ref.npy', self.workdir / f'{tag}.counts.npy'
        np.save(rp, reference.bins)
        np.save(cp, np.asarray(counts, dtype=np.int64))
        idx = self.workdir / f'{tag}.{self.layout}-{self.grouping}.idx'
        m = self._run(['build', '--reference', str(rp), '--counts', str(cp), '--classes', '1',
                       '--layout', self.layout, '--grouping', self.grouping, '--out', str(idx)])
        bp = self.workdir / f'{tag}.bounds.npy'
        np.save(bp, reference.bounds.astype(np.int64))
        return {'index': str(idx), 'bounds': str(bp), 'reference': str(rp), 'build': m}

    def query(self, built, queries, tag):
        qp = self.workdir / f'{tag}.queries.npy'
        np.save(qp, np.ascontiguousarray(queries, dtype=np.int8))
        mp, vp = self.workdir / f'{tag}.max.npy', self.workdir / f'{tag}.valid.npy'
        m = self._run(['appmax', '--index', built['index'], '--mode', self.mode, '--queries', str(qp),
                       '--bounds', built['bounds'], '--batch', str(self.batch), '--out', str(mp), '--valid-out', str(vp)])
        maxima, valid = np.load(mp), np.load(vp)
        for p in (qp, mp, vp):
            p.unlink()
        return maxima, valid, m


def save_metrics(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str))

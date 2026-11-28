"""Recording-session overlap from capture metadata only (protocol EXTERNAL-CHECK-PROTOCOL.md §1, P24).

No session identifiers exist in the cleaned data, and the source clock is 12-hour without AM/PM, so a
capture's true start is its written date plus (time of day mod 12 h) plus 0 or 12 h. The label-free
exclusion rule removes reference capture r for query capture q when any placement of r's [first, last]
interval lies within W minutes of any placement of q's interval. Labels are never used by the rule.
"""
import hashlib
import io
import subprocess

import numpy as np
import pandas as pd

from . import ROOT

TIMES_REF = 'f86f66c:data-cleaning/output/per_app_summary.csv'  # v2 clock-fixed per-capture metadata
TWELVE_H = 12 * 3600.0


def capture_times(ref=TIMES_REF):
    """Per-capture (start seconds of the written date + time-of-day mod 12 h, duration seconds), and the
    sha256 of the metadata file. Read from a Git object, so no flow data is touched."""
    raw = subprocess.run(['git', '-C', str(ROOT), 'show', ref], check=True, capture_output=True).stdout
    df = pd.read_csv(io.BytesIO(raw), usecols=['app_id', 'first_time', 'last_time'])
    first, last = pd.to_datetime(df.first_time), pd.to_datetime(df.last_time)
    day = first.dt.normalize()
    tod = (first - day).dt.total_seconds() % TWELVE_H
    start = (day - pd.Timestamp('2017-01-01')).dt.total_seconds() + tod
    dur = (last - first).dt.total_seconds().abs()
    times = {a: (float(s), float(d)) for a, s, d in zip(df.app_id, start, dur)}
    return times, hashlib.sha256(raw).hexdigest()


def _gap(s1, d1, s2, d2):
    """Smallest gap (seconds) between two intervals over both AM/PM placements of each."""
    best = np.inf
    for a in (s1, s1 + TWELVE_H):
        for b in (s2, s2 + TWELVE_H):
            best = min(best, max(0.0, b - (a + d1), a - (b + d2)))
    return best


def exclusion_matrix(query_ids, ref_ids, times, window_min):
    """Boolean (len(query_ids), len(ref_ids)): True where the reference capture is excluded for the query.
    A capture is never compared with itself here; identical IDs are excluded (gap 0)."""
    w = window_min * 60.0
    q = np.array([times[a] for a in query_ids])
    r = np.array([times[a] for a in ref_ids])
    out = np.zeros((len(q), len(r)), dtype=bool)
    for dq in (0.0, TWELVE_H):
        for dr in (0.0, TWELVE_H):
            qs, qe = q[:, 0:1] + dq, q[:, 0:1] + dq + q[:, 1:2]
            rs, re = r[None, :, 0] + dr, r[None, :, 0] + dr + r[None, :, 1]
            out |= np.maximum(0.0, np.maximum(rs - qe, qs - re)) <= w
    return out


def mask_scores(S, query_app, ref_apps, excluded):
    """Set S[i, j] = NaN where reference app ref_apps[j] is excluded for the query's app (app indices into
    the same ID list as `excluded`, which is square over that list). NaN never counts as a match."""
    S = np.array(S, dtype=float, copy=True)
    S[excluded[np.asarray(query_app)][:, np.asarray(ref_apps)]] = np.nan
    return S

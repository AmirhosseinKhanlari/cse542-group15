"""
drift_psi.py: label-free drift monitor for the family-holdout experiment
CSE 542, Group 15 (drift detection + detector validation)

-------------------------------------
A classifier is trained on some adware families plus benign traffic. Traffic
is then replayed in windows of flows. First come only families the model has
seen; later, families it has never seen are mixed in. This module watches
each window WITHOUT using labels and raises an alarm when the traffic (or the
model's behaviour on it) no longer looks like the no-change baseline. Labels
are used only afterwards, to measure how good the alarms were (false-alarm
rate, detection rate, delay) and how much the model's accuracy really dropped.

File layout (search for the "=====" banners)
--------------------------------------------
  PSI core             PSI maths, reference bins, fast binning
  data prep            column clean-up, label/app/family standardisation
  splits               family-holdout split by app, shared manifests
  pools & windows      pre-scored flow pools, streams, bootstrap windows
  signals              the three per-window signals
  calibration          alarm thresholds, warm-up re-centering, alarm rule
  model                placeholder model, scoring, PSI reference
  experiments          FAR, detection curve, dF1, delay, per family, replay
  synthetic data       fake data for the demo and the tests
  main                 one run / many runs / command line

Setup (from the midterm report)
-------------------------------
* Data: CIC-AndMal2017 flows, Adware + Benign. Adware families are split into
  SEEN (model is trained on them) and UNSEEN (they appear later in the stream).
* Every split is BY APP: an app's flows never appear in two parts.
      seen-adware apps  -> train / cal / stream
      benign apps       -> train / cal / stream
      unseen families   -> stream only
* Windows of 10,000 flows, ~10% adware. Unseen-family flows REPLACE seen-adware
  flows, so the adware share stays fixed and only the family mix changes.
* A window is built from contiguous pieces of apps' traffic (--chunk flows each,
  default 200) in shuffled order, so several apps interleave in each window.
  Calibration and test windows use the same construction.

Three label-free signals per window
-----------------------------------
1. PSI per feature vs. the training distribution. Alarm if at least m features
   exceed their own no-change threshold T_f.
2. Flag rate = share of flows the model calls adware. Two-sided: it RISES if new
   traffic looks like adware to the model, and FALLS if the model misses the
   new family (missed unseen flows replace caught seen flows).
3. Uncertainty = share of flows with confidence max(p, 1-p) < 0.8.

Calibration and validation
--------------------------
* Thresholds come from bootstrap no-change windows of cal apps. Two-stage
  bootstrap: resample APPS with replacement, then contiguous app pieces, so
  both app-to-app and within-app variation are in the null distribution.
  Each signal gets alpha/3 of the false-alarm budget.
* The false-alarm rate is measured by app-grouped K-fold cross-validation:
  thresholds fitted on the other folds' apps, tested on DISTINCT,
  non-overlapping no-change windows of the held-out fold's apps. Every cal
  app is used for testing once, which roughly doubles the number of distinct
  windows compared with a single fit/test split. Reported with a one-sided
  95% Clopper-Pearson upper bound: to claim FAR <= 5% you need about
  60 distinct windows with no alarm.
* The thresholds used on the stream are refitted on ALL cal apps.
* Detection rate is measured at several unseen-family shares of the window,
  overall and per unseen family.

Run
---
    python drift_psi.py                     # synthetic demo (no data needed)
    python drift_psi.py --window 5000       # same, 5,000-flow windows
    python drift_psi.py --splits balanced --seeds 0,1,2     # Part 1: 5 splits x 3 seeds
    python drift_psi.py --flows adware_benign_clean.csv \
        --manifest split_manifest.csv \
        --model frozen.joblib            # frozen model (optional)
    python drift_psi.py --flows adware_benign_clean.csv \
        --seen dowgin,ewind,feiwo,kemoge,youmi \
        --unseen gooligan,koodous,mobidash,selfmite,shuanet

Input: one row per flow (CSV or Parquet) with an app column, a family column,
a label (either `y` = 1 for adware, as written by clean_data.py, or a `Label`
column where anything containing "BENIGN" is benign) and numeric flow
features. clean_data.py's flows_clean.parquet works as-is:
    python drift_psi.py --flows output/flows_clean.parquet --splits balanced \
        --seeds 0,1,2 --warmup 5 --replay 0:15,0.05:10,0.10:10
Label and metadata columns (y, app_id, family, is_routine, ...) are never
used as features.
The manifest (one row per app: app, family, part in train/cal/stream/unseen)
should be the team's shared split, so the model and this monitor never see
each other's apps. Without one, the split used is written to manifest.csv.
Outputs go to --out-dir: manifest.csv, reference.json, thresholds.json,
far_windows.csv, detection_curve.csv, detection_windows.csv, delta_f1.csv,
per_family.csv, replay.csv. With several splits/seeds, each run gets a
subfolder split<i>_seed<s>/ and the top level gets summary_runs.csv,
summary_by_share.csv and summary_by_split.csv.

Part-1 metrics per run
----------------------
* false-alarm rate on no-change windows (cross-validated, with upper bound)
* detection rate at each unseen-family share
* dF1: F1 drop of the frozen model vs. no-change windows, paired by window
  (same benign traffic), with a 95% bootstrap CI. Uses labels: evaluation only.
* detection delay in the replay: windows from the arrival of the unseen
  families to the first alarm, plus false alarms before their arrival.

Functions other code can reuse (e.g. the Glue port or the retraining loop)
-------------------------------------------------------------------------
  fit_reference(train_df, features)    -> reference bins (saved as reference.json)
  score_window(reference, window_df)   -> PSI per feature for one window
  calibrate(reference, null_windows)   -> Thresholds (saved as thresholds.json)
  recenter(thresholds, warmup_windows) -> Thresholds adjusted to one stream
  alarms(window_stats, thresholds)     -> which signals fired for one window
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

EPS = 1e-4                      # floor for empty bins, avoids log(0) in PSI
N_BINS = 10                     # decile bins, cut on the training data
FIXED_LEVELS = (0.10, 0.25)     # textbook PSI bands; kept for reference only. Alarms use
                                # thresholds calibrated on no-change windows instead,
                                # because PSI's noise level depends on window size.

# Columns that are identity, metadata or duplicates, never features.
# IDs (IPs, ports) would let a model memorise "this IP = this app" instead of
# learning behaviour; the label columns would hand the model the answer.
ID_COLS = {"Flow ID", "Source IP", "Src IP", "Destination IP", "Dst IP",
           "Source Port", "Src Port", "Destination Port", "Dst Port"}
META_COLS = {"app", "family", "is_adware", "Label", "label", "Timestamp", "app_raw", "family_raw",
             # columns written by the team's clean_data.py (y is the label itself!)
             "app_id", "category", "benign_set", "y", "timestamp", "is_routine",
             # evaluation columns from clean_data.py v2 (minutes_into_capture would leak:
             # adware captures run ~4x longer than benign ones)
             "app_group", "minutes_into_capture", "is_fragment",
             # only adware captures include a reboot, so this would leak the label
             "after_reboot"}
DUP_COLS = {"Fwd Header Length.1"}

# App-level split fractions. Each app goes entirely to ONE part, so the model,
# the calibration and the stream never share an app. Benign is plentiful, so
# more of it goes to cal and stream, where the window budget is tight.
#   train  : fits the model and the PSI reference
#   cal    : no-change windows that set the alarm thresholds and measure FAR
#   stream : traffic replayed during monitoring (plus all unseen-family apps)
ADWARE_FRACS = {"train": 0.50, "cal": 0.35, "stream": 0.15}
BENIGN_FRACS = {"train": 0.20, "cal": 0.50, "stream": 0.30}
PARTS = ("train", "cal", "stream")


# =================================================================== PSI core
def _clean(values) -> np.ndarray:
    """CICFlowMeter output contains inf / NaN (e.g. Flow Bytes/s): drop them."""
    x = pd.to_numeric(pd.Series(values), errors="coerce")
    x = x.replace([np.inf, -np.inf], np.nan).dropna()
    return x.to_numpy(dtype=float)


def _proportions(x: np.ndarray, inner_edges: np.ndarray) -> np.ndarray:
    """Share of rows per bin. Bins: (-inf, e1], (e1, e2], ..., (ek, inf)."""
    idx = np.searchsorted(inner_edges, x, side="left")
    counts = np.bincount(idx, minlength=len(inner_edges) + 1).astype(float)
    return _smooth(counts)


def _smooth(counts: np.ndarray) -> np.ndarray:
    """Counts -> proportions, with empty bins raised to EPS (then renormalised)
    so that ln(A / E) is always defined."""
    p = counts / max(counts.sum(), 1.0)
    p = np.clip(p, EPS, None)
    return p / p.sum()


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """Population Stability Index between two binned distributions.
    PSI = sum over bins of (A - E) * ln(A / E), where E is the training
    (expected) share of each bin and A the new window's (actual) share.
    Every term is >= 0: (A - E) and ln(A / E) always have the same sign.
    0 means identical distributions; larger means more different."""
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def fit_reference(train: pd.DataFrame, features: list[str], n_bins: int = N_BINS) -> dict:
    """Decile bin edges + expected proportions per feature, from TRAINING data only.
    Duplicate edges are merged (np.unique); constant features are skipped."""
    ref = {}
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]        # 0.1, 0.2, ..., 0.9
    # Quantile (not equal-width) bins: flow features are long-tailed, so equal
    # widths would put almost all flows in the first bin.
    for f in features:
        x = _clean(train[f])
        if len(x) == 0:
            continue
        inner = np.unique(np.quantile(x, qs))
        if np.ptp(x) == 0:          # constant feature -> PSI meaningless
            continue
        ref[f] = {"edges": inner.tolist(), "expected": _proportions(x, inner).tolist()}
    return ref


def save_json(obj, path) -> None:
    """Write reference / thresholds so other code (e.g. the Glue job) can load them."""
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2)


def load_reference(path) -> dict:
    """Load a reference.json written by save_json."""
    with open(path) as fh:
        return json.load(fh)


def score_window(ref: dict, window: pd.DataFrame) -> pd.Series:
    """Simple per-feature PSI of one window (reference implementation,
    also what the Glue/Spark port must reproduce)."""
    out = {}
    for f, r in ref.items():
        x = _clean(window[f])
        out[f] = (psi(np.asarray(r["expected"]), _proportions(x, np.asarray(r["edges"])))
                  if len(x) else np.nan)
    return pd.Series(out, dtype=float)


# Fast path used by the experiments: every flow is binned ONCE (bin_indices),
# so a window's PSI is just a bincount over its rows (psi_from_bins). It gives
# exactly the same numbers as score_window (checked by a unit test).
def bin_indices(ref: dict, df: pd.DataFrame) -> np.ndarray:
    """(rows x features) int16 bin index; -1 where the value is NaN/inf (excluded)."""
    out = np.full((len(df), len(ref)), -1, dtype=np.int16)
    for j, (f, r) in enumerate(ref.items()):
        x = pd.to_numeric(df[f], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(x)
        out[ok, j] = np.searchsorted(np.asarray(r["edges"]), x[ok], side="left")
    return out


def psi_from_bins(ref: dict, B: np.ndarray) -> np.ndarray:
    """PSI per feature from pre-computed bin indices B (rows of one window).
    Rows marked -1 (NaN/inf values) are left out, as in score_window."""
    res = np.full(B.shape[1], np.nan)
    for j, r in enumerate(ref.values()):
        col = B[:, j]
        col = col[col >= 0]
        if len(col):
            exp = np.asarray(r["expected"])
            res[j] = psi(exp, _smooth(np.bincount(col, minlength=len(exp)).astype(float)))
    return res


# =================================================================== data prep
def prepare(df: pd.DataFrame, app_col="app", family_col="family", label_col="Label") -> pd.DataFrame:
    """Standardize to columns app / family / is_adware. App ids are made unique
    across families. Benign rows get family = 'benign'."""
    df = df.copy()
    df.columns = df.columns.str.strip()                    # ' Flow Duration' -> 'Flow Duration'
    for c in (app_col, family_col):
        # These are needed to split by app and by family.
        if c not in df.columns:
            raise SystemExit(f"Column '{c}' not found. Use --app-col / --family-col.")
    # Which flows are adware? Raw CICFlowMeter CSVs have a text Label column;
    # clean_data.py writes y (1 = adware); otherwise fall back to the family.
    if label_col in df.columns:
        is_adw = ~df[label_col].astype(str).str.upper().str.contains("BENIGN")
    elif "y" in df.columns:                                # clean_data.py output: y = 1 adware
        is_adw = df["y"].astype(int) == 1
    else:
        is_adw = df[family_col].astype(str).str.lower() != "benign"
    df["app_raw"] = df[app_col].astype(str)
    if "benign_set" in df.columns:                         # clean_data.py: Benign2015/2016/2017
        bs = df["benign_set"].astype(str)
        df["app_raw"] = np.where(bs.str.len() > 0, bs + "/" + df["app_raw"], df["app_raw"])
    df["family_raw"] = df[family_col].astype(str).str.lower()
    # Unique app key, e.g. "dowgin/<app>" or "benign/Benign2016/<app>".
    df["app"] = df["family_raw"] + "/" + df["app_raw"]
    df["family"] = np.where(is_adw, df["family_raw"], "benign")
    df["is_adware"] = is_adw.to_numpy(bool)
    return df


def select_features(df: pd.DataFrame, given: list[str] | None = None) -> list[str]:
    """Feature columns: the explicit list if given, otherwise every numeric
    column that is not an ID, label/metadata or known duplicate column."""
    if given:
        missing = [f for f in given if f not in df.columns]
        if missing:
            raise SystemExit(f"Features not in data: {missing}")
        return given
    excl = ID_COLS | META_COLS | DUP_COLS
    return [c for c in df.select_dtypes("number").columns
            if c not in excl and not c.startswith("_") and c != "is_adware"]


# =================================================================== splits
@dataclass
class Split:
    """One family-holdout split: which flows go where."""
    parts: dict                  # part name -> DataFrame (seen adware + benign)
    unseen: pd.DataFrame         # all flows of unseen families
    seen_families: list
    unseen_families: list


def _assign_apps(apps, fracs: dict, rng) -> dict:
    """Shuffle a list of apps and cut it into consecutive parts with the given
    fractions. Returns {app: part}. Sorting first makes it depend only on the seed."""
    apps = np.sort(np.asarray(apps, dtype=object))
    rng.shuffle(apps)
    cuts = np.floor(np.cumsum(list(fracs.values())) * len(apps) + 0.5).astype(int)
    out, start = {}, 0
    for name, end in zip(fracs, cuts):
        for a in apps[start:end]:
            out[a] = name
        start = end
    return out


def family_holdout_split(df: pd.DataFrame, seen: list[str], unseen: list[str], seed: int = 0) -> Split:
    """Seen families + benign are split by app into train/cal/stream
    (stratified per family). Unseen families go entirely to the stream."""
    overlap = set(seen) & set(unseen)
    if overlap:
        raise SystemExit(f"Families both seen and unseen: {overlap}")
    rng = np.random.default_rng(seed)
    adw = df[df.is_adware]
    assign = {}
    # Split each seen family separately, so every family is represented in
    # train, cal and stream (when it has enough apps).
    for fam in seen:
        apps = adw.loc[adw.family == fam, "app"].unique()
        if len(apps) == 0:
            raise SystemExit(f"Seen family '{fam}' has no flows.")
        if len(apps) < len(PARTS):
            print(f"  note: family '{fam}' has only {len(apps)} apps; some parts get none of it")
        assign.update(_assign_apps(apps, ADWARE_FRACS, rng))
    assign.update(_assign_apps(df.loc[~df.is_adware, "app"].unique(), BENIGN_FRACS, rng))
    part = df["app"].map(assign)
    parts = {p: df[part == p].reset_index(drop=True) for p in PARTS}
    unseen_df = df[df.is_adware & df.family.isin(unseen)].reset_index(drop=True)
    for fam in unseen:
        if not (unseen_df.family == fam).any():
            raise SystemExit(f"Unseen family '{fam}' has no flows.")
    return Split(parts, unseen_df, list(seen), list(unseen))


def split_from_manifest(df: pd.DataFrame, path: str) -> Split:
    """Use the team's shared split manifest (one row per app) so the drift
    monitor, the baseline model and the retraining code all see the same
    train / cal / stream / unseen apps. Columns: app, part, optional family."""
    man = pd.read_csv(path)
    man.columns = man.columns.str.strip().str.lower()
    if not {"app", "part"} <= set(man.columns):
        raise SystemExit("Manifest needs columns 'app' and 'part' (train/cal/stream/unseen).")
    man["part"] = man["part"].astype(str).str.strip().str.lower()
    bad = set(man["part"]) - set(PARTS) - {"unseen"}
    if bad:
        raise SystemExit(f"Unknown parts in manifest: {bad}")
    if "family" in man.columns:
        key_df = df["family_raw"] + "/" + df["app_raw"]
        key_man = man["family"].astype(str).str.lower() + "/" + man["app"].astype(str)
    else:
        if df.groupby("app_raw")["family_raw"].nunique().max() > 1:
            raise SystemExit("App names repeat across families; add a 'family' column to the manifest.")
        key_df, key_man = df["app_raw"], man["app"].astype(str)
    part = key_df.map(dict(zip(key_man, man["part"])))
    if part.isna().any():
        print(f"  note: {df.loc[part.isna(), 'app'].nunique()} apps not in the manifest are ignored")
    parts = {p: df[part == p].reset_index(drop=True) for p in PARTS}
    unseen_df = df[part == "unseen"].reset_index(drop=True)
    if (~unseen_df.is_adware).any():
        raise SystemExit("Manifest marks benign apps as 'unseen'.")
    seen = sorted(set(pd.concat(parts.values()).query("is_adware").family))
    unseen = sorted(set(unseen_df.family))
    if set(seen) & set(unseen):
        raise SystemExit(f"Families both seen and unseen in manifest: {set(seen) & set(unseen)}")
    return Split(parts, unseen_df, seen, unseen)


def write_manifest(split: Split, path) -> None:
    """Save the split as a manifest (app, family, part) that teammates can reuse,
    e.g. to train the frozen model on exactly these train apps."""
    rows = [d[["family_raw", "app_raw"]].drop_duplicates().assign(part=p)
            for p, d in list(split.parts.items()) + [("unseen", split.unseen)]]
    (pd.concat(rows).rename(columns={"family_raw": "family", "app_raw": "app"})
       [["app", "family", "part"]].to_csv(path, index=False))


# =================================================================== pools & windows
class Pool:
    """A set of flows prepared once so windows can be assembled cheaply.

    B         (rows x features) PSI bin index of every flow
    P         model probability that each flow is adware
    y         true label (adware = True); used only to evaluate, never to alarm
    family    family of each flow ("benign" for benign flows)
    app       app key of each flow
    app_rows  for every app, the row positions of its flows (in time order)
    """

    def __init__(self, B, P, y, family, app):
        self.B, self.P, self.y, self.family, self.app = B, P, y, family, app
        self.n = len(P)
        if self.n:
            codes, uniq = pd.factorize(app, sort=True)
            order = np.argsort(codes, kind="stable")
            self.app_rows = np.split(order, np.cumsum(np.bincount(codes))[:-1])
        else:
            self.app_rows = []
        self._chunks = {}                                # chunk size -> per-app list of pieces

    def pieces(self, chunk: int) -> list:
        """Per app: its flows cut into contiguous pieces of <= chunk flows."""
        if chunk not in self._chunks:
            self._chunks[chunk] = [[rows[s:s + chunk] for s in range(0, len(rows), chunk)]
                                   for rows in self.app_rows]
        return self._chunks[chunk]

    @classmethod
    def from_frame(cls, df, ref, score_fn, cap_per_app=None):
        """Build a Pool from a DataFrame: bin every flow and score it with the
        model once. cap_per_app keeps at most that many flows per app, so a
        few very busy apps cannot dominate."""
        if cap_per_app:
            df = df.groupby("app", sort=False).head(cap_per_app)
        df = df.reset_index(drop=True)
        P = score_fn(df) if len(df) else np.zeros(0)
        return cls(bin_indices(ref, df), P, df["is_adware"].to_numpy(bool),
                   df["family"].to_numpy(object), df["app"].to_numpy(object))

    def subset(self, mask):
        """A new Pool with only the rows where mask is True."""
        return Pool(self.B[mask], self.P[mask], self.y[mask], self.family[mask], self.app[mask])

    @property
    def n_apps(self):
        return len(self.app_rows)


class SequentialStream:
    """A pool's flows as shuffled app chunks (contiguous pieces of <= chunk
    flows), concatenated. Many apps interleave in a window, as on a network
    with many phones. Each flow is used at most once, so windows never overlap."""

    def __init__(self, pool: Pool, rng, chunk: int = 200):
        self.pool = pool
        pieces = [p for app in pool.pieces(chunk) for p in app]
        order = rng.permutation(len(pieces))
        self.idx = (np.concatenate([pieces[i] for i in order])
                    if pieces else np.zeros(0, dtype=int))
        self.pos = 0

    def take(self, n: int):
        """Next n row positions, or None when fewer than n flows are left."""
        if n == 0:
            return np.zeros(0, dtype=int)
        if self.pos + n > len(self.idx):
            return None                                  # exhausted
        out = self.idx[self.pos:self.pos + n]
        self.pos += n
        return out


def bootstrap_take(pool: Pool, n: int, rng, chunk: int = 200) -> np.ndarray:
    """Two-stage bootstrap of n flows: (1) resample the pool's apps with
    replacement, (2) draw contiguous app pieces from those apps with
    replacement. Same structure as SequentialStream windows, but windows may
    overlap, so they are only used to set thresholds, never to measure FAR."""
    if n == 0:
        return np.zeros(0, dtype=int)
    per_app = pool.pieces(chunk)
    apps = rng.integers(len(per_app), size=len(per_app))          # stage 1
    pieces = [p for a in apps for p in per_app[a]]
    got, total = [], 0
    while total < n:                                               # stage 2
        p = pieces[rng.integers(len(pieces))]
        got.append(p[:n - total])
        total += len(got[-1])
    return np.concatenate(got)


def window_counts(n: int, adware_share: float, unseen_share: float) -> tuple[int, int, int]:
    """(benign, seen adware, unseen adware) flows in a window. unseen_share is a
    share of the WHOLE window; unseen flows replace seen-adware flows."""
    n_adw = int(round(adware_share * n))
    n_un = int(round(unseen_share * n))
    if n_un > n_adw:                                     # unseen alone exceeds the adware share
        n_adw = n_un
    return n - n_adw, n_adw - n_un, n_un


# =================================================================== signals
@dataclass
class WindowStats:
    """Everything measured on one window."""
    psi: np.ndarray       # signal 1: PSI per feature vs. the reference
    flag_rate: float      # signal 2: share of flows the model calls adware
    uncertain: float      # signal 3: share of flows with confidence < conf
    f1: float             # needs labels: evaluation only, never used for alarms
    recall: float         # needs labels: share of adware flows caught
    n: int                # flows in the window

    @property
    def psi_mean(self):
        return float(np.nanmean(self.psi))


def window_stats(ref: dict, parts, conf: float = 0.8) -> WindowStats:
    """Compute the three signals (and, for evaluation, F1/recall) for one window.
    parts: list of (Pool, row positions) whose rows together form the window."""
    parts = [(pool, ix) for pool, ix in parts if len(ix)]
    B = np.vstack([pool.B[ix] for pool, ix in parts])
    P = np.concatenate([pool.P[ix] for pool, ix in parts])
    y = np.concatenate([pool.y[ix] for pool, ix in parts])
    pred = P >= 0.5                                      # model's adware / benign call
    tp, fp, fn = int((pred & y).sum()), int((pred & ~y).sum()), int((~pred & y).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    return WindowStats(psi_from_bins(ref, B), float(pred.mean()),
                       float((np.maximum(P, 1 - P) < conf).mean()), f1, recall, len(P))


def warm_then_monitor(streams, counts_warm, counts_mon, ref, thr, conf, warmup, max_windows=None):
    """Take `warmup` drift-free windows from the streams, re-center the
    thresholds on them, then yield monitored windows from the same streams.
    Returns (thresholds used, list of monitored WindowStats)."""
    if warmup:
        warm = list(iter_windows(list(zip(streams, counts_warm)), ref, conf, warmup))
        if len(warm) < warmup:
            return thr, []
        thr = recenter(thr, warm)
    return thr, list(iter_windows(list(zip(streams, counts_mon)), ref, conf, max_windows))


def iter_windows(specs, ref, conf, max_windows=None):
    """specs: list of (SequentialStream, flows per window). Yields distinct windows
    until any stream runs out."""
    w = 0
    while max_windows is None or w < max_windows:
        parts = []
        for stream, count in specs:
            ix = stream.take(count)
            if ix is None:
                return
            parts.append((stream.pool, ix))
        yield window_stats(ref, parts, conf)
        w += 1


# =================================================================== calibration
@dataclass
class Thresholds:
    """Alarm thresholds for the three signals (saved as thresholds.json)."""
    psi_feat: dict        # feature -> T_f (q_feat quantile of no-change PSI)
    psi_m: int            # alarm if >= m features exceed T_f
    flag_lo: float        # alarm if the flag rate falls below this ...
    flag_hi: float        # ... or rises above this
    unc_hi: float         # alarm if the uncertain share rises above this
    alpha: float          # target false-alarm rate per window (all signals together)
    n_boot: int           # how many no-change windows the thresholds came from
    # no-change means / std devs, used to re-center thresholds on a stream's warm-up
    psi_null_mean: list = None
    psi_null_sd: list = None
    flag_mean: float = None
    flag_sd: float = None
    unc_mean: float = None
    unc_sd: float = None
    warmup_windows: int = 0


def calibrate(ref: dict, null: list[WindowStats], alpha=0.05, q_feat=0.99) -> Thresholds:
    """Each of the 3 signals gets alpha/3 of the false-alarm budget on the
    bootstrap no-change windows. The PSI rule's m is chosen on the joint count,
    which accounts for correlated features."""
    a = alpha / 3                                        # budget per signal
    PSI = np.vstack([w.psi for w in null])               # (windows x features)
    T = np.nanquantile(PSI, q_feat, axis=0)              # per-feature threshold T_f
    K = (PSI > T).sum(axis=1)                            # features over T_f, per window
    # Smallest m such that ">= m features over T_f" happens in at most a share
    # `a` of no-change windows. Counting jointly handles correlated features.
    m = next((m for m in range(1, PSI.shape[1] + 1) if (K >= m).mean() <= a), PSI.shape[1])
    flags = np.array([w.flag_rate for w in null])
    uncs = np.array([w.uncertain for w in null])
    lo, hi = np.quantile(flags, [a / 2, 1 - a / 2])       # two-sided: a/2 per tail
    return Thresholds(dict(zip(ref, T.tolist())), int(m), float(lo), float(hi),
                      float(np.quantile(uncs, 1 - a)), alpha, len(null),
                      np.nanmean(PSI, axis=0).tolist(), np.nanstd(PSI, axis=0).tolist(),
                      float(flags.mean()), float(flags.std()), float(uncs.mean()), float(uncs.std()))


def recenter(thr: Thresholds, warm: list[WindowStats], z: float = 2.0) -> Thresholds:
    """Warm-up re-centering. The calibration windows give the SPREAD of each
    signal; the stream's own first drift-free windows give its CENTER (which apps
    are in this stream moves the normal level). Each threshold is shifted by
    (warm-up mean - calibration mean) and widened by z standard errors of the
    warm-up mean, because a mean of a few windows is itself noisy."""
    W = len(warm)
    if W == 0:
        return thr
    root = np.sqrt(W)
    PSI = np.vstack([w.psi for w in warm])
    shift = np.nan_to_num(np.nanmean(PSI, axis=0) - np.asarray(thr.psi_null_mean))
    pad = z * np.asarray(thr.psi_null_sd) / root
    # PSI thresholds only move up: a stream that starts closer to the reference
    # than the calibration windows did keeps the original thresholds.
    T = np.asarray(list(thr.psi_feat.values())) + np.maximum(shift, 0) + pad
    f_shift = np.mean([w.flag_rate for w in warm]) - thr.flag_mean
    u_shift = np.mean([w.uncertain for w in warm]) - thr.unc_mean
    f_pad, u_pad = z * thr.flag_sd / root, z * thr.unc_sd / root
    return replace(thr, psi_feat=dict(zip(thr.psi_feat, T.tolist())),
                   flag_lo=thr.flag_lo + f_shift - f_pad, flag_hi=thr.flag_hi + f_shift + f_pad,
                   unc_hi=thr.unc_hi + u_shift + u_pad, warmup_windows=W)


def alarms(w: WindowStats, thr: Thresholds) -> dict:
    """Which signals fire for one window. Returns {"psi", "flag", "uncertain",
    "any": bool, "k": number of features over their PSI threshold}."""
    T = np.asarray(list(thr.psi_feat.values()))
    k = int((w.psi > T).sum())                           # NaN > T is False
    out = {"psi": k >= thr.psi_m,
           "flag": not (thr.flag_lo <= w.flag_rate <= thr.flag_hi),
           "uncertain": w.uncertain > thr.unc_hi}
    out["any"] = any(out.values())
    out["k"] = k
    return out


def cp_upper(k: int, n: int, conf: float = 0.95) -> float:
    """One-sided Clopper-Pearson upper bound for a rate of k/n."""
    if n == 0:
        return float("nan")
    return 1.0 if k >= n else float(beta_dist.ppf(conf, k + 1, n - k))


# =================================================================== model
def model_matrix(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """Same preprocessing for training and scoring: inf/NaN -> -1."""
    X = df[feats].apply(pd.to_numeric, errors="coerce")
    return X.replace([np.inf, -np.inf], np.nan).fillna(-1).astype(np.float32)


def placeholder_model(train: pd.DataFrame, feats: list[str], seed: int, max_rows: int = 200_000):
    """Stand-in Random Forest until frozen model is ready."""
    from sklearn.ensemble import RandomForestClassifier
    if len(train) > max_rows:
        train = train.sample(max_rows, random_state=seed)
    rf = RandomForestClassifier(n_estimators=100, max_depth=20, min_samples_leaf=2,
                                class_weight="balanced", n_jobs=-1, random_state=seed)
    rf.fit(model_matrix(train, feats), train["is_adware"].to_numpy(bool))
    return rf


def make_score_fn(model, feats: list[str], batch: int = 200_000):
    """Wrap any scikit-learn classifier as score(df) -> P(adware) per flow.
    Uses the model's own feature order if it was fitted on a DataFrame, finds
    the adware class among True / 1 / "Adware", and scores in batches to save memory."""
    cols = list(getattr(model, "feature_names_in_", feats))
    classes = list(model.classes_)
    pos = next((classes.index(c) for c in (True, 1, "Adware", "ADWARE", "adware") if c in classes),
               len(classes) - 1)

    def score(df: pd.DataFrame) -> np.ndarray:
        out = [model.predict_proba(model_matrix(df.iloc[s:s + batch], cols))[:, pos]
               for s in range(0, len(df), batch)]
        return np.concatenate(out) if out else np.zeros(0)
    return score


def build_reference(train: pd.DataFrame, feats: list[str], adware_share: float, seed: int) -> dict:
    """Reference distribution with the SAME class mix as the windows (~10% adware);
    otherwise every no-change window would already differ from the reference."""
    ben, adw = train[~train.is_adware], train[train.is_adware]
    n_adw = len(adw)
    n_ben = int(round(n_adw * (1 - adware_share) / adware_share))
    if n_ben > len(ben):
        n_ben = len(ben)
        n_adw = int(round(n_ben * adware_share / (1 - adware_share)))
    sample = pd.concat([ben.sample(n_ben, random_state=seed), adw.sample(n_adw, random_state=seed)])
    return fit_reference(sample, feats)


# =================================================================== experiments
def build_pools(split: Split, ref, score_fn, cap_per_app=None) -> dict:
    """Pools for every part of the split: cal and stream (benign / seen adware
    separately, so windows can mix them at a fixed ratio) and the unseen families."""
    pools = {}
    for p in ("cal", "stream"):
        d = split.parts[p]
        pools[f"{p}_benign"] = Pool.from_frame(d[~d.is_adware], ref, score_fn, cap_per_app)
        pools[f"{p}_seen"] = Pool.from_frame(d[d.is_adware], ref, score_fn, cap_per_app)
    un = Pool.from_frame(split.unseen, ref, score_fn, cap_per_app)
    pools["unseen"] = un
    pools["unseen_by_family"] = {f: un.subset(un.family == f) for f in split.unseen_families}
    return pools


def null_bootstrap(benign: Pool, seen: Pool, ref, n, a, n_boot, conf, rng, chunk) -> list[WindowStats]:
    """n_boot resampled NO-CHANGE windows (benign + seen adware only): the
    distribution the alarm thresholds are calibrated on."""
    nb, ns, _ = window_counts(n, a, 0)
    return [window_stats(ref, [(benign, bootstrap_take(benign, nb, rng, chunk)),
                               (seen, bootstrap_take(seen, ns, rng, chunk))], conf)
            for _ in range(n_boot)]


def _app_folds(pool: Pool, k: int, rng) -> np.ndarray:
    """Fold id per row. Apps are spread over folds family by family, so every
    fold gets apps from as many families as possible."""
    fold_of_app = {}
    fams = pd.Series(pool.family).groupby(pd.Series(pool.app)).first()
    i = 0
    for _, apps in fams.groupby(fams).groups.items():
        apps = np.array(sorted(apps), dtype=object)
        rng.shuffle(apps)
        for app in apps:
            fold_of_app[app] = i % k
            i += 1
    return np.array([fold_of_app[a] for a in pool.app])


def cross_validated_far(pools, ref, n, a, conf, seed, chunk, k, n_boot, alpha, q_feat,
                        warmup: int = 0) -> pd.DataFrame:
    """App-grouped K-fold: fit thresholds on k-1 folds (bootstrap), count alarms
    on distinct no-change windows of the held-out fold."""
    rng = np.random.default_rng(seed)
    cb, cs = pools["cal_benign"], pools["cal_seen"]
    fb, fs = _app_folds(cb, k, rng), _app_folds(cs, k, rng)
    nb, ns, _ = window_counts(n, a, 0)
    rows = []
    for f in range(k):
        # thresholds from the other folds' apps ...
        thr = calibrate(ref, null_bootstrap(cb.subset(fb != f), cs.subset(fs != f), ref, n, a,
                                            n_boot, conf, rng, chunk), alpha, q_feat)
        # ... tested on non-overlapping windows of this fold's apps
        streams = [SequentialStream(cb.subset(fb == f), rng, chunk),
                   SequentialStream(cs.subset(fs == f), rng, chunk)]
        thr_f, ws = warm_then_monitor(streams, [nb, ns], [nb, ns], ref, thr, conf, warmup)
        for i, w in enumerate(ws):
            al = alarms(w, thr_f)
            rows.append({"fold": f, "window": i, "psi_k": al["k"], "psi_mean": w.psi_mean,
                         "flag_rate": w.flag_rate, "uncertain": w.uncertain,
                         **{f"alarm_{s}": al[s] for s in ("psi", "flag", "uncertain", "any")}})
    return pd.DataFrame(rows)


def _summarize(ws: list[WindowStats], thr) -> dict:
    """Share of windows on which each signal fired, plus mean signal values and
    mean F1/recall, for a list of windows."""
    al = [alarms(w, thr) for w in ws]
    n = len(ws)
    out = {"windows": n}
    for s in ("psi", "flag", "uncertain", "any"):
        out[f"det_{s}"] = sum(x[s] for x in al) / n if n else np.nan
    out.update({"mean_k": np.mean([x["k"] for x in al]) if n else np.nan,
                "psi_mean": np.mean([w.psi_mean for w in ws]) if n else np.nan,
                "flag_rate": np.mean([w.flag_rate for w in ws]) if n else np.nan,
                "uncertain": np.mean([w.uncertain for w in ws]) if n else np.nan,
                "f1": np.nanmean([w.f1 for w in ws]) if n else np.nan,
                "adware_recall": np.nanmean([w.recall for w in ws]) if n else np.nan})
    return out


def detection_curve(pools, ref, thr, n, a, shares, conf, seed, max_windows, chunk, warmup: int = 0):
    """Detection rate per unseen share. Every share level restarts the streams
    with the same seed, so window i has the SAME benign traffic at every level
    (paired windows, used by delta_f1). Returns (summary, per-window table)."""
    rows, per_window = [], []
    for u in shares:
        rng = np.random.default_rng(seed)
        nb, ns, nu = window_counts(n, a, u)
        streams = [SequentialStream(pools["stream_benign"], rng, chunk),
                   SequentialStream(pools["stream_seen"], rng, chunk),
                   SequentialStream(pools["unseen"], rng, chunk)]
        thr_u, ws = warm_then_monitor(streams, list(window_counts(n, a, 0)), [nb, ns, nu],
                                      ref, thr, conf, warmup, max_windows)
        rows.append({"unseen_share": u, **_summarize(ws, thr_u)})
        for i, w in enumerate(ws):
            al = alarms(w, thr_u)
            per_window.append({"unseen_share": u, "window": i, "f1": w.f1, "adware_recall": w.recall,
                               "flag_rate": w.flag_rate, "uncertain": w.uncertain, "psi_k": al["k"],
                               **{f"alarm_{s}": al[s] for s in ("psi", "flag", "uncertain", "any")}})
    return pd.DataFrame(rows), pd.DataFrame(per_window)


def delta_f1(per_window: pd.DataFrame, n_boot: int = 2000, seed: int = 0, conf: float = 0.95) -> pd.DataFrame:
    """Performance drift of the frozen model: dF1(u) = F1 at unseen share u minus
    F1 at share 0, paired by window (same benign traffic). 95% CI by resampling
    window pairs. Needs labels: evaluation only, never an alarm input."""
    rng = np.random.default_rng(seed)
    base = per_window[per_window.unseen_share == 0].set_index("window")
    rows = []
    for u, g in per_window[per_window.unseen_share > 0].groupby("unseen_share"):
        g = g.set_index("window")
        common = base.index.intersection(g.index)
        d = (g.loc[common, "f1"] - base.loc[common, "f1"]).dropna().to_numpy()
        dr = (g.loc[common, "adware_recall"] - base.loc[common, "adware_recall"]).dropna().to_numpy()
        if len(d) == 0:
            continue
        boots = rng.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
        lo, hi = np.quantile(boots, [(1 - conf) / 2, 1 - (1 - conf) / 2])
        rows.append({"unseen_share": u, "paired_windows": len(d),
                     "f1_base": float(base.loc[common, "f1"].mean()), "f1": float(g.loc[common, "f1"].mean()),
                     "delta_f1": float(d.mean()), "ci_lo": float(lo), "ci_hi": float(hi),
                     "significant_drop": bool(hi < 0), "delta_recall": float(dr.mean()) if len(dr) else np.nan})
    return pd.DataFrame(rows)


def detection_delay(rep: pd.DataFrame, window: int) -> dict:
    """From a replay: false alarms before the unseen families arrive, and how many
    windows after their arrival the first alarm fires. 'evaluated' is False when
    the stream ran out before any post-arrival window (then nothing can be said:
    not a miss); 'detected' is only meaningful when evaluated."""
    alarm_col = rep["alarm_any"] if "alarm_any" in rep else pd.Series(dtype=bool)
    base = {"onset_window": np.nan, "pre_onset_windows": len(rep),
            "pre_onset_alarms": int(alarm_col.sum()), "evaluated": False, "detected": False,
            "delay_windows": np.nan, "delay_flows": np.nan,
            "f1_before": float(rep["f1"].mean()) if len(rep) else np.nan, "f1_after": np.nan}
    if rep.empty or not (rep.unseen_share > 0).any():
        return base
    onset = int(rep.loc[rep.unseen_share > 0, "window"].min())
    pre, post = rep[rep.window < onset], rep[rep.window >= onset]
    if "phase" in rep:                                   # warm-up windows are not monitored
        pre = pre[pre.phase == "monitor"]
    hits = post.loc[post.alarm_any, "window"]
    delay = int(hits.min() - onset) if len(hits) else np.nan
    return {"onset_window": onset, "pre_onset_windows": len(pre), "pre_onset_alarms": int(pre.alarm_any.sum()),
            "evaluated": True, "detected": bool(len(hits)),
            "delay_windows": delay, "delay_flows": delay * window if len(hits) else np.nan,
            "f1_before": float(pre.f1.mean()) if len(pre) else np.nan,
            "f1_after": float(post.f1.mean()) if len(post) else np.nan}


def per_family(pools, ref, thr, n, a, share, conf, seed, max_windows, chunk, warmup: int = 0) -> pd.DataFrame:
    """Detection rate when ONE unseen family makes up `share` of each window,
    for every unseen family, next to the model's recall on that family."""
    rows = []
    for fam, pool in pools["unseen_by_family"].items():
        rng = np.random.default_rng(seed)
        nb, ns, nu = window_counts(n, a, share)
        streams = [SequentialStream(pools["stream_benign"], rng, chunk),
                   SequentialStream(pools["stream_seen"], rng, chunk),
                   SequentialStream(pool, rng, chunk)]
        thr_f, ws = warm_then_monitor(streams, list(window_counts(n, a, 0)), [nb, ns, nu],
                                      ref, thr, conf, warmup, max_windows)
        s = _summarize(ws, thr_f)
        rows.append({"family": fam, "apps": pool.n_apps, "flows": pool.n,
                     "model_recall": float((pool.P >= 0.5).mean()),
                     **{k: s[k] for k in ("windows", "det_any", "det_psi", "det_flag",
                                          "det_uncertain", "mean_k", "psi_mean", "f1")}})
    return pd.DataFrame(rows)


def replay(pools, ref, thr, n, a, schedule, conf, seed, chunk, warmup: int = 0) -> pd.DataFrame:
    """One continuous stream (no flow reused) following a schedule of
    (unseen_share, number of windows). Data for the accuracy-over-time chart (D4).
    The first `warmup` windows (must be drift-free) only re-center the thresholds;
    they raise no alarms and are marked phase='warmup'."""
    if warmup and (schedule[0][0] != 0 or schedule[0][1] <= warmup):
        raise SystemExit(f"--replay must start with more than {warmup} drift-free windows "
                         f"(share 0) when --warmup {warmup} is used.")
    rng = np.random.default_rng(seed)
    sb = SequentialStream(pools["stream_benign"], rng, chunk)
    ss = SequentialStream(pools["stream_seen"], rng, chunk)
    su = SequentialStream(pools["unseen"], rng, chunk)
    rows, w, warm = [], 0, []
    for u, count in schedule:
        nb, ns, nu = window_counts(n, a, u)
        for _ in range(count):
            got = next(iter_windows([(sb, nb), (ss, ns), (su, nu)], ref, conf, 1), None)
            if got is None:
                print(f"  note: replay stopped at window {w}: stream pool exhausted")
                return pd.DataFrame(rows)
            if w < warmup:                               # warm-up: observe, never alarm
                warm.append(got)
                if len(warm) == warmup:
                    thr = recenter(thr, warm)
                al = {"k": 0, "psi": False, "flag": False, "uncertain": False, "any": False}
            else:
                al = alarms(got, thr)
            rows.append({"window": w, "phase": "warmup" if w < warmup else "monitor",
                         "unseen_share": u, "psi_k": al["k"], "psi_mean": got.psi_mean,
                         "flag_rate": got.flag_rate, "uncertain": got.uncertain,
                         **{f"alarm_{s}": al[s] for s in ("psi", "flag", "uncertain", "any")},
                         "f1": got.f1, "adware_recall": got.recall})
            w += 1
    return pd.DataFrame(rows)


# =================================================================== synthetic data
SYN_FEATURES = ["Flow Duration", "Total Fwd Packets", "Total Length of Fwd Packets", "Flow IAT Mean",
                "Fwd Packet Length Mean", "Bwd Packet Length Mean", "Init_Win_bytes_forward", "Flow Packets/s"]

# Synthetic demo data. Each family is the benign distribution shifted on a few
# features (feature index -> shift in latent std units). The unseen families
# are built to cover different cases, so the demo shows how each signal reacts.
SYN_FAMILIES = {
    # seen
    "syn_a": {0: 2.5, 1: 2.2}, "syn_b": {1: -2.3, 2: 2.4}, "syn_c": {2: 2.2, 3: -2.5},
    "syn_d": {0: -2.4, 3: 2.3}, "syn_e": {0: 1.8, 1: 1.8, 2: 1.8},
    # unseen
    "syn_f": {0: 2.4, 1: 2.3},          # like a seen family -> model catches it, little drift
    "syn_g": {4: 2.8, 5: -2.5},         # differs on features no seen family used
    "syn_h": {2: 2.3, 6: 2.6},          # half familiar, half new
    "syn_i": {6: -3.0, 7: 3.0},         # strongly novel
    "syn_j": {0: 0.6, 1: 0.6},          # almost benign-looking
}
SYN_SEEN = ["syn_a", "syn_b", "syn_c", "syn_d", "syn_e"]
SYN_UNSEEN = ["syn_f", "syn_g", "syn_h", "syn_i", "syn_j"]

# The 10 CIC-AndMal2017 adware families and 5 seen/unseen splits chosen so the
# seen families hold ~50% of adware flows, and every family is unseen 2-3 times.
CIC_FAMILIES = ["dowgin", "ewind", "feiwo", "gooligan", "kemoge",
                "koodous", "mobidash", "selfmite", "shuanet", "youmi"]
BALANCED_SEEN = [
    ["feiwo", "ewind", "dowgin", "shuanet", "mobidash"],
    ["gooligan", "kemoge", "youmi", "mobidash", "selfmite"],
    ["gooligan", "ewind", "youmi", "mobidash", "selfmite"],
    ["gooligan", "shuanet", "youmi", "koodous", "selfmite"],
    ["feiwo", "ewind", "dowgin", "kemoge", "koodous"],
]


def balanced_splits(families: list[str]) -> list[tuple[list, list]]:
    """The 5 balanced splits for CIC data; for other family sets (e.g. the
    synthetic demo) 5 random 5/5 splits, the first one being the given order."""
    fams = sorted(families)
    if set(fams) == set(CIC_FAMILIES):
        return [(s, [f for f in CIC_FAMILIES if f not in s]) for s in BALANCED_SEEN]
    rng = np.random.default_rng(0)
    out = [(fams[:len(fams) // 2], fams[len(fams) // 2:])]
    while len(out) < 5:
        perm = list(rng.permutation(fams))
        s = sorted(perm[:len(fams) // 2])
        if all(s != o[0] for o in out):
            out.append((s, [f for f in fams if f not in s]))
    return out


def load_splits_file(path: str) -> list[tuple[list, list]]:
    """CSV with columns split, family, role (seen/unseen)."""
    t = pd.read_csv(path)
    t.columns = t.columns.str.strip().str.lower()
    t["family"] = t["family"].astype(str).str.strip().str.lower()
    t["role"] = t["role"].astype(str).str.strip().str.lower()
    return [(sorted(g.loc[g.role == "seen", "family"]), sorted(g.loc[g.role == "unseen", "family"]))
            for _, g in t.groupby("split", sort=True)]


def synthetic_flows(seed: int = 0, benign_apps: int = 1700) -> pd.DataFrame:
    """Fake CIC-like flows with app-level random effects, so flows of one app
    resemble each other (as in real captures)."""
    rng = np.random.default_rng(seed)
    F = len(SYN_FEATURES)
    # (family, latent mean, number of apps, typical flows per app)
    groups = [("benign", np.zeros(F), benign_apps, 600)]   # real: ~709 flows/app
    for fam, shifts in SYN_FAMILIES.items():
        mu = np.zeros(F)
        for j, s in shifts.items():
            mu[j] = s
        groups.append((fam, mu, int(rng.integers(4, 16)), 3500))   # real: ~4,000 flows/app
    frames = []
    for fam, mu, n_apps, typical in groups:
        for a in range(n_apps):
            n = int(np.clip(rng.lognormal(np.log(typical), 0.6), 100, 15000))
            # latent = family mean + per-app offset (apps differ) + per-flow noise
            z = mu + rng.normal(0, 0.5, F) + rng.normal(0, 1, (n, F))
            win = np.select([z[:, 6] < -0.5, z[:, 6] < 0.7], [14600, 29200], 65535)
            pps = np.exp(z[:, 7] + 3)
            pps[rng.random(n) < 0.001] = np.inf          # exercises inf handling
            frames.append(pd.DataFrame({
                SYN_FEATURES[0]: np.exp(z[:, 0] + 9), SYN_FEATURES[1]: np.round(np.exp(0.5 * z[:, 1] + 2)),
                SYN_FEATURES[2]: np.exp(z[:, 2] + 6), SYN_FEATURES[3]: np.exp(z[:, 3] + 10),
                SYN_FEATURES[4]: 300 + 80 * z[:, 4], SYN_FEATURES[5]: 500 + 120 * z[:, 5],
                SYN_FEATURES[6]: win, SYN_FEATURES[7]: pps,
                "app": f"app{a:04d}", "family": fam,
                "Label": "BENIGN" if fam == "benign" else f"ADWARE_{fam.upper()}"}))
    return pd.concat(frames, ignore_index=True)


# =================================================================== main
def _parse_list(s):
    """'a, B ,c' -> ['a', 'b', 'c']; None stays None."""
    return [x.strip().lower() for x in s.split(",") if x.strip()] if s else None


def _parse_schedule(s):
    """'0:10,0.05:10' -> [(0.0, 10), (0.05, 10)]: (unseen share, number of windows)."""
    return [(float(u), int(c)) for u, c in (seg.split(":") for seg in s.split(","))]


def _fmt(df: pd.DataFrame) -> str:
    """Print a table with 3 decimals."""
    return df.to_string(index=False, float_format=lambda v: f"{v:.3f}")


def run_one(df: pd.DataFrame, split: Split, feats, args, model=None, seed: int = 0,
            out_dir=None, verbose: bool = True) -> dict:
    """One full Part-1 experiment for one family split and one seed.
    Writes per-run files to out_dir and returns a one-row summary."""
    log = print if verbose else (lambda *a, **k: None)
    out = Path(out_dir or args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n, a = args.window, args.adware_share
    t0 = time.time()

    unseen = split.unseen_families
    write_manifest(split, out / "manifest.csv")
    log("== Split (by app) ==  (written to manifest.csv)")
    for p, d in split.parts.items():
        log(f"  {p:9s} benign {d[~d.is_adware].app.nunique():5d} apps {(~d.is_adware).sum():9,d} flows"
            f" | seen adware {d[d.is_adware].app.nunique():3d} apps {d.is_adware.sum():8,d} flows")
    log(f"  unseen    adware {split.unseen.app.nunique():3d} apps {len(split.unseen):8,d} flows "
        f"({', '.join(unseen)})")

    # ---- model, PSI reference and pre-scored pools
    train = split.parts["train"]
    if model is None:
        log("\n== Model == placeholder Random Forest (swap in the frozen baseline with --model)")
        model = placeholder_model(train, feats, seed)
    else:
        log("\n== Model == loaded from --model")
    score_fn = make_score_fn(model, feats)
    ref = build_reference(train, feats, a, seed)
    save_json(ref, out / "reference.json")
    pools = build_pools(split, ref, score_fn, args.cap_per_app)
    cb, cs = pools["cal_benign"], pools["cal_seen"]
    recall_seen, fpr = float(np.mean(cs.P >= 0.5)), float(np.mean(cb.P >= 0.5))
    log(f"  on cal apps: seen-adware recall {recall_seen:.3f}, benign false-positive rate {fpr:.3f}")
    log(f"  PSI features used: {len(ref)} / {len(feats)}")

    # ---- final thresholds: bootstrap no-change windows from ALL cal apps
    if args.n_boot * args.alpha / 6 < 5:
        print(f"  WARNING: --n-boot {args.n_boot} leaves < 5 bootstrap windows in each alarm tail "
              f"(alpha/6 = {args.alpha / 6:.2%}); thresholds will be noisy. Use >= "
              f"{math.ceil(30 / args.alpha)}.")
    rng = np.random.default_rng(seed)
    null = null_bootstrap(cb, cs, ref, n, a, args.n_boot, args.conf, rng, args.chunk)
    thr = calibrate(ref, null, args.alpha, args.q_feat)
    save_json(asdict(thr), out / "thresholds.json")
    log(f"\n== Calibration == {args.n_boot} bootstrap no-change windows of {n:,} flows "
        f"({a:.0%} adware) from {cb.n_apps} benign + {cs.n_apps} seen-adware cal apps, "
        f"alpha = {args.alpha:.0%} split over 3 signals")
    log(f"  PSI rule   : alarm if >= {thr.psi_m} of {len(ref)} features exceed their T_f "
        f"(T_f median {np.median(list(thr.psi_feat.values())):.4f})")
    log(f"  flag rate  : alarm outside [{thr.flag_lo:.4f}, {thr.flag_hi:.4f}]")
    log(f"  uncertainty: alarm above {thr.unc_hi:.4f}")

    # ---- false-alarm rate: app-grouped K-fold on distinct no-change windows
    far = cross_validated_far(pools, ref, n, a, args.conf, seed, args.chunk, args.folds,
                              args.n_boot, args.alpha, args.q_feat, args.warmup)
    far.to_csv(out / "far_windows.csv", index=False)
    W = len(far)
    log(f"\n== False-alarm rate == {W} distinct no-change windows, "
        f"{args.folds}-fold cross-validation by app"
        + (f", thresholds re-centered on {args.warmup} warm-up windows per fold" if args.warmup else ""))
    rows = []
    for s in ("psi", "flag", "uncertain", "any"):
        k = int(far[f"alarm_{s}"].sum()) if W else 0
        rows.append({"signal": s, "alarms": k, "rate": k / W if W else np.nan, "upper95": cp_upper(k, W)})
    log(_fmt(pd.DataFrame(rows)))
    need = math.ceil(-math.log(0.05) / args.alpha)     # zero alarms needed to certify alpha
    up, k_any = rows[-1]["upper95"], rows[-1]["alarms"]
    if up <= args.alpha:
        log(f"  -> FAR <= {args.alpha:.0%} certified (95% upper bound {up:.3f}).")
    elif W < need:
        log(f"  -> cannot certify FAR <= {args.alpha:.0%}: upper bound {up:.3f}. Even with zero "
            f"alarms that needs >= {need} distinct windows (have {W}); smaller windows give more.")
    else:
        log(f"  -> cannot certify FAR <= {args.alpha:.0%}: {k_any} alarms in {W} windows, "
            f"upper bound {up:.3f}.")

    # ---- detection rate vs unseen share (stream apps + unseen families)
    shares = [float(x) for x in args.shares.split(",")]
    if 0.0 not in shares:
        shares = [0.0] + shares                          # needed as the baseline for dF1
    curve, per_window = detection_curve(pools, ref, thr, n, a, shares, args.conf, seed,
                                        args.max_windows, args.chunk, args.warmup)
    curve.to_csv(out / "detection_curve.csv", index=False)
    per_window.to_csv(out / "detection_windows.csv", index=False)
    log(f"\n== Detection rate vs unseen-family share of the window == "
        f"(share 0 = negative control on stream apps)")
    log(_fmt(curve[["unseen_share", "windows", "det_any", "det_psi", "det_flag", "det_uncertain",
                    "mean_k", "flag_rate", "uncertain", "f1", "adware_recall"]]))

    # ---- accuracy drop of the frozen model (labels: evaluation only)
    dfl = delta_f1(per_window, seed=seed)
    dfl.to_csv(out / "delta_f1.csv", index=False)
    log("\n== Accuracy drop (dF1 vs share 0, paired windows, 95% CI) ==")
    log(_fmt(dfl) if len(dfl) else "  (not enough windows)")

    # ---- detection per unseen family
    fam = per_family(pools, ref, thr, n, a, args.family_share, args.conf, seed, args.max_windows,
                     args.chunk, args.warmup)
    fam.to_csv(out / "per_family.csv", index=False)
    log(f"\n== Per unseen family (share {args.family_share:.0%} of window) ==")
    log(_fmt(fam))

    # ---- one continuous replay: delay and false alarms before the arrival
    rep = replay(pools, ref, thr, n, a, _parse_schedule(args.replay), args.conf, seed, args.chunk,
                 args.warmup)
    rep.to_csv(out / "replay.csv", index=False)
    dly = detection_delay(rep, n)
    log(f"\n== Replay == {len(rep)} windows ({args.replay}); unseen families arrive at window "
        f"{dly['onset_window']}")
    log(f"  false alarms before arrival: {dly['pre_onset_alarms']} / {dly['pre_onset_windows']} windows")
    if not dly["evaluated"]:
        log("  detection delay: not evaluated (stream ran out before the unseen families arrived)")
    else:
        log(f"  detection delay: " + (f"{dly['delay_windows']} windows ({dly['delay_flows']:,} flows) after arrival"
                                      if dly["detected"] else "never detected"))
    if len(rep):
        log(_fmt(rep.groupby("unseen_share", sort=False).agg(
            windows=("window", "size"), alarm_rate=("alarm_any", "mean"), f1=("f1", "mean"),
            adware_recall=("adware_recall", "mean"), flag_rate=("flag_rate", "mean")).reset_index()))
    log(f"\nOutputs in {out.resolve()}  ({time.time() - t0:.0f}s)")

    # ---- one-row summary used by run_many
    summary = {"seen": ",".join(split.seen_families), "unseen": ",".join(unseen),
               "seed": seed, "warmup": args.warmup, "model_recall_seen": recall_seen, "benign_fpr": fpr,
               "psi_features": len(ref), "psi_m": thr.psi_m,
               "far_windows": W, "far_alarms": k_any, "far_rate": k_any / W if W else np.nan,
               "far_upper95": up, "far_certified": bool(up <= args.alpha),
               **{k: v for k, v in dly.items()}}
    for _, r in curve.iterrows():
        summary[f"det_any@{r.unseen_share:g}"] = r.det_any
        summary[f"f1@{r.unseen_share:g}"] = r.f1
    for _, r in dfl.iterrows():
        summary[f"dF1@{r.unseen_share:g}"] = r.delta_f1
        summary[f"dF1_sig@{r.unseen_share:g}"] = r.significant_drop
    return summary


def run(df: pd.DataFrame, seen, unseen, feats, args, model=None, split=None) -> dict:
    """Single verbose run (one split, one seed)."""
    if split is None:
        split = family_holdout_split(df, seen, unseen, args.seed)
    return run_one(df, split, feats, args, model, args.seed, args.out_dir, verbose=True)


def run_many(df: pd.DataFrame, splits: list, feats, args, seeds: list[int], models=None) -> pd.DataFrame:
    """Part 1 over several family splits x seeds. splits: list of (seen, unseen)
    family lists, or ready Split objects (from manifests; the app assignment is
    then fixed and seeds only change model/bootstrap/stream order)."""
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0, rows = time.time(), []
    print(f"== {len(splits)} family splits x {len(seeds)} seeds = {len(splits) * len(seeds)} runs ==")
    for i, sp in enumerate(splits, 1):
        for s in seeds:
            split = sp if isinstance(sp, Split) else family_holdout_split(df, sp[0], sp[1], s)
            model = models[i - 1] if models else None
            r = run_one(df, split, feats, args, model, s, out / f"split{i}_seed{s}", verbose=False)
            r = {"split": i, **r}
            rows.append(r)
            u = args.family_share
            far_txt = "certified" if r["far_certified"] else "upper %.3f" % r["far_upper95"]
            delay_txt = (str(r["delay_windows"]) if r["detected"] else "missed") if r["evaluated"] \
                else "n/a (stream too short)"
            print(f"  split {i} seed {s}: FAR {r['far_alarms']}/{r['far_windows']} ({far_txt})"
                  f" | detect@{u:g} {r.get('det_any@%g' % u, np.nan):.2f}"
                  f" | dF1@{u:g} {r.get('dF1@%g' % u, np.nan):+.3f}"
                  f" | delay {delay_txt}  [unseen: {r['unseen']}]")
    runs = pd.DataFrame(rows)
    runs.to_csv(out / "summary_runs.csv", index=False)

    # ---- aggregate
    shares = sorted({float(c.split("@")[1]) for c in runs.columns if c.startswith("det_any@")})
    agg = []
    for u in shares:
        det = runs[f"det_any@{u:g}"]
        d = runs.get(f"dF1@{u:g}")
        sig = runs.get(f"dF1_sig@{u:g}")
        agg.append({"unseen_share": u, "detect_mean": det.mean(), "detect_std": det.std(),
                    "detect_min": det.min(), "detect_max": det.max(),
                    "dF1_mean": d.mean() if d is not None else np.nan,
                    "dF1_std": d.std() if d is not None else np.nan,
                    "runs_sig_drop": int(sig.sum()) if sig is not None else np.nan})
    by_share = pd.DataFrame(agg)
    by_share.to_csv(out / "summary_by_share.csv", index=False)
    by_split = runs.groupby("split").agg(
        unseen=("unseen", "first"), far_rate=("far_rate", "mean"), certified=("far_certified", "sum"),
        detect=(f"det_any@{args.family_share:g}", "mean"), dF1=(f"dF1@{args.family_share:g}", "mean"),
        delay=("delay_windows", "mean"),
        missed=("detected", lambda x: int((~x.astype(bool) & runs.loc[x.index, "evaluated"].astype(bool)).sum())),
        not_evaluated=("evaluated", lambda x: int((~x.astype(bool)).sum())),
        recall_seen=("model_recall_seen", "mean")).reset_index()
    by_split.to_csv(out / "summary_by_split.csv", index=False)

    print("\n== Summary across all runs ==")
    print(f"  false-alarm rate (CV, no-change windows): mean {runs.far_rate.mean():.3f}, "
          f"max {runs.far_rate.max():.3f}; certified <= {args.alpha:.0%} in "
          f"{int(runs.far_certified.sum())}/{len(runs)} runs")
    print(f"  false alarms in replay before arrival: {int(runs.pre_onset_alarms.sum())} / "
          f"{int(runs.pre_onset_windows.sum())} windows")
    ev = runs[runs.evaluated.astype(bool)]
    det = ev[ev.detected.astype(bool)]
    if len(ev) < len(runs):
        print(f"  replay too short to reach the unseen families in {len(runs) - len(ev)} run(s) "
              f"(not counted); shorten --replay or use smaller --window")
    print(f"  detected in replay: {len(det)}/{len(ev)} evaluated runs; delay median "
          f"{det.delay_windows.median() if len(det) else float('nan'):.1f} windows, "
          f"max {det.delay_windows.max() if len(det) else float('nan'):.0f}")
    print("\n  By unseen share (mean over runs):")
    print(_fmt(by_share))
    print(f"\n  By split (share {args.family_share:g}):")
    print(_fmt(by_split))
    print(f"\nOutputs in {out.resolve()}  ({time.time() - t0:.0f}s)")
    return runs


def main() -> None:
    """Command line: read data, choose the split(s) and model(s), then run."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flows", help="cleaned flow CSV/Parquet (omit for synthetic demo)")
    ap.add_argument("--app-col", default="app")
    ap.add_argument("--family-col", default="family")
    ap.add_argument("--label-col", default="Label")
    ap.add_argument("--manifest", help="shared split manifest CSV (app, family, part); "
                                       "comma-separate several for several splits. "
                                       "Overrides --seen/--unseen/--splits")
    ap.add_argument("--splits", help="'balanced' = the 5 size-balanced family splits, or a CSV "
                                     "(split, family, role=seen/unseen)")
    ap.add_argument("--seeds", help="comma-separated seeds, e.g. 0,1,2 (default: --seed only)")
    ap.add_argument("--seen", help="comma-separated seen families")
    ap.add_argument("--unseen", help="comma-separated unseen families")
    ap.add_argument("--drop-routine", action="store_true",
                    help="drop flows marked is_routine by clean_data.py (DNS, router, multicast)")
    ap.add_argument("--features", help="comma-separated feature list (default: all numeric)")
    ap.add_argument("--model", help="joblib file of the frozen baseline model")
    ap.add_argument("--window", type=int, default=10_000)
    ap.add_argument("--adware-share", type=float, default=0.10)
    ap.add_argument("--shares", default="0,0.01,0.03,0.05,0.10")
    ap.add_argument("--family-share", type=float, default=0.05)
    ap.add_argument("--replay", default="0:10,0.05:10,0.10:10", help="share:windows,...")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--q-feat", type=float, default=0.99)
    ap.add_argument("--n-boot", type=int, default=1000,
                    help="bootstrap no-change windows; keep n_boot * alpha / 6 >= 5")
    ap.add_argument("--conf", type=float, default=0.8, help="confidence below this = uncertain")
    ap.add_argument("--chunk", type=int, default=200,
                    help="contiguous flows per app piece; smaller = more apps mixed per window")
    ap.add_argument("--warmup", type=int, default=0,
                    help="drift-free windows at the start of each stream used to re-center "
                         "the thresholds (0 = off). The --replay schedule must start with more "
                         "share-0 windows than this")
    ap.add_argument("--folds", type=int, default=3,
                    help="app-grouped folds for the FAR estimate. 3 keeps ~5 seen-adware apps "
                         "per held-out fold, close to the stream pool (~7 apps)")
    ap.add_argument("--cap-per-app", type=int, default=None)
    ap.add_argument("--max-windows", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="psi_out")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else [args.seed]
    manifests = [m.strip() for m in args.manifest.split(",")] if args.manifest else []
    model_paths = [m.strip() for m in args.model.split(",")] if args.model else []

    # ---- data
    if args.flows:
        raw = pd.read_parquet(args.flows) if args.flows.endswith(".parquet") else pd.read_csv(args.flows, low_memory=False)
        if "app_id" in raw.columns and args.app_col == "app" and "app" not in raw.columns:
            args.app_col = "app_id"                        # clean_data.py output
        if args.drop_routine:
            if "is_routine" not in raw.columns:
                raise SystemExit("--drop-routine needs an 'is_routine' column (from clean_data.py).")
            before = len(raw)
            raw = raw[~raw["is_routine"].astype(bool)]
            print(f"--drop-routine: removed {before - len(raw):,} routine flows (DNS etc.), "
                  f"{len(raw):,} left\n")
        df = prepare(raw, args.app_col, args.family_col, args.label_col)
        feats = select_features(df, [f.strip() for f in args.features.split(",")] if args.features else None)
    else:
        print("No --flows given -> synthetic demo (fake families)\n")
        df = prepare(synthetic_flows(args.seed))
        feats = SYN_FEATURES
    fams = sorted(df.loc[df.is_adware, "family"].unique())

    # ---- which splits
    if manifests:
        splits = [split_from_manifest(df, m) for m in manifests]
    elif args.splits:
        if args.splits.lower() != "balanced" and not Path(args.splits).exists():
            raise SystemExit(f"--splits: '{args.splits}' is neither 'balanced' nor an existing CSV file.")
        splits = balanced_splits(fams) if args.splits.lower() == "balanced" else load_splits_file(args.splits)
        for s, u in splits:
            missing = set(s + u) - set(fams)
            if missing:
                raise SystemExit(f"Families in --splits not found in the data: {missing}")
    else:
        seen, unseen = _parse_list(args.seen), _parse_list(args.unseen)
        if not args.flows and not seen and not unseen:
            seen, unseen = SYN_SEEN, SYN_UNSEEN
        if not seen or not unseen:
            perm = list(np.random.default_rng(args.seed).permutation(fams))
            seen = seen or [f for f in perm if f not in (unseen or [])][:len(fams) // 2]
            unseen = unseen or [f for f in fams if f not in seen]
        splits = [(seen, unseen)]

    # ---- which models
    models = None
    if model_paths:
        import joblib
        if len(model_paths) != len(splits):
            raise SystemExit(f"--model needs one file per split ({len(splits)}), got {len(model_paths)}.")
        models = [joblib.load(p) for p in model_paths]
        if not manifests:
            print("WARNING: --model without --manifest. Each model must have been trained on exactly\n"
                  "         its split's train apps, or cal/stream apps leak into its training data.\n")

    # ---- one verbose run, or many runs with a summary
    if len(splits) == 1 and len(seeds) == 1:
        sp = splits[0]
        args.seed = seeds[0]
        if isinstance(sp, Split):
            run(df, None, None, feats, args, models[0] if models else None, sp)
        else:
            run(df, sp[0], sp[1], feats, args, models[0] if models else None)
    else:
        run_many(df, splits, feats, args, seeds, models)


if __name__ == "__main__":
    main()

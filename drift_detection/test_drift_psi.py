"""
Unit tests for drift_psi.py.

Run either way (from the folder that contains drift_psi.py):
    python test_drift_psi.py
    pytest test_drift_psi.py          (if pytest is installed)

No real data is needed. Every test builds its own small input whose correct
answer is known in advance (for example, "PSI of a dataset against itself
must be 0"), so a failure points at a bug in the code, not at the data.

Groups of tests
---------------
  PSI core                  the PSI maths and the reference bins
  data prep                 label/metadata columns never become features
  splits & windows          no app in two parts, no flow used twice
  calibration               thresholds hit the target false-alarm rate
  accuracy drop and delay   dF1 and detection-delay bookkeeping
  warm-up                   re-centering thresholds on a stream's start
"""
import numpy as np
import pandas as pd

import drift_psi as d

RNG = np.random.default_rng(0)      # fixed seed: tests give the same result every run


def _frame(n=20_000, shift=0.0, seed=0):
    """Small table with three features of different shapes: long-tailed (a),
    bell-shaped (b) and discrete with few values (c). `shift` moves a and b."""
    r = np.random.default_rng(seed)
    return pd.DataFrame({"a": r.lognormal(5 + shift, 1, n), "b": r.normal(shift, 1, n),
                         "c": r.choice([1, 2, 3], n)})


# ---------------------------------------------------------------- PSI core
def test_psi_zero_on_identical_data():
    """A dataset compared with itself has identical bin shares, so PSI = 0."""
    x = _frame()
    ref = d.fit_reference(x, ["a", "b", "c"])
    assert d.score_window(ref, x).max() < 1e-9


def test_psi_large_on_shifted_copy():
    """Pushing the whole distribution away (a x 3, b + 1 std) must give a PSI
    above 0.25, the textbook level for a significant shift."""
    x = _frame()
    ref = d.fit_reference(x, ["a", "b"])
    shifted = x.assign(a=x.a * 3, b=x.b + 1)
    assert d.score_window(ref, shifted).min() > 0.25


def test_psi_small_on_fresh_sample_same_distribution():
    """Two independent samples of the same distribution differ only by noise
    (expected PSI ~ 0.0005 for 20,000 rows and 10 bins), so PSI must stay
    small. Guards against bugs such as re-cutting the bins on each window."""
    ref = d.fit_reference(_frame(seed=1), ["a", "b"])
    assert d.score_window(ref, _frame(seed=2)).max() < 0.01


def test_psi_terms_nonnegative():
    """Maths check: (A - E) and ln(A / E) always share a sign, so every PSI
    term is >= 0. Catches a flipped sign in the formula."""
    for _ in range(50):
        e, a = RNG.dirichlet(np.ones(10)), RNG.dirichlet(np.ones(10))
        assert np.all((a - e) * np.log(a / e) >= -1e-15)


def test_inf_and_nan_are_ignored():
    """CICFlowMeter writes inf/NaN for some flows (e.g. zero-length flows).
    A window with 10 inf + 10 NaN values must score exactly like the same
    window with those 20 rows removed."""
    x = _frame(1000)
    ref = d.fit_reference(x, ["a"])
    dirty = x.copy()
    dirty.loc[:9, "a"] = np.inf
    dirty.loc[10:19, "a"] = np.nan
    clean = x.iloc[20:]
    assert abs(d.score_window(ref, dirty)["a"] - d.score_window(ref, clean)["a"]) < 1e-12


def test_constant_feature_skipped_and_duplicate_edges_merged():
    """A constant feature (k) carries no information and must be skipped.
    A feature that is 80% zeros (z) produces repeated quantiles; the repeated
    bin edges must be merged and the bin shares must still add up to 1."""
    x = _frame(5000).assign(k=7.0, z=np.r_[np.zeros(4000), np.arange(1000)])
    ref = d.fit_reference(x, ["k", "z"])
    assert "k" not in ref
    assert len(set(ref["z"]["edges"])) == len(ref["z"]["edges"])
    assert abs(sum(ref["z"]["expected"]) - 1) < 1e-9


def test_fast_path_matches_reference_implementation():
    """Differential test: the simple PSI (score_window) and the fast PSI used
    in the experiments (bin_indices + psi_from_bins) must agree to 1e-12,
    including on rows with inf. The Glue/Spark port should pass the same check."""
    ref = d.fit_reference(_frame(seed=3), ["a", "b", "c"])
    w = _frame(5000, shift=0.3, seed=4)
    w.loc[:4, "a"] = np.inf
    slow = d.score_window(ref, w).to_numpy()
    fast = d.psi_from_bins(ref, d.bin_indices(ref, w))
    assert np.allclose(slow, fast, atol=1e-12)


# ---------------------------------------------------------------- data prep
def test_label_and_metadata_columns_are_never_features():
    """clean_data.py writes the label as a numeric column `y`. If it slipped
    into the features, the model would see the answer. Check that y and the
    other metadata columns are excluded, and that y drives is_adware."""
    raw = pd.DataFrame({"app_id": ["a1", "a1", "b1", "b2"], "family": ["Dowgin", "Dowgin", "Benign", "Benign"],
                        "benign_set": ["", "", "Benign2015", "Benign2016"], "category": "x",
                        "y": np.array([1, 1, 0, 0], dtype="int8"), "is_routine": [True, False, False, True],
                        "timestamp": pd.Timestamp("2017-06-13"), "Flow Duration": [1.0, 2.0, 3.0, 4.0],
                        "app_group": ["h1", "h1", "pkg.b", "pkg.b"],
                        "minutes_into_capture": np.array([0.0, 30.0, 1.0, 2.0], dtype="float32"),
                        "is_fragment": [True, False, False, True],
                        "after_reboot": np.array([0, 1, 0, 0], dtype="int8"),
                        "Protocol": [6, 17, 6, 6]})
    df = d.prepare(raw, "app_id", "family", "Label")
    feats = d.select_features(df)
    assert set(feats) == {"Flow Duration", "Protocol"}
    assert df["is_adware"].tolist() == [True, True, False, False]
    assert df["app"].nunique() == 3                          # benign apps from two years stay apart


# ---------------------------------------------------------------- splits & windows
def _small_synthetic():
    """Small synthetic dataset and one family-holdout split of it."""
    df = d.prepare(d.synthetic_flows(seed=1, benign_apps=200))
    return df, d.family_holdout_split(df, d.SYN_SEEN, d.SYN_UNSEEN, seed=0)


def test_split_is_app_disjoint_and_families_held_out():
    """Leakage guard: no app may appear in two parts; seen parts contain only
    seen families; the unseen part contains exactly the unseen families; and
    no flow is lost or duplicated by the split."""
    df, sp = _small_synthetic()
    parts = list(sp.parts.values()) + [sp.unseen]
    apps = [set(p.app) for p in parts]
    for i in range(len(apps)):
        for j in range(i + 1, len(apps)):
            assert not apps[i] & apps[j], "an app appears in two parts"
    seen_fams = set(pd.concat(sp.parts.values()).query("is_adware").family)
    assert seen_fams <= set(d.SYN_SEEN)
    assert set(sp.unseen.family) == set(d.SYN_UNSEEN)
    assert sum(len(p) for p in parts) == len(df)


def test_window_counts():
    """Window composition arithmetic: unseen flows replace seen-adware flows,
    so the adware share stays 10% until unseen alone exceeds it."""
    assert d.window_counts(10_000, 0.10, 0.0) == (9000, 1000, 0)
    assert d.window_counts(10_000, 0.10, 0.03) == (9000, 700, 300)
    assert d.window_counts(10_000, 0.10, 0.10) == (9000, 0, 1000)
    b, s, u = d.window_counts(10_000, 0.10, 0.15)       # unseen above adware share
    assert (s, u, b + s + u) == (0, 1500, 10_000)


def _toy_pool(n_apps=20, per_app=500):
    """A Pool of 20 apps x 500 flows = 10,000 flows with dummy values."""
    app = np.repeat([f"app{i}" for i in range(n_apps)], per_app)
    n = len(app)
    return d.Pool(np.zeros((n, 1), dtype=np.int16), np.full(n, 0.2), np.zeros(n, bool),
                  np.array(["benign"] * n, dtype=object), app.astype(object))


def test_sequential_stream_never_reuses_flows():
    """Windows used to measure the false-alarm rate must not overlap. Taking
    1,234 flows at a time from 10,000 must give 8 windows (9,872 flows), all
    distinct."""
    pool = _toy_pool()
    st = d.SequentialStream(pool, np.random.default_rng(0), chunk=200)
    seen = []
    while (ix := st.take(1234)) is not None:
        seen.append(ix)
    seen = np.concatenate(seen)
    assert len(seen) == len(np.unique(seen))
    assert len(seen) == (pool.n // 1234) * 1234


def test_bootstrap_window_has_requested_size_and_app_pieces():
    """Bootstrap windows must have exactly the requested size and be built
    from 200-flow app pieces: at most 3000/200 + 1 = 16 distinct apps.
    (Row-by-row sampling would almost surely touch all 20 apps and fail.)"""
    pool = _toy_pool()
    ix = d.bootstrap_take(pool, 3000, np.random.default_rng(0), chunk=200)
    assert len(ix) == 3000
    assert len(np.unique(pool.app[ix])) <= 3000 // 200 + 1


# ---------------------------------------------------------------- calibration
def test_calibration_hits_target_false_alarm_rate_on_its_null():
    """Calibration in isolation: on 3,000 fake no-change windows the combined
    alarm rate must be about alpha = 5%, and stay close on 3,000 fresh windows
    from the same distribution (the thresholds generalise)."""
    r = np.random.default_rng(0)
    F = 6
    null = [d.WindowStats(r.gamma(2, 0.002, F), r.normal(0.15, 0.01), r.normal(0.3, 0.01), 0, 0, 1)
            for _ in range(3000)]
    ref = {f"f{i}": None for i in range(F)}
    thr = d.calibrate(ref, null, alpha=0.05)
    rate = np.mean([d.alarms(w, thr)["any"] for w in null])
    assert rate <= 0.05 + 0.01
    fresh = [d.WindowStats(r.gamma(2, 0.002, F), r.normal(0.15, 0.01), r.normal(0.3, 0.01), 0, 0, 1)
             for _ in range(3000)]
    assert np.mean([d.alarms(w, thr)["any"] for w in fresh]) <= 0.08


def test_flag_alarm_is_two_sided():
    """The flag rate is normally ~0.15. A drop to 0.05 (model misses a new
    family) and a rise to 0.30 (more traffic looks like adware) must both alarm."""
    F = 3
    r = np.random.default_rng(1)
    null = [d.WindowStats(np.zeros(F), r.normal(0.15, 0.01), 0.3, 0, 0, 1) for _ in range(2000)]
    thr = d.calibrate({f"f{i}": None for i in range(F)}, null)
    lo = d.WindowStats(np.zeros(F), 0.05, 0.3, 0, 0, 1)
    hi = d.WindowStats(np.zeros(F), 0.30, 0.3, 0, 0, 1)
    assert d.alarms(lo, thr)["flag"] and d.alarms(hi, thr)["flag"]


def test_clopper_pearson_rule_of_three():
    """Known statistics: 0 alarms in 60 windows gives a 95% upper bound of
    about 3/60 = 5% ("rule of three"); 30 windows are too few to show <= 5%;
    5 alarms in 5 windows gives an upper bound of 100%."""
    assert abs(d.cp_upper(0, 60) - 0.049) < 0.002
    assert d.cp_upper(0, 30) > 0.05
    assert d.cp_upper(5, 5) == 1.0


# ---------------------------------------------------------------- accuracy drop and delay
def test_delta_f1_is_paired_difference_with_ci():
    """dF1 compares window i with unseen traffic against window i without.
    A planted drop of 0.1 must be found (with a CI around it and flagged as
    significant); a planted 'no change' must not be flagged."""
    base = pd.DataFrame({"unseen_share": 0.0, "window": range(30), "f1": np.linspace(0.6, 0.7, 30),
                         "adware_recall": 0.8})
    drop = base.assign(unseen_share=0.05, f1=base.f1 - 0.1 + RNG.normal(0, 0.01, 30), adware_recall=0.6)
    flat = base.assign(unseen_share=0.10, f1=base.f1 + RNG.normal(0, 0.01, 30))
    out = d.delta_f1(pd.concat([base, drop, flat]), seed=0).set_index("unseen_share")
    assert abs(out.loc[0.05, "delta_f1"] + 0.1) < 0.01
    assert out.loc[0.05, "ci_lo"] < out.loc[0.05, "delta_f1"] < out.loc[0.05, "ci_hi"]
    assert out.loc[0.05, "significant_drop"] and abs(out.loc[0.05, "delta_recall"] + 0.2) < 1e-9
    assert not out.loc[0.10, "significant_drop"]
    assert out.loc[0.05, "paired_windows"] == 30


def test_detection_delay():
    """Unseen families arrive at window 3; there is one false alarm before
    (window 1) and the first real alarm is at window 5, so the delay is
    2 windows = 20,000 flows. Also: no alarm after arrival = 'missed', and a
    stream that ends before the arrival is 'not evaluated', not a miss."""
    rep = pd.DataFrame({"window": range(8), "unseen_share": [0, 0, 0, .05, .05, .05, .05, .05],
                        "alarm_any": [False, True, False, False, False, True, True, False], "f1": 0.5})
    r = d.detection_delay(rep, 10_000)
    assert (r["onset_window"], r["pre_onset_alarms"], r["delay_windows"], r["delay_flows"]) == (3, 1, 2, 20_000)
    assert r["evaluated"] and r["detected"]
    missed = d.detection_delay(rep.assign(alarm_any=False), 10_000)
    assert missed["evaluated"] and not missed["detected"] and np.isnan(missed["delay_windows"])
    short = d.detection_delay(rep[rep.unseen_share == 0], 10_000)
    assert not short["evaluated"], "a stream that never reaches the unseen families is not a miss"


def test_balanced_splits():
    """The 5 CIC splits: each is 5 seen + 5 unseen covering all 10 families
    with no overlap, and every family is unseen at least twice. The synthetic
    fallback gives 5 different splits, the first being the demo default."""
    splits = d.balanced_splits(d.CIC_FAMILIES)
    assert len(splits) == 5
    for seen, unseen in splits:
        assert len(seen) == len(unseen) == 5
        assert set(seen) | set(unseen) == set(d.CIC_FAMILIES) and not set(seen) & set(unseen)
    times_unseen = pd.Series([f for _, u in splits for f in u]).value_counts()
    assert times_unseen.min() >= 2 and len(times_unseen) == 10
    syn = d.balanced_splits(list(d.SYN_FAMILIES))
    assert len({tuple(s) for s, _ in syn}) == 5 and syn[0][0] == d.SYN_SEEN


# ---------------------------------------------------------------- warm-up
def test_recenter_shifts_center_keeps_spread():
    """Warm-up re-centering. Calibration windows sit at flag 0.30; this stream's
    normal level is 0.36. Without re-centering most of its normal windows
    alarm; after re-centering on 10 warm-up windows almost none do, the band
    keeps its width (plus a little padding), a real drop still alarms, and a
    warm-up that matches calibration leaves the thresholds almost unchanged."""
    r = np.random.default_rng(2)
    F = 4

    def mk(flag, unc, psi):
        return d.WindowStats(np.full(F, psi) + r.gamma(2, 0.001, F),
                             flag + r.normal(0, 0.01), unc + r.normal(0, 0.01), 0, 0, 1)

    thr = d.calibrate({f"f{i}": None for i in range(F)}, [mk(0.30, 0.50, 0.01) for _ in range(3000)])
    stream_normal = [mk(0.36, 0.56, 0.03) for _ in range(500)]
    assert np.mean([d.alarms(w, thr)["any"] for w in stream_normal]) > 0.5
    thr2 = d.recenter(thr, [mk(0.36, 0.56, 0.03) for _ in range(10)])
    assert np.mean([d.alarms(w, thr2)["any"] for w in stream_normal]) < 0.08

    def width(t):
        return t.flag_hi - t.flag_lo

    assert width(thr) < width(thr2) < width(thr) + 0.03
    assert thr2.warmup_windows == 10
    assert d.alarms(mk(0.20, 0.56, 0.03), thr2)["flag"]
    thr3 = d.recenter(thr, [mk(0.30, 0.50, 0.01) for _ in range(200)])
    assert abs(thr3.flag_hi - thr.flag_hi) < 0.01


def test_delay_ignores_warmup_windows():
    """Warm-up windows never alarm and must not count as monitored windows:
    of the 3 windows before arrival, 2 are warm-up, so only 1 is monitored."""
    rep = pd.DataFrame({"window": range(6), "phase": ["warmup", "warmup", "monitor", "monitor", "monitor", "monitor"],
                        "unseen_share": [0, 0, 0, .05, .05, .05],
                        "alarm_any": [False, False, True, False, True, False], "f1": 0.5})
    r = d.detection_delay(rep, 1000)
    assert (r["pre_onset_windows"], r["pre_onset_alarms"], r["delay_windows"]) == (1, 1, 1)


# ---------------------------------------------------------------- runner
if __name__ == "__main__":
    # Minimal runner so the tests work without pytest installed.
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:                          # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {e!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)

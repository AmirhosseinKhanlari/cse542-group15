"""Recording-session overlap analysis (metadata only; protocol §1). Reads no flow rows.

    python experiments/android-historical-similarity/scripts/session_overlap.py --out DIR

Uses splits/app_groups_v3.json (capture IDs, family, label), the pilot manifest (outer folds) and the v2
per-capture times from Git object f86f66c. Writes DIR/session_overlap.json and DIR/session_overlap.md.
Detector-calibration *metadata* (IDs, families, dates) is used for the descriptive tables only; no
detector-calibration flow, prediction or outcome is read, and nothing here is tuned.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hsim import ROOT  # noqa: E402
from hsim.sessions import _gap, capture_times, exclusion_matrix  # noqa: E402

WINDOWS = (0, 30, 120, 360)
PILOT = Path(__file__).resolve().parents[1] / 'evidence/pilot_20261128/manifest.json'


def nearest_same_family(queries, refs, times):
    """For queries with a same-family reference: same written date, minimum interval gap
    under AM/PM placements, and minimum written start-to-start difference (both in hours)."""
    out = []
    for q, fam in queries:
        cand = [r for r, f in refs if f == fam]
        if not cand:
            continue
        gaps = [abs(times[q][0] - times[r][0]) for r in cand]  # written-time start difference
        same_day = any(q[:10] == r[:10] for r in cand)
        out.append((same_day, min(_gap(*times[q], *times[r]) for r in cand) / 3600.0, min(gaps) / 3600.0))
    return out


def window_table(qs, ref_of, labels, fams, times, W):
    """qs: query IDs; ref_of(q) -> list of reference IDs. Same-family adware refs left per adware query and
    mean excluded adware / benign refs per adware and per benign query."""
    left, ad_x, bn_x, bad_x, bbn_x = [], [], [], [], []
    for q in qs:
        refs = ref_of(q)
        ex = exclusion_matrix([q], refs, times, W)[0] if W is not None else np.zeros(len(refs), bool)
        lab = np.array([labels[r] for r in refs])
        if labels[q] == 1:
            same = np.array([labels[r] == 1 and fams[r] == fams[q] for r in refs])
            left.append(int((same & ~ex).sum()))
            ad_x.append(int((ex & (lab == 1)).sum())); bn_x.append(int((ex & (lab == 0)).sum()))
        else:
            bad_x.append(int((ex & (lab == 1)).sum())); bbn_x.append(int((ex & (lab == 0)).sum()))
    return {'same_family_left_mean': float(np.mean(left)), 'same_family_left_min': int(min(left)),
            'same_family_left_max': int(max(left)), 'adware_queries_zero_left': int(sum(v == 0 for v in left)),
            'adware_queries': len(left), 'adware_query_excluded_adware_mean': float(np.mean(ad_x)),
            'adware_query_excluded_benign_mean': float(np.mean(bn_x)),
            'benign_query_excluded_adware_mean': float(np.mean(bad_x)) if bad_x else None,
            'benign_query_excluded_benign_mean': float(np.mean(bbn_x)) if bbn_x else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--groups', default=str(ROOT / 'splits/app_groups_v3.json'))
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    g = json.loads(Path(a.groups).read_text())
    apps, groups = g['apps'], g['groups']
    labels = {k: int(v[1]) for k, v in apps.items()}
    fams = {k: v[0] for k, v in apps.items()}
    times, times_sha = capture_times()
    m = json.loads(PILOT.read_text())
    fold = dict(zip(m['app_ids'], m['outer_fold_of_app']))
    train, detcal, replay = groups['training'], groups['detector_calibration'], groups['replay']
    assert sorted(train) == sorted(m['app_ids'])
    rep = {'times_source': 'git:' + 'f86f66c:data-cleaning/output/per_app_summary.csv', 'times_sha256': times_sha,
           'rule': 'exclude reference r for query q if any AM/PM placement (written date + time-of-day mod 12 h + {0, 12 h}) '
                   'of r [first, last] is within W minutes of any placement of q', 'windows_min': list(WINDOWS)}

    tr_adw = [(r, fams[r]) for r in train if labels[r] == 1]
    pilot_q = [(q, fams[q]) for q in train if labels[q] == 1]
    pilot_rows = []
    for q, f in pilot_q:
        refs = [(r, fr) for r, fr in tr_adw if fold[r] != fold[q]]
        pilot_rows += nearest_same_family([(q, f)], refs, times)
    pops = {'pilot_outer_heldout_vs_other_folds': pilot_rows,
            'detector_calibration_vs_training': nearest_same_family([(q, fams[q]) for q in detcal if labels[q] == 1], tr_adw, times),
            'replay_known_family_vs_training': nearest_same_family([(q, fams[q]) for q in replay if labels[q] == 1], tr_adw, times)}
    rep['same_day'] = {}
    for k, rows in pops.items():
        h = np.array([r[2] for r in rows])
        rep['same_day'][k] = {'adware_with_same_family_ref': len(rows), 'same_calendar_day': int(sum(r[0] for r in rows)),
                              'median_hours_nearest_start': float(np.median(h)),
                              'quartiles_hours_nearest_start_linear': [float(np.quantile(h, q)) for q in (.25, .5, .75)]}
    rep['windows'] = {}
    for W in (None,) + WINDOWS:
        key = 'none' if W is None else f'{W}min'
        rep['windows'][key] = {
            'pilot': window_table(train, lambda q: [r for r in train if fold[r] != fold[q]], labels, fams, times, W),
            'detector_calibration': window_table(detcal, lambda q: train, labels, fams, times, W)}
    (out / 'session_overlap.json').write_text(json.dumps(rep, indent=1))
    report = render_report(rep)
    (out / 'session_overlap.md').write_text(report)
    print(report, end='')


def render_report(rep):
    """Render the saved aggregate tables; no capture records are needed at this step."""
    lines = [
        '# Recording-session overlap in the Android pilot',
        '',
        'The pilot compares each held-out capture with references in the other outer folds. '
        'The detector-calibration and replay rows describe capture metadata relative to the training apps. '
        'No flows or predictions enter these tables.',
        '',
        '## Recording dates and nearest starts',
        '',
        'Among adware captures with a same-family reference, the gap is the minimum absolute '
        'difference between written start times (date plus time modulo 12 h). It is not elapsed time '
        'between sessions. Replay is shown for context only.',
        '',
        '| Population | Adware with same-family ref | Same calendar day | Median h (nearest start) | Quartiles (linear) |',
        '|---|---:|---:|---:|---|',
    ]
    for k, v in rep['same_day'].items():
        lines.append(f"| {k} | {v['adware_with_same_family_ref']} | {v['same_calendar_day']} | {v['median_hours_nearest_start']:.2f} | "
                     + ' / '.join(f'{x:.2f}' for x in v['quartiles_hours_nearest_start_linear']) + ' |')
    lines += ['', '## Reference availability under time-window exclusion', '',
              'W is measured between capture intervals: exclude a reference if **any** possible AM/PM '
              'placement is within W minutes. `none` keeps all references; `0min` excludes overlapping '
              'or touching intervals. The last two columns count excluded adware / benign references per query.',
              '', '| W | Population | Same-family left mean (min-max) | Zero left | Excl. per adware q (ad/ben) | Excl. per benign q (ad/ben) |', '|---|---|---|---:|---|---|']
    for key, d in rep['windows'].items():
        for pop, v in d.items():
            lines.append(f"| {key} | {pop} | {v['same_family_left_mean']:.2f} ({v['same_family_left_min']}-{v['same_family_left_max']}) | "
                         f"{v['adware_queries_zero_left']}/{v['adware_queries']} | {v['adware_query_excluded_adware_mean']:.2f} / "
                         f"{v['adware_query_excluded_benign_mean']:.2f} | {v['benign_query_excluded_adware_mean']:.3f} / {v['benign_query_excluded_benign_mean']:.2f} |")
    lines += ['', '## Interpretation', '',
              'Same-family captures often share a recording date. A two-hour exclusion removes nearby '
              'references, but captures from one recording stream can be farther apart. No device or '
              'session ID establishes whether the remaining references are independent. The pilot therefore '
              'cannot separate family behaviour from recording conditions. These counts do not measure a change '
              'in predictive performance.', '',
              f"Clock-corrected capture summary: `{rep['times_source']}`; SHA-256 `{rep['times_sha256']}`."]
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    main()

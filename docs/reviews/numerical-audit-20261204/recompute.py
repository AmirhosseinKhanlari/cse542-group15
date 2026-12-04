"""Read-only arithmetic audit of existing records; no training or benchmark execution.

Run from the repository root. Outputs go only to the explicit --out path.
See ../2026-12-04-numerical-verification.md for source-package acquisition.
"""
import argparse
import collections
import csv
import gzip
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def manifest(root, name="SHA256SUMS"):
    lines = (root / name).read_text().splitlines()
    for line in lines:
        expected, filename = line.split(None, 1)
        assert sha(root / filename.lstrip("*")) == expected, filename
    return {"files": len(lines), "manifest_sha256": sha(root / name)}


def mean(seq):
    return float(np.mean(list(seq)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packages", type=Path, required=True)
    ap.add_argument("--collection", type=Path, required=True)
    ap.add_argument("--workloads", type=Path, required=True)
    ap.add_argument("--test-log", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    repo = Path(".")
    out = {}
    final = a.packages / "final-v2"
    comparison = a.packages / "comparison"
    out["package_integrity"] = {
        n: manifest(a.packages / n, "manifests/SHA256SUMS")
        for n in ("final-v2", "comparison")
    }
    out["git_evidence_integrity"] = {
        n: manifest(repo / "docs/research" / n / "evidence")
        for n in ("mse-evaluation", "adaptive-psi-trace-screen")
    }
    # Verify the attempt manifest against collection provenance, then each file used.
    sources = {}
    jobs = {}
    for collection in sorted(a.collection.glob("*/collection.json")):
        c = json.loads(collection.read_text())
        for job, rec in c["jobs"].items():
            if rec.get("attempt") is None:
                continue
            p = collection.parent / "attempts" / job / str(rec["attempt"])
            if not (p / "SHA256SUMS").exists():
                continue
            assert sha(p / "SHA256SUMS") == rec["manifest_sha256"]
            hashes = dict((s.split(None, 1)[1].lstrip("*"), s.split(None, 1)[0])
                          for s in (p / "SHA256SUMS").read_text().splitlines())
            jobs[(c["run_id"], job)] = (p, hashes, rec)

    def checked(run, job, rel):
        p, hashes, rec = jobs[(run, job)]
        expected = hashes[rel]
        f = p / rel
        assert sha(f) == expected, f
        uri = rec["s3_prefix"] + "files/" + rel
        sources[uri] = expected
        return f

    pipeline = rows(final / "tables/per-run/pipeline_runs.csv")
    raw = {}
    errors = []
    confusion_n = 0
    for r in pipeline:
        if r["outcome"] not in ("verified", "envelope_verified") or r["superseded_by"] not in ("", "NA"):
            continue
        key = (r["run_id"], r["job_id"])
        rel = f"results/{r['cell_id']}/run.json"
        if key not in jobs or rel not in jobs[key][1]:
            continue
        d = json.loads(checked(*key, rel).read_text())
        raw[key] = d
        events = [json.loads(s) for s in checked(*key, f"results/{r['cell_id']}/events.jsonl").read_text().splitlines()]
        steady = [e for e in events if e["phase"] == "P7_online"]
        rate = sum(e["rows"] for e in steady) / (steady[-1]["end_s"] - steady[0]["start_s"])
        for field, value in [
            ("macro_f1_eval", d["quality"]["evaluation_only"]["macro_f1"]),
            ("throughput_flows_per_s", rate),
        ]:
            delta = abs(float(r[field]) - value)
            if delta > 1e-8:
                errors.append([r["cell_id"], field, delta])
        f = checked(*key, f"results/{r['cell_id']}/confusion_evaluation_only.npy")
        cm = np.load(f)
        tp = cm.diagonal()
        denom = cm.sum(axis=0) + cm.sum(axis=1)
        f1 = mean((2 * tp / np.maximum(denom, 1))[cm.sum(axis=1) > 0])
        acc = float(tp.sum() / cm.sum())
        assert abs(f1 - float(r["macro_f1_eval"])) < 1e-12
        assert abs(acc - float(r["accuracy_eval"])) < 1e-12
        assert cm.sum() == int(r["eval_rows"])
        confusion_n += 1
    out["pipeline_raw_checks"] = {"run_records": len(raw), "confusion_matrices": confusion_n,
                                  "table_mismatches": errors}
    # Seed-matched E1 strategies: never pair materialized_memory with raw_stream.
    e1 = [r for r in pipeline if r["matrix"] == "e1-ingestion" and (r["run_id"], r["job_id"]) in raw]
    build_s = float(rows(final / "tables/summary/e1_break_even.csv")[0]["workload_build_s"])
    out["ingestion"] = {
        "mean_rates": {s: mean(float(r["throughput_flows_per_s"]) for r in e1 if r["ingestion"] == s)
                       for s in sorted(set(r["ingestion"] for r in e1))},
        "matched_stream_break_even_replays": [],
    }
    for rep in range(5):
        pair = {r["ingestion"]: r for r in e1 if r["repeat"] == str(rep)}
        saved = float(pair["raw_stream"]["ingestion_read_s"]) - float(pair["materialized_stream"]["ingestion_read_s"])
        out["ingestion"]["matched_stream_break_even_replays"].append(build_s / saved)
    costs = rows(final / "tables/summary/aws_costs_instances.csv")
    hours = [(datetime.fromisoformat(r["terminated_utc"]) - datetime.fromisoformat(r["launched_utc"])).total_seconds()/3600
             for r in costs]
    out["costs"] = {"instances": len(costs), "node_hours_from_timestamps": sum(hours),
                    "usd_from_lifetimes_and_recorded_rates": sum(h * float(r["hourly_usd"]) for h, r in zip(hours, costs)),
                    "deployment_rows": len(rows(final / "tables/summary/aws_costs.csv"))-1,
                    "end_time_imputed": sum(r["note"].startswith("no terminate event") for r in costs)}
    s3_cost = sum(float(r["put_cost_usd_estimate"])+float(r["get_cost_usd_estimate"])
                  for r in rows(final / "tables/summary/aws_costs_s3.csv"))
    out["costs"]["s3_request_estimate"] = s3_cost
    out["costs"]["total_with_s3_requests"] = out["costs"]["usd_from_lifetimes_and_recorded_rates"] + s3_cost
    dep = rows(final / "tables/per-run/e5_deployments.csv")
    matched = [r for r in dep if r["d_accuracy_vs_frozen"] not in ("NA", "")]
    out["tenure_table_counts"] = {
        "matched": len(matched),
        "below_minus_001": sum(float(r["d_accuracy_vs_frozen"]) < -.01 for r in matched),
        "minimum_delta_accuracy": min(float(r["d_accuracy_vs_frozen"]) for r in matched)}
    out["pipeline_group_means"] = {}
    for matrix, keys in [
        ("e4-retrieval", ("arm",)), ("e4-retrieval-baseline", ("arm",)),
        ("e6-scalability-b0-b1", ("arm", "stream_rows")),
        ("e6-scalability-b3", ("arm", "stream_rows")),
        ("e7-diagnostics", ("arm", "instrumentation")),
    ]:
        grouped = collections.defaultdict(list)
        for r in pipeline:
            if r["matrix"] == matrix and (r["run_id"], r["job_id"]) in raw:
                grouped[tuple(r[k] for k in keys)].append(r)
        out["pipeline_group_means"][matrix] = {
            "/".join(k): {"n": len(rr), **{
                c: mean(float(r[c]) for r in rr)
                for c in ("throughput_flows_per_s", "process_peak_rss_mib", "job_peak_memory_mib")
            }} for k, rr in grouped.items()
        }
    out["memory_envelopes"] = []
    for r in pipeline:
        if not r["matrix"].startswith(("e2-memory-budget", "e4b-fixed-memory")):
            continue
        key = (r["run_id"], r["job_id"])
        if key not in jobs or "logs/job-outcome.json" not in jobs[key][1]:
            continue
        d = json.loads(checked(*key, "logs/job-outcome.json").read_text())
        out["memory_envelopes"].append({
            "cell": r["cell_id"], "matrix": r["matrix"], "arm": r["arm"],
            "table_outcome": r["outcome"], "cap_bytes": d.get("memory", {}).get("limit"),
            "peak_bytes": d.get("peak_memory_bytes"), "oom_kills": d.get("oom_kills"),
            "termination": d.get("termination")})
    # Independently average the attempt-level retrieval observations.
    retrieval = rows(final / "tables/per-run/retrieval_runs.csv")
    retrieval_checked = []
    feature_counts = collections.Counter()
    for r in retrieval:
        key = (r["run_id"], r["job_id"])
        if r["superseded_by"] not in ("", "NA") or key not in jobs:
            continue
        rel = f"results/out/{r['arm']}/record.json"
        if rel not in jobs[key][1]:
            continue
        d = json.loads(checked(*key, rel).read_text())
        feature_counts[(d["fs"], d["features"])] += 1
        summary = json.loads(checked(*key, "results/out/summary.json").read_text())
        s = next(x for x in summary if x["arm"] == r["arm"])
        if r["qps"] not in ("NA", ""):
            assert abs(s["qps"] - float(r["qps"])) < 1e-10
            assert abs(float(d["phases"]["query"]["metrics"]["qps"]) - float(r["qps"])) < 1e-10
        if r["peak_mib"] not in ("NA", ""):
            assert abs(s["peak_mib"] - float(r["peak_mib"])) < 1e-10
        retrieval_checked.append(r)
    out["retrieval_raw_checks"] = {
        "arm_records": len(retrieval_checked),
        "recorded_feature_counts": {str(k): v for k, v in feature_counts.items()},
    }
    groups = collections.defaultdict(list)
    for r in retrieval_checked:
        if r["qps"] not in ("NA", ""):
            groups[(r["experiment"], r["reference_rows"], r["feature_set"], r["arm"])].append(r)
    averaged = {}
    for key, rr in groups.items():
        averaged["/".join(key)] = {
            c: mean(float(r[c]) for r in rr) for c in ("qps", "peak_mib", "persistent_mib")
            if all(r[c] not in ("NA", "") for r in rr)
        }
        averaged["/".join(key)]["n"] = len(rr)
    out["retrieval_means"] = averaged
    out["rrr_slowdown_ratios"] = {}
    for ex in ("R12", "R4"):
        ratios = {}
        cells = sorted(set(k[:3] for k in groups if k[0] == ex))
        for key in cells:
            qq = {arm: averaged["/".join((*key, arm))]["qps"]
                  for arm in ("ck", "ck-stream", "packed", "plain", "rrr")}
            ratios["/".join(key)] = max(qq.values()) / qq["rrr"]
        out["rrr_slowdown_ratios"][ex] = ratios
    out["r3_status_counts"] = [
        {k: r[k] for k in ("reference_rows", "cap_mib", "arm", "arm_status")}
        for r in retrieval_checked if r["experiment"] == "R3"
    ]
    # Quality CIs over independent seeds, not confidence bounds over batches.
    capacity = []
    for trees, leaves in (("20", "2048"), ("20", "4096"), ("40", "2048")):
        rr = [r for r in pipeline if r["matrix"] == "e4b-fixed-memory"
              and r["n_estimators"] == trees and r["max_leaf_nodes"] == leaves
              and (r["run_id"], r["job_id"]) in raw]
        x = np.array([float(r["macro_f1_eval"]) for r in rr])
        half = student_t.ppf(.975, len(x)-1) * x.std(ddof=1) / np.sqrt(len(x))
        capacity.append({"trees": int(trees), "leaves": int(leaves), "n": len(x),
                         "mean": float(x.mean()), "ci95": [float(x.mean()-half), float(x.mean()+half)],
                         "max_job_peak_mib": max(float(r["job_peak_memory_mib"]) for r in rr)})
    out["capacity"] = capacity
    activity = []
    for r in pipeline:
        key = (r["run_id"], r["job_id"])
        if key not in raw or not r["matrix"].startswith("e5"):
            continue
        d = raw[key]
        ad = d["adaptation"]
        item = {k: r[k] for k in ("cell_id", "matrix", "arm", "model_seed", "workload_id", "macro_f1_eval")}
        item["fits_deployed"] = len(ad.get("published_models", []))
        item["alarm_count"] = len(ad.get("drift", {}).get("alarm_batches", []))
        item["batches"] = d["correctness"]["trace"]["batches"]
        item["suspension"] = ad.get("policy", {}).get("suspension")
        if r["arm"] == "B4":
            fit = [u for u in ad["update_log"] if u.get("training_rows", 0) > 0 and u.get("gate")]
            item["fitted_gate_candidates"] = len(fit)
            item["fitted_gate_actions"] = dict(collections.Counter(u["action"] for u in fit))
        activity.append(item)
    out["e5_raw_activity"] = activity
    # Independent class-count and bootstrap arithmetic from preserved predictions/labels.
    # Import only the existing label reader, never a model or experiment driver.
    sys.path.insert(0, str(repo.resolve()))
    from pipeline.workload.reader import EvaluationLabels, Workload
    label_cache = {}
    count_cache = {}
    pipeline_by_job = {r["job_id"]: r for r in pipeline if (r["run_id"], r["job_id"]) in raw}
    def batch_counts(job):
        if job in count_cache:
            return count_cache[job]
        r = pipeline_by_job[job]
        wid = r["workload_id"]
        if wid not in label_cache:
            w = a.workloads / wid
            assert sha(w / "manifest.json") == r["workload_manifest_sha256"]
            wm = json.loads((w / "manifest.json").read_text())
            for filename, info in wm["files"].items():
                if filename.startswith(("labels/STREAM/", "stream/")):
                    assert sha(w / filename) == info["sha256"], filename
            lab = EvaluationLabels(Workload(w, verify=False), "CATEGORY")
            label_cache[wid] = (np.asarray(lab.row_uid), np.asarray(lab.y), np.asarray(lab.eligible))
        uid, y, eligible = label_cache[wid]
        key = (r["run_id"], job)
        stem = f"results/{r['cell_id']}/"
        p = np.load(checked(*key, stem + "predictions.npy"))
        u = np.load(checked(*key, stem + "row_uid.npy"))
        assert np.array_equal(u, uid)
        b = np.load(checked(*key, stem + "evaluation_batches.npz"))
        ev = ~eligible.astype(bool)
        batch = np.repeat(np.arange(len(b["t"])), b["rows"])
        classes = np.unique(y[ev])
        yi = np.searchsorted(classes, y[ev])
        pi = np.searchsorted(classes, p[ev])
        assert np.all(classes[pi] == p[ev])
        n, k = len(b["t"]), len(classes)
        truth = np.bincount(batch[ev]*k+yi, minlength=n*k).reshape(n, k)
        pred = np.bincount(batch[ev]*k+pi, minlength=n*k).reshape(n, k)
        hit = yi == pi
        tp = np.bincount(batch[ev][hit]*k+yi[hit], minlength=n*k).reshape(n, k)
        assert np.array_equal(truth.sum(1), b["evaluation_rows"])
        assert np.array_equal(tp.sum(1), b["evaluation_correct"])
        events = [json.loads(s) for s in checked(*key, stem + "events.jsonl").read_text().splitlines()]
        day = np.array([e["segment"] for e in events], dtype=object)
        count_cache[job] = (tp, truth, pred, day)
        return count_cache[job]

    def f1(counts, ix):
        tp, truth, pred = [c[ix].sum(0) for c in counts[:3]]
        return mean((2*tp/np.maximum(truth+pred, 1))[truth > 0])

    paired_checks = []
    for r in rows(repo / "docs/results/tables/e5_paired_differences.csv"):
        if not ((r["baseline_arm"] == "B0" and r["arm"] in ("B2", "B3"))
                or (r["matrix"] == "e5-trigger-s0" and r["arm"] == "B3" and r["baseline_arm"] == "B2r")):
            continue
        ca, cb = batch_counts(r["arm_job_id"]), batch_counts(r["baseline_job_id"])
        assert np.array_equal(ca[3], cb[3])
        day = ca[3]
        strata = [np.flatnonzero(day == d) for d in sorted(set(day.tolist()), key=str)]
        rng = np.random.default_rng(0)
        deltas = []
        for _ in range(1000):
            ix = np.concatenate([s[rng.integers(len(s), size=len(s))] for s in strata])
            deltas.append(f1(ca, ix)-f1(cb, ix))
        point = f1(ca, np.arange(len(day)))-f1(cb, np.arange(len(day)))
        lo, hi = np.quantile(deltas, [.025, .975])
        error = max(abs(point-float(r["d_macro_f1"])), abs(lo-float(r["d_macro_f1_ci95_lo"])),
                    abs(hi-float(r["d_macro_f1_ci95_hi"])))
        paired_checks.append({"arm_job": r["arm_job_id"], "baseline_job": r["baseline_job_id"],
                              "workload": r["workload_id"], "point": point, "ci95": [lo, hi],
                              "max_absolute_difference_from_table": error})
    out["paired_macro_f1_recomputed"] = paired_checks
    out["row_aligned_paired_jobs"] = len(count_cache)
    # Select the six protocol cell IDs directly rather than assuming the S0 ID.
    import yaml
    protocol = yaml.safe_load((repo / "configs/research/mse-evaluation/analysis.yaml").read_text())
    def find_cells(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "cell_id":
                    yield v
                else:
                    yield from find_cells(v)
        elif isinstance(obj, list):
            for v in obj:
                yield from find_cells(v)
    passive_cells = set(find_cells(protocol))
    flow_checks, tiny, passive = [], [], []
    for r in pipeline:
        if r["cell_id"] not in passive_cells or (r["run_id"], r["job_id"]) not in raw:
            continue
        counts = batch_counts(r["job_id"])
        uid, y, eligible = label_cache[r["workload_id"]]
        key = (r["run_id"], r["job_id"])
        stem = f"results/{r['cell_id']}/"
        p = np.load(checked(*key, stem+"predictions.npy"))
        d1 = np.load(checked(*key, stem+"familiarity_d1.npy"))
        prob = np.load(checked(*key, stem+"max_probability.npy"))
        ev = ~eligible.astype(bool)
        target = p[ev] != y[ev]
        b = np.load(checked(*key, stem+"evaluation_batches.npz"))
        for cutoff in (100, 250, 500):
            tiny.append({"cell": r["cell_id"], "cutoff": cutoff, "dropped": int((b["rows"] < cutoff).sum())})
        flow_checks.append({"cell": r["cell_id"], "workload": r["workload_id"], "eval_rows": int(ev.sum()),
                            "d1_auroc": roc_auc_score(target, d1[ev]),
                            "uncertainty_auroc": roc_auc_score(target, 1-prob[ev])})
        events = [json.loads(s) for s in checked(*key, stem+"events.jsonl").read_text().splitlines()]
        # Recompute all-row d1 means from the original flow arrays and batch lengths.
        starts = np.r_[0, np.cumsum(b["rows"])[:-1]]
        d1_means = np.add.reduceat(d1.astype(float), starts)/b["rows"]
        err = max(abs(float(e["signals"]["knn_d1_mean"])-v) for e, v in zip(events, d1_means))
        flow_checks[-1]["d1_mean_max_error"] = err
        passive.append({"cell": r["cell_id"], "batches": len(events),
                        **{flag: sum(bool(e["signals"].get(flag)) for e in events)
                           for flag in ("alarm", "alarm_psi", "alarm_uncertain")}})
    out["passive_row_alignment_workloads"] = len(flow_checks)
    out["flow_auroc_recomputed"] = flow_checks
    out["partial_batch_counts"] = tiny
    out["passive_signal_counts"] = passive
    b1 = next(r for r in pipeline if r["cell_id"] == "B1-944e8f0bab43")
    evs = [json.loads(s) for s in checked(b1["run_id"], b1["job_id"],
           "results/B1-944e8f0bab43/events.jsonl").read_text().splitlines()]
    out["passive_s0_b1"] = {"batches": len(evs), **{
        f: sum(bool(e["signals"].get(f)) for e in evs) for f in ("alarm", "alarm_psi", "alarm_uncertain")
    }}
    out["adaptive_selected_replay_rows"] = [
        {k: r[k] for k in ("scenario", "seed", "fold", "eligible_requests", "max_feasible_fits", "occupancy", "admitted_for_active_arms")}
        for r in rows(repo / "docs/research/adaptive-psi-trace-screen/evidence/policy_replay.csv")
        if r["policy"] == "rolling_8_of_10_gap_0_5d"
    ]
    active = {key: value for key, value in raw.items()
              if value["cell"]["arm"] == "B3" and value["cell"]["matrix"].startswith("e5")}
    out["b3_details"] = []
    for (run, job), d in active.items():
        ad = d["adaptation"]
        out["b3_details"].append({
            "cell": d["cell"]["cell_id"],
            "refit_after_batches": [m["after_batch"] for m in ad["published_models"]],
            "drift_evaluation": ad["drift_evaluation"],
            "suspension": ad["policy"]["suspension"],
        })
    # Raw Spark array identity; rates use recorded steady-state times, not reruns.
    spark = [r for r in pipeline if r["run_id"] == "final-spark-202611300500"
             and (r["run_id"], r["job_id"]) in raw]
    out["spark"] = []
    for r in spark:
        d = raw[(r["run_id"], r["job_id"])]
        events = [json.loads(s) for s in checked(r["run_id"], r["job_id"], f"results/{r['cell_id']}/events.jsonl").read_text().splitlines()]
        steady = [e for e in events if e["phase"] == "P7_online"]
        rate = sum(e["rows"] for e in steady) / (steady[-1]["end_s"] - steady[0]["start_s"])
        assert abs(rate - float(r["throughput_flows_per_s"])) < 1e-8
        out["spark"].append({"nodes": r["nodes"], "rate": rate,
            "psi_sha256": sha(checked(r["run_id"], r["job_id"], f"results/{r['cell_id']}/psi.npy")),
            "prediction_sha256": sha(checked(r["run_id"], r["job_id"], f"results/{r['cell_id']}/predictions.npy"))})
    # Package-level comparison denominators: not a fresh comparison of all three raw campaigns.
    comp = comparison / "tables/comparison"
    out["reproducibility"] = {}
    for file, field in [("tier_a_identity.csv", "equal"), ("tier_b_model.csv", "digest_equal_all"),
                        ("tier_c_outcomes.csv", "same"), ("tier_e_claims.csv", "same_claim")]:
        rr = rows(comp / file)
        out["reproducibility"][file] = {"n": len(rr), "true": sum(r[field] == "True" for r in rr)}
    rr = rows(comp / "tier_d_performance.csv")
    out["reproducibility"]["performance"] = {"n": len(rr), "flagged": sum(r["flag_gt_25pct"] == "True" for r in rr)}
    # Recompute point metrics from every committed OOF prediction (no fitting).
    evidence = repo / "docs/research/mse-evaluation/evidence"
    with gzip.open(evidence / "predictions.csv.gz", "rt") as f:
        preds = list(csv.DictReader(f))
    by = collections.defaultdict(list)
    for r in preds:
        by[(r["workload_id"], r["estimator"], r["feature_set"])].append(r)
    metrics = rows(evidence / "metrics.csv")
    maxerr = collections.defaultdict(float)
    for m in metrics:
        rr = by[(m["workload_id"], m["estimator"], m["feature_set"])]
        y = np.array([float(r["observed_error"]) for r in rr])
        p = np.array([float(r["prediction_raw"]) for r in rr])
        if m["prediction_version"] == "clipped_0_1":
            p = np.clip(p, 0, 1)
        mse = float(np.mean((y-p)**2))
        values = {"mse": mse, "rmse": np.sqrt(mse), "mae": float(np.mean(abs(y-p))),
                  "r2": 1 - float(np.sum((y-p)**2) / np.sum((y-y.mean())**2)),
                  "auroc": roc_auc_score([int(r["target"]) for r in rr], p)}
        for field, value in values.items():
            maxerr[field] = max(maxerr[field], abs(value - float(m[field])))
    decision = rows(evidence / "decision_rules.csv")
    parity = rows(evidence / "parity_checks.csv")
    out["mse"] = {"prediction_rows": len(preds), "metric_rows": len(metrics),
                  "metric_max_absolute_error": dict(maxerr),
                  "full_rule_passes": sum(r["meets_full_practical_effect_rule"] == "True" for r in decision),
                  "full_rule_rows": len(decision),
                  "nonlinear_passes": sum(r["meets_nonlinear_familiarity_rule"] == "True" for r in decision if r["estimator"] != "ols"),
                  "nonlinear_rows": sum(r["estimator"] != "ols" for r in decision),
                  "recorded_parity_passes": sum(r["pass"] == "True" for r in parity)}
    with gzip.open(evidence / "predictions.csv.gz", "rb") as f:
        decompressed_hash = hashlib.sha256(f.read()).hexdigest()
    expected = next(l.split()[0] for l in (evidence / "source-output-SHA256SUMS.txt").read_text().splitlines()
                    if l.endswith("  predictions.csv"))
    assert decompressed_hash == expected
    out["mse"]["decompressed_prediction_sha256"] = decompressed_hash
    # Conditional MSE intervals from frozen predictions, with the published day draws.
    mse_intervals = []
    boot_by_est = collections.defaultdict(list)
    for wid, est, feat in sorted(by):
        if feat != "full":
            continue
        first = by[(wid, est, "full")]
        second = by[(wid, est, "psi_uncertainty")]
        assert [r["batch_t"] for r in first] == [r["batch_t"] for r in second]
        y = np.array([float(r["observed_error"]) for r in first])
        delta = (y-np.array([float(r["prediction_raw"]) for r in first]))**2 - (
            y-np.array([float(r["prediction_raw"]) for r in second]))**2
        days = np.array([r["held_out_day"] for r in first])
        names = np.array(sorted(set(days)))
        choices = np.random.default_rng(0).choice(names, (1000, len(names)), replace=True)
        sums = {d: delta[days == d].sum() for d in names}
        nums = {d: int((days == d).sum()) for d in names}
        bootstrap = np.array([sum(sums[d] for d in selected)/sum(nums[d] for d in selected)
                              for selected in choices])
        lo, hi = np.quantile(bootstrap, [.025, .975])
        mse_intervals.append({"workload": wid, "estimator": est, "delta_mse": float(delta.mean()),
                              "ci95": [lo, hi]})
        if first[0]["scenario"] == "S1":
            boot_by_est[est].append(bootstrap)
    out["mse"]["recomputed_full_minus_psi_intervals"] = mse_intervals
    out["mse"]["s1_equal_fold_ci95"] = {
        est: np.quantile(np.mean(bs, axis=0), [.025, .975]).tolist() for est, bs in boot_by_est.items()
    }
    pc = rows(evidence / "paired_comparisons.csv")
    interval_errors = []
    for r in mse_intervals:
        m = next(m for m in pc if m["workload_id"] == r["workload"] and m["estimator"] == r["estimator"]
                 and m["contrast_name"] == "full_vs_psi_uncertainty" and m["metric"] == "mse")
        interval_errors.extend([abs(r["ci95"][0]-float(m["ci95_lo"])), abs(r["ci95"][1]-float(m["ci95_hi"]))])
    out["mse"]["paired_mse_ci_max_error"] = max(interval_errors)
    rule_recomputed = []
    for r in decision:
        passed = ((1-float(r["full_mse"])/float(r["psi_uncertainty_mse"])) >= .05
                  and float(r["delta_mse_ci95_hi"]) < 0
                  and r["full_mse_below_uncertainty"] == "True"
                  and r["full_mse_below_constant"] == "True"
                  and int(r["favorable_s0_days_or_s1_folds"]) >= int(r["consistency_required"]))
        assert passed == (r["meets_full_practical_effect_rule"] == "True")
        rule_recomputed.append(passed)
    out["mse"]["full_rule_recomputed_from_component_fields"] = sum(rule_recomputed)
    original_contrast = rows(repo / "docs/results/tables/psi_knn_contrast.csv")
    rng = np.random.default_rng(0)
    out["original_s1_auroc_fold_bootstrap"] = {}
    for use_uncertainty in ("False", "True"):
        rr = [r for r in original_contrast if r["scenario"] == "S1"
              and r["workload_id"] != "all folds" and r["with_maxprob"] == use_uncertainty]
        vals = np.array([float(r["d_auroc"]) for r in rr])
        samples = [rng.choice(vals, len(vals)).mean() for _ in range(1000)]
        out["original_s1_auroc_fold_bootstrap"][use_uncertainty] = {
            "mean": float(vals.mean()), "ci95": np.quantile(samples, [.025, .975]).tolist()}
    s0id = next(w for w, est, f in by if by[(w, est, f)][0]["scenario"] == "S0")
    aa, bb = by[(s0id, "ols", "full")], by[(s0id, "ols", "psi_uncertainty")]
    day = np.array([r["held_out_day"] for r in aa])
    target = np.array([int(r["target"]) for r in aa])
    pa, pb = (np.array([float(r["prediction_raw"]) for r in rr]) for rr in (aa, bb))
    days = sorted(set(day))
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(1000):
        ix = np.concatenate([np.flatnonzero(day == d) for d in rng.choice(days, len(days))])
        if len(np.unique(target[ix])) == 2:
            diffs.append(roc_auc_score(target[ix], pa[ix])-roc_auc_score(target[ix], pb[ix]))
    out["s0_auroc_from_preserved_ols_predictions"] = {
        "point": roc_auc_score(target, pa)-roc_auc_score(target, pb),
        "ci95": np.quantile(diffs, [.025, .975]).tolist()}
    # Prior-study claims are checked against committed summaries, not reconstructed trials.
    prior = repo / "experiments/cesnet-tls22/evidence"
    stats = json.loads((prior / "m1_m3_20261127/stats.json").read_text())
    color = next(r for r in stats["results"] if r["matrix"] == "B_reference" and r["rows"] == 1000000)
    m = json.loads((prior / "m4m1_20261128/report/summary.json").read_text())
    out["prior_summary_arithmetic"] = {
        "FS_B_1m_colors": color["colors"],
        "FS_B_1m_threshold": color["threshold"],
        "rrr_token_byte_savings": {
            fs: 1-m["sizes"][fs+"/rrr_tokens"]["file_bytes"]/m["sizes"][fs+"/plain_tokens"]["file_bytes"]
            for fs in ("A", "B")
        },
        "m4m1_recorded_correctness": m["correctness"],
        "m4q_summary_trial_counts": {
            size: json.loads((prior / f"m4q_20261128/reports_{size}/summary.json").read_text())["trials"]
            for size in ("100k", "1m")
        },
        "m4q_smoke_metadata_expected_trials": sum(
            len(d["arms"])*len(d["configs"])*d["reps"] for d in
            (json.loads(p.read_text()) for p in (prior / "m4q_20261128/runs").glob("smoke*meta.json"))
        ),
    }
    q = m["query"]
    out["prior_summary_arithmetic"]["rrr_tradeoff"] = {}
    for fs in ("A", "B"):
        ck = q[fs+"/ck/load/b1/tight"]
        plain = q[fs+"/plain_tokens/heap/b1/tight"]
        rrr = q[fs+"/mantis/heap/b1/tight"]
        out["prior_summary_arithmetic"]["rrr_tradeoff"][fs] = {
            "ck_qps": ck["qps"], "mantis_qps": rrr["qps"], "ck_over_mantis_qps": ck["qps"]/rrr["qps"],
            "ck_query_vmhwm_mib": ck["query_vmhwm_mib"], "plain_query_vmhwm_mib": plain["query_vmhwm_mib"],
            "mantis_query_vmhwm_mib": rrr["query_vmhwm_mib"],
            "rss_reduction": 1-rrr["query_vmhwm_mib"]/ck["query_vmhwm_mib"],
            "streaming_fraction_of_reduction": (ck["query_vmhwm_mib"]-plain["query_vmhwm_mib"])/
                                               (ck["query_vmhwm_mib"]-rrr["query_vmhwm_mib"]),
        }
        # The historical 70–140x claim compares streamed plain to run-2 rrr_classes,
        # not ck to run-1 mantis. Keep that distinct from the ratios above.
        out["prior_summary_arithmetic"]["rrr_tradeoff"][fs]["plain_over_run2_rrr_classes_qps"] = {
            rad: q[fs+"/plain_tokens/heap/b1/"+rad]["qps"] /
                 q[fs+"/rrr_classes/heap/b1/"+rad]["qps"] for rad in ("tight", "broad")
        }
    # Preserve only sanitized source identities and hashes, not local paths or data.
    out["verified_raw_sources"] = sources
    log = a.test_log.read_text()
    out["closure_test_log"] = {"sha256": sha(a.test_log),
                              "result_lines": [s for s in log.splitlines() if s.startswith(("Ran ", "OK", "FAILED"))]}
    a.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print("Wrote audit calculations; raw files verified:", len(sources))


if __name__ == "__main__":
    main()

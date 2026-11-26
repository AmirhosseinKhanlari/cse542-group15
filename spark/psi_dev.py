"""Distributed PSI on the fixed development workload (flow-retrieval-agent-handoff.md, section 1).

PSI-only monitoring of the 130 development windows x 1,000 flows (results/parallel_store_20261125: one
Parquet file per window, eight ordered row groups of 125 rows, columns id and x) across EC2 worker hosts,
with Spark as the transport. No forest, inference, flags, labels or retraining.

* Workers receive versioned tasks (WIRE) naming the run, replica, window, shard, row count and row digest,
  feature order and the frozen reference/threshold hashes. They bin with drift_psi.bin_indices and return
  integer counts per feature/bin and valid-row totals per feature (the counting of
  pipeline/parallel_replay.map_partition, without the forest).
* The coordinator (the Spark driver) checks membership, identities, digests and completeness, drops exact
  duplicate results and rejects conflicting ones, sums the counts, then smooths and computes PSI and the PSI
  alarm once per window with drift_psi._smooth, drift_psi.psi and drift_psi.alarms. PSI values are never
  averaged across workers.
* Partition scheme (fixed within a strong-scaling series): windows per Spark job, shards per task and jobs
  in flight. One window per job and one shard per task gives per-window latency; batching amortises
  Spark's per-job and per-task scheduling cost.
* Every run is compared with the direct sequential reference on the same instance type (exact counts, valid
  totals, NaN masks, PSI values and alarm flags; first differing window reported) and replica 0 with the
  saved development trace (bounded_memory_profile events.jsonl, PSI component only).

Subcommands (from the repository root):
  validate   check the store manifest, shard and sidecar digests, row identities and the capture allowlist
  run        time one mode (sequential or spark) for given replica factors; append JSON lines
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
import hashlib
import json
import os
from pathlib import Path
import pickle
import platform
import socket
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "drift_detection", ROOT / "spark"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import drift_psi as psi  # noqa: E402
import psi_spark as ps   # noqa: E402  (file system helpers, REST metrics)

WIRE = "psi-dev/1"
STORE_MANIFEST_SHA256 = "8a428b95c3dbae5399becd0798e9d1f27351881953b354e2c0a15986f1537dc7"
REFERENCE_SHA256 = "374ccca5ddbd94a9e08cc6133d68745fc279eb38d06ea038f3e8bad6d1452cf6"
THRESHOLDS_SHA256 = "06a11c31664b27d86ed34dd6c08d53efb40ea10d3dfaf26e32792371cabb6076"
TRACE_SHA256 = "a55a284aceefa84229ccd0dde70da776d3e3c9123107099755eb51509d3a60ae"
STAGE_DIR = "/tmp/psi_dev_store"


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_bytes(uri: str) -> bytes:
    fs, path = ps._fs_and_path(uri)
    with fs.open_input_stream(path) as fh:
        return fh.read()


def row_digest(ids) -> str:
    """pipeline.parallel_replay.row_digest."""
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


# ------------------------------------------------------------------ tasks and worker side
@dataclass(frozen=True)
class Task:
    wire: str
    run_id: str
    replica: int
    window: int
    shard: int
    file: str          # worker file name in the store
    offset: int
    rows: int
    row_hash: str
    features_sha256: str
    reference_sha256: str
    thresholds_sha256: str


def make_tasks(manifest: dict, run_id: str, replicas: int, features_sha: str, ref_sha: str, thr_sha: str):
    """[(replica, window, [Task per shard])] in window order; replicas keep the windows' boundaries and get
    their own (replica, window) identities, never merged with the original window."""
    out = []
    for r in range(replicas):
        for b in manifest["batches"]:
            tasks = [Task(WIRE, run_id, r, int(b["batch_id"]), int(p["part"]), b["worker_file"], int(p["offset"]),
                          int(p["rows"]), p["row_hash"], features_sha, ref_sha, thr_sha) for p in b["parts"]]
            out.append((r, int(b["batch_id"]), tasks))
    return out


def _local_copy(store: str, file: str) -> str:
    return os.path.join(STAGE_DIR, os.path.basename(store.rstrip("/")), file)


def stage_store(store: str, files: dict) -> str:
    """Copy every worker file of the store to this host's local disk once (file lock), checking digests."""
    import fcntl                       # Linux/macOS only (EC2 workers); not needed on import
    os.makedirs(STAGE_DIR, exist_ok=True)
    with open(os.path.join(STAGE_DIR, ".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, digest in files.items():
            local = _local_copy(store, name)
            if os.path.exists(local) and sha_bytes(Path(local).read_bytes()) == digest:
                continue
            data = read_bytes(f"{store.rstrip('/')}/{name}")
            if sha_bytes(data) != digest:
                raise ValueError(f"staged {name}: digest mismatch")
            os.makedirs(os.path.dirname(local), exist_ok=True)
            Path(local + ".part").write_bytes(data)
            os.replace(local + ".part", local)
    return socket.gethostname()


def count_shard(task: Task, store: str, source: str, ref_bytes: bytes, thr_sha: str, features: list):
    """Worker: read one shard (row group), bin with the detector's bin_indices, return integer counts."""
    import pandas as pd
    import pyarrow.parquet as pq
    if task.wire != WIRE:
        raise ValueError(f"wire version {task.wire} != {WIRE}")
    if (task.reference_sha256, task.thresholds_sha256) != (sha_bytes(ref_bytes), thr_sha):
        raise ValueError("worker reference/threshold version mismatch")
    if task.features_sha256 != sha_bytes(json.dumps(features).encode()):
        raise ValueError("worker feature order mismatch")
    ref = json.loads(ref_bytes)
    t0 = time.perf_counter()
    if source == "staged":
        path = _local_copy(store, task.file)
        pf, nbytes = pq.ParquetFile(path), None
    else:
        fs, path = ps._fs_and_path(f"{store.rstrip('/')}/{task.file}")
        pf = pq.ParquetFile(fs.open_input_file(path))
    meta = pf.metadata.row_group(task.shard)
    nbytes = sum(meta.column(i).total_compressed_size for i in range(meta.num_columns))
    table = pf.read_row_group(task.shard, columns=["id", "x"], use_threads=False)
    ids = table["id"].to_numpy()
    if len(ids) != task.rows or row_digest(ids) != task.row_hash:
        raise ValueError(f"window {task.window} shard {task.shard}: row identity mismatch")
    x = np.frombuffer(b"".join(table["x"].to_pylist()), dtype=np.float32).reshape(len(ids), len(features))
    read_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    bins = psi.bin_indices(ref, pd.DataFrame(x, columns=features))
    counts = [np.bincount(bins[bins[:, j] >= 0, j], minlength=len(r["expected"])).astype(np.int64)
              for j, r in enumerate(ref.values())]
    valid = [int((bins[:, j] >= 0).sum()) for j in range(len(ref))]
    bin_s = time.perf_counter() - t0
    result = {"task": task, "rows": len(ids), "row_hash": row_digest(ids), "counts": counts, "valid": valid,
              "read_s": read_s, "bin_s": bin_s, "bytes_read": nbytes, "source": source,
              "host": socket.gethostname(), "pid": os.getpid()}
    result["payload_bytes"] = len(pickle.dumps(result, protocol=5))
    return result


# ------------------------------------------------------------------ coordinator side
def _same(a: dict, b: dict) -> bool:
    return (a["task"] == b["task"] and a["row_hash"] == b["row_hash"] and a["valid"] == b["valid"]
            and all(np.array_equal(x, y) for x, y in zip(a["counts"], b["counts"])))


def reduce_window(tasks: list, results: list, ref: dict, thr) -> dict:
    """Check and combine one window's shard results, then smooth, compute PSI and the PSI alarm once
    (pipeline.parallel_replay.reduce_batch, PSI-only)."""
    expected = {t.shard: t for t in tasks}
    by_shard, duplicates = {}, 0
    for r in results:
        t = r["task"]
        if expected.get(t.shard) != t:
            raise ValueError(f"window {tasks[0].window}: unexpected or stale result for shard {t.shard}")
        if t.shard in by_shard:
            if not _same(by_shard[t.shard], r):
                raise ValueError(f"window {t.window} shard {t.shard}: conflicting duplicate results")
            duplicates += 1
            continue
        by_shard[t.shard] = r
    missing = sorted(set(expected) - set(by_shard))
    if missing:
        raise ValueError(f"window {tasks[0].window}: missing shards {missing}")
    offset = 0
    for t in sorted(tasks, key=lambda t: t.offset):
        r = by_shard[t.shard]
        if t.offset != offset or r["rows"] != t.rows or r["row_hash"] != t.row_hash:
            raise ValueError(f"window {t.window} shard {t.shard}: identity, order or length mismatch")
        offset += t.rows
    counts = [np.zeros(len(r["expected"]), dtype=np.int64) for r in ref.values()]
    valid = np.zeros(len(ref), dtype=np.int64)
    for t in tasks:
        r = by_shard[t.shard]
        if len(r["counts"]) != len(counts):
            raise ValueError("histogram feature count mismatch")
        for target, part in zip(counts, r["counts"]):
            if part.dtype != np.int64 or part.shape != target.shape or (part < 0).any():
                raise ValueError("invalid histogram")
            target += part
        valid += np.asarray(r["valid"], dtype=np.int64)
    if not np.array_equal(valid, [c.sum() for c in counts]):
        raise ValueError("valid totals do not match the counts")
    values = np.array([psi.psi(np.asarray(r["expected"]), psi._smooth(c)) if c.any() else np.nan
                       for c, r in zip(counts, ref.values())])
    alarm = psi.alarms(psi.WindowStats(values, np.nan, np.nan, np.nan, np.nan, offset), thr)
    return {"replica": tasks[0].replica, "window": tasks[0].window, "rows": offset, "counts": counts,
            "valid": valid, "psi": values, "k": int(alarm["k"]), "psi_alarm": bool(alarm["psi"]),
            "duplicates": duplicates}


def windows_digest(windows: list) -> str:
    h = hashlib.sha256()
    for w in windows:
        h.update(np.asarray([w["replica"], w["window"], w["rows"], w["k"], int(w["psi_alarm"])], "<i8").tobytes())
        h.update(np.asarray(w["valid"], "<i8").tobytes())
        for c in w["counts"]:
            h.update(np.asarray(c, "<i8").tobytes())
        h.update(np.asarray(w["psi"], "<f8").tobytes())
    return h.hexdigest()


def first_mismatch(a: list, b: list):
    """None if identical; otherwise the first differing window and field."""
    if len(a) != len(b):
        return {"field": "windows", "a": len(a), "b": len(b)}
    for x, y in zip(a, b):
        where = {"replica": x["replica"], "window": x["window"]}
        if (x["replica"], x["window"]) != (y["replica"], y["window"]):
            return {**where, "field": "order", "b": [y["replica"], y["window"]]}
        for field in ("rows", "k", "psi_alarm"):
            if x[field] != y[field]:
                return {**where, "field": field, "a": x[field], "b": y[field]}
        if not np.array_equal(x["valid"], y["valid"]):
            return {**where, "field": "valid", "a": x["valid"].tolist(), "b": y["valid"].tolist()}
        for j, (c, d) in enumerate(zip(x["counts"], y["counts"])):
            if not np.array_equal(c, d):
                return {**where, "field": "counts", "feature": j, "a": c.tolist(), "b": d.tolist()}
        if not np.array_equal(np.isnan(x["psi"]), np.isnan(y["psi"])):
            return {**where, "field": "nan_mask"}
        if not np.array_equal(x["psi"], y["psi"], equal_nan=True):
            j = int(np.flatnonzero(~((x["psi"] == y["psi"]) | np.isnan(x["psi"])))[0])
            return {**where, "field": "psi", "feature": j, "a": float(x["psi"][j]), "b": float(y["psi"][j])}
    return None


def _find(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            found = _find(v, key)
            if found is not None:
                return found
    return None


def compare_trace(windows: list, trace_text: str) -> dict:
    """Replica 0 against the saved development trace: identical PSI alarm flags required; PSI values
    compared exactly, with the largest difference reported (the trace was recorded on another platform)."""
    lines = [json.loads(line) for line in trace_text.splitlines() if line.strip()]
    base = [w for w in windows if w["replica"] == 0]
    if len(lines) != len(base):
        return {"ok": False, "reason": f"{len(lines)} trace lines vs {len(base)} windows"}
    worst, exact, first = 0.0, True, None
    for w, line in zip(base, lines):
        t_psi, t_alarm = _find(line, "psi"), _find(line, "psi_alarm")
        if t_psi is None or t_alarm is None:
            return {"ok": False, "reason": "trace line without psi / psi_alarm"}
        t_psi = np.asarray([np.nan if v is None else v for v in t_psi], dtype=float)
        if bool(t_alarm) != w["psi_alarm"] and first is None:
            first = {"window": w["window"], "field": "psi_alarm", "trace": bool(t_alarm), "run": w["psi_alarm"]}
        if not np.array_equal(np.isnan(t_psi), np.isnan(w["psi"])) and first is None:
            first = {"window": w["window"], "field": "nan_mask"}
        both = ~np.isnan(t_psi) & ~np.isnan(w["psi"])
        diff = float(np.max(np.abs(t_psi[both] - w["psi"][both]), initial=0.0))
        worst, exact = max(worst, diff), exact and diff == 0.0
    return {"ok": first is None, "alarms_equal": first is None, "psi_exact": exact, "psi_max_abs_diff": worst,
            "first_mismatch": first, "windows": len(base)}


# ------------------------------------------------------------------ execution
def run_sequential(plan, store, source, ref_bytes, thr, thr_sha, features):
    """Direct reference on the coordinator host: the same worker and reducer functions, in process."""
    ref = json.loads(ref_bytes)
    windows, lat, task_times, results_all = [], [], [], []
    start = time.perf_counter()
    for _, _, tasks in plan:
        t0 = time.perf_counter()
        results = [count_shard(t, store, source, ref_bytes, thr_sha, features) for t in tasks]
        windows.append(reduce_window(tasks, results, ref, thr))
        lat.append(time.perf_counter() - t0)
        results_all += results
    wall = time.perf_counter() - start
    return windows, {"wall_s": wall, "window_latency_s": lat, "results": results_all, "reduce_s": None}


def _count_group(group, args):
    return [count_shard(t, *args) for t in group]


def run_spark(spark, plan, store, source, ref_bytes, thr, thr_sha, features, in_flight,
              windows_per_job=1, shards_per_task=1):
    """Partition scheme: each Spark job carries `windows_per_job` consecutive windows; each task counts
    `shards_per_task` consecutive shards of one window. At most `in_flight` jobs are outstanding. A window's
    latency is its job's submit-to-collect time; windows are reduced and emitted in window order."""
    sc = spark.sparkContext
    ref = json.loads(ref_bytes)
    b = sc.broadcast((store, source, ref_bytes, thr_sha, features))
    jobs = [plan[i:i + windows_per_job] for i in range(0, len(plan), windows_per_job)]

    def one(j, items):
        sc.setJobGroup(f"psi-dev-job-{j}", "PSI counts")
        groups = [tasks[k:k + shards_per_task] for _, _, tasks in items for k in range(0, len(tasks), shards_per_task)]
        t0 = time.perf_counter()
        res = sc.parallelize(groups, len(groups)).flatMap(lambda g: _count_group(g, b.value)).collect()
        return res, t0, time.perf_counter()

    start = time.perf_counter()
    windows, lat, reduce_s, results_all = [], [], 0.0, []
    with ThreadPoolExecutor(max_workers=in_flight) as pool:
        futures = [pool.submit(one, j, items) for j, items in enumerate(jobs)]   # pool size bounds jobs in flight
        for items, fut in zip(jobs, futures):                                   # reduce in window order
            res, t0, t1 = fut.result()
            by_window = {}
            for r in res:
                by_window.setdefault((r["task"].replica, r["task"].window), []).append(r)
            r0 = time.perf_counter()
            for replica, window, tasks in items:
                windows.append(reduce_window(tasks, by_window.get((replica, window), []), ref, thr))
                lat.append(t1 - t0)
            reduce_s += time.perf_counter() - r0
            results_all += res
    wall = time.perf_counter() - start
    b.unpersist()
    return windows, {"wall_s": wall, "window_latency_s": lat, "results": results_all, "reduce_s": reduce_s}


def stage_on_workers(spark, store, files, n_hosts, tries=5):
    """Copy the store to every worker host's disk; repeat until as many hosts as executor hosts reported."""
    sc = spark.sparkContext
    slots = int(sc.defaultParallelism)
    seen = set()
    for _ in range(tries):
        seen |= set(sc.parallelize(range(slots * 4), slots * 4).map(lambda _: stage_store(store, files)).collect())
        if len(seen) >= n_hosts:
            return seen
    raise RuntimeError(f"staging reached {sorted(seen)}, expected {n_hosts} hosts")


def summarise(windows, timing, rows_per_window):
    res = timing["results"]
    lat = np.asarray(timing["window_latency_s"])
    task_t = np.asarray([r["read_s"] + r["bin_s"] for r in res])
    per_window = {}
    for r in res:
        per_window.setdefault((r["task"].replica, r["task"].window), []).append(r["read_s"] + r["bin_s"])
    stragglers = [max(v) / max(np.median(v), 1e-9) for v in per_window.values()]
    rows = sum(w["rows"] for w in windows)
    return {"wall_s": round(timing["wall_s"], 4), "windows": len(windows), "rows": rows,
            "rows_per_s": round(rows / timing["wall_s"], 1), "windows_per_s": round(len(windows) / timing["wall_s"], 3),
            "window_latency_p50_ms": round(float(np.percentile(lat, 50)) * 1000, 2),
            "window_latency_p95_ms": round(float(np.percentile(lat, 95)) * 1000, 2),
            "tasks": len(res), "task_read_s_sum": round(sum(r["read_s"] for r in res), 4),
            "task_bin_s_sum": round(sum(r["bin_s"] for r in res), 4),
            "task_s_median_ms": round(float(np.median(task_t)) * 1000, 3),
            "task_s_max_ms": round(float(task_t.max()) * 1000, 3),
            "straggler_ratio_p95": round(float(np.percentile(stragglers, 95)), 3),
            "reduce_smooth_alarm_s": None if timing["reduce_s"] is None else round(timing["reduce_s"], 4),
            "bytes_read": int(sum(r["bytes_read"] or 0 for r in res)),
            "result_payload_bytes": int(sum(r["payload_bytes"] for r in res)),
            "task_payload_bytes": int(sum(len(pickle.dumps(r["task"], protocol=5)) for r in res)),
            "hosts": sorted({r["host"] for r in res}), "duplicates": sum(w["duplicates"] for w in windows),
            "psi_alarms": sum(w["psi_alarm"] for w in windows)}


def save_windows(path, windows):
    np.savez_compressed(path, keys=np.asarray([[w["replica"], w["window"], w["rows"], w["k"], w["psi_alarm"]]
                                                for w in windows], dtype=np.int64),
                        valid=np.stack([w["valid"] for w in windows]), psi=np.stack([w["psi"] for w in windows]),
                        counts=np.stack([np.concatenate(w["counts"]) for w in windows]),
                        sizes=np.asarray([len(c) for c in windows[0]["counts"]]))


def load_windows(path):
    with np.load(path) as f:
        cuts = np.cumsum(f["sizes"])[:-1]
        return [{"replica": int(k[0]), "window": int(k[1]), "rows": int(k[2]), "k": int(k[3]),
                 "psi_alarm": bool(k[4]), "valid": v, "psi": p, "counts": np.split(c, cuts), "duplicates": 0}
                for k, v, p, c in zip(f["keys"], f["valid"], f["psi"], f["counts"])]


# ------------------------------------------------------------------ CLI
def validate(args):
    """Coordinator-only checks before any task is published (labels and captures never reach workers)."""
    store = args.store.rstrip("/")
    manifest_bytes = read_bytes(f"{store}/manifest.json")
    report = {"manifest_sha256": sha_bytes(manifest_bytes)}
    if args.expect_manifest and report["manifest_sha256"] != args.expect_manifest:
        sys.exit(f"manifest SHA-256 {report['manifest_sha256']} is not the expected {args.expect_manifest}")
    for name, uri, expected in (("reference", args.reference, REFERENCE_SHA256),
                                ("thresholds", args.thresholds, THRESHOLDS_SHA256),
                                ("trace", args.trace, TRACE_SHA256)):
        if uri:
            got = sha_bytes(read_bytes(uri))
            report[f"{name}_sha256"] = got
            if args.strict_hashes and got != expected:
                sys.exit(f"{name}: SHA-256 {got} is not the handoff's {expected}")
    manifest = json.loads(manifest_bytes)
    allowed, check_not_reserved = None, None
    if not args.no_allowlist:
        from pipeline.app_groups import AppGroups
        from pipeline.reserve import check_not_reserved
        allowed = AppGroups.load("splits/app_groups_v3.json").replay
    import pyarrow.parquet as pq
    import io
    rows = 0
    for b in manifest["batches"]:
        data = read_bytes(f"{store}/{b['worker_file']}")
        if sha_bytes(data) != b["worker_sha256"]:
            sys.exit(f"{b['worker_file']}: digest mismatch")
        pf = pq.ParquetFile(io.BytesIO(data))
        if pf.metadata.num_row_groups != len(b["parts"]):
            sys.exit(f"{b['worker_file']}: {pf.metadata.num_row_groups} row groups, manifest {len(b['parts'])}")
        if set(pf.schema_arrow.names) != {"id", "x"}:
            sys.exit(f"{b['worker_file']}: worker files must hold only id and x")
        for p in b["parts"]:
            ids = pf.read_row_group(p["part"], columns=["id"])["id"].to_numpy()
            if len(ids) != p["rows"] or row_digest(ids) != p["row_hash"]:
                sys.exit(f"{b['worker_file']} part {p['part']}: row identity mismatch")
            rows += len(ids)
        side = read_bytes(f"{store}/{b['sidecar_file']}")
        if sha_bytes(side) != b["sidecar_sha256"]:
            sys.exit(f"{b['sidecar_file']}: digest mismatch")
        if allowed is not None:
            caps = pq.read_table(io.BytesIO(side), columns=["cap"])["cap"].to_pylist()
            check_not_reserved(caps)
            if not set(caps) <= allowed:
                sys.exit(f"{b['sidecar_file']}: captures outside the development replay allowlist")
    report.update(windows=len(manifest["batches"]), rows=rows, schema=manifest["schema"],
                  allowlist="checked" if allowed is not None else "skipped (test)")
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def run(args):
    import resource                    # Linux/macOS only
    store = args.store.rstrip("/")
    manifest = json.loads(read_bytes(f"{store}/manifest.json"))
    features = list(manifest["schema"])
    ref_bytes, thr_bytes = read_bytes(args.reference), read_bytes(args.thresholds)
    ref = json.loads(ref_bytes)
    if list(ref) != features:
        sys.exit("reference feature order differs from the store schema")
    thr = psi.Thresholds(**json.loads(thr_bytes))
    hashes = (sha_bytes(json.dumps(features).encode()), sha_bytes(ref_bytes), sha_bytes(thr_bytes))
    trace = read_bytes(args.trace).decode() if args.trace else None
    files = {b["worker_file"]: b["worker_sha256"] for b in manifest["batches"]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out = open(args.out, "a")

    spark, session_s, nodes = None, 0.0, 1
    if args.mode == "spark":
        from pyspark.sql import SparkSession
        t0 = time.perf_counter()
        builder = SparkSession.builder.appName(f"psi-dev w{args.workers}")
        conf = {"spark.executor.processTreeMetrics.enabled": "true", "spark.executor.metrics.pollingInterval": "500ms",
                "spark.executor.memory": args.executor_memory, "spark.pyspark.python": sys.executable,
                "spark.ui.showConsoleProgress": "false", "spark.speculation": "false",
                "spark.executor.cores": str(args.cores_per_worker),
                "spark.cores.max": str(args.workers * args.cores_per_worker)}
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            conf[f"spark.executorEnv.{k}"] = "1"
        for k, v in conf.items():
            builder = builder.config(k, v)
        spark = builder.getOrCreate()
        for f in (psi.__file__, ps.__file__, __file__):
            spark.sparkContext.addPyFile(f)
        deadline = time.time() + 180
        while time.time() < deadline and ps.executor_peaks(spark)["executors"] < args.workers:
            time.sleep(1)
        if ps.executor_peaks(spark)["executors"] < args.workers:
            sys.exit(f"fewer than {args.workers} executors registered")
        session_s = time.perf_counter() - t0
        nodes = args.workers + 1
    base = {"suite": "distributed_psi", "mode": args.mode, "workers": args.workers, "label": args.label,
            "in_flight_jobs": args.in_flight if args.mode == "spark" else 1,
            "windows_per_job": args.windows_per_job if args.mode == "spark" else 1,
            "shards_per_task": args.shards_per_task if args.mode == "spark" else 8,
            "cores_per_worker": args.cores_per_worker if args.mode == "spark" else 1, "numeric_threads": 1,
            "session_start_s": round(session_s, 3), "nodes_billed": nodes, "price_per_hour": args.price_per_hour,
            "python": platform.python_version(), "numpy": np.__version__, "store": store,
            "manifest_sha256": sha_bytes(read_bytes(f"{store}/manifest.json")), "wire": WIRE}

    for replicas in args.replicas:
        plan = make_tasks(manifest, args.label or "run", replicas, *hashes)
        truth_path = Path(args.truth_dir) / f"sequential_r{replicas}.npz" if args.truth_dir else None
        truth = load_windows(truth_path) if truth_path and truth_path.exists() else None
        for phase, source, repeats in (("cold", "s3", 1), ("warm", "staged", args.repeats)):
            if phase == "cold" and (args.only_warm or replicas not in args.cold_replicas):
                continue
            if source == "staged":
                if args.mode == "spark":
                    hosts = {e["host"] for e in ps.executor_peaks(spark)["executor_peaks"] if e["active"]}
                    stage_on_workers(spark, store, files, len(hosts))
                else:
                    stage_store(store, files)
            for rep in range(repeats):
                if args.mode == "spark":
                    windows, timing = run_spark(spark, plan, store, source, ref_bytes, thr, hashes[2], features,
                                                args.in_flight, args.windows_per_job, args.shards_per_task)
                else:
                    windows, timing = run_sequential(plan, store, source, ref_bytes, thr, hashes[2], features)
                if replicas > 1:                       # every replica must equal its original window
                    original = {w["window"]: w for w in windows if w["replica"] == 0}
                    for w in windows:
                        mm = first_mismatch([dict(w, replica=0)], [original[w["window"]]])
                        if mm:
                            raise SystemExit(f"replica {w['replica']} window {w['window']} differs: {mm}")
                if truth is None and args.mode == "sequential" and truth_path:
                    truth_path.parent.mkdir(parents=True, exist_ok=True)
                    save_windows(truth_path, windows)
                    truth = load_windows(truth_path)
                mismatch = first_mismatch(windows, truth) if truth is not None else None
                line = dict(base, replicas=replicas, phase=phase, source=source, repeat=rep,
                            **summarise(windows, timing, 1000), results_sha256=windows_digest(windows),
                            equal_sequential=(mismatch is None) if truth is not None else None,
                            first_mismatch=mismatch,
                            driver_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
                if trace:
                    line["trace"] = compare_trace(windows, trace)
                if phase == "cold" and args.mode == "spark":
                    line["cold_end_to_end_s"] = round(session_s + timing["wall_s"], 3)
                line["cost_usd"] = round(nodes * args.price_per_hour * timing["wall_s"] / 3600, 6)
                line["cost_per_million_flows_usd"] = round(line["cost_usd"] / line["rows"] * 1e6, 6)
                if spark is not None:
                    line.update(ps.executor_peaks(spark))
                out.write(json.dumps(line, default=str) + "\n")
                out.flush()
                print(f"{args.mode} w{args.workers} x{replicas} {phase} rep {rep}: {timing['wall_s']:.3f} s, "
                      f"{line['windows_per_s']} windows/s, p95 {line['window_latency_p95_ms']} ms, "
                      f"equal: {line['equal_sequential']}, trace: {line.get('trace', {}).get('ok')}")
                if mismatch is not None or (trace and not line["trace"]["ok"]):
                    print(f"ERROR: first mismatch {mismatch}, trace {line.get('trace')}", file=sys.stderr)
                    os._exit(3)
    out.close()
    if spark is not None:
        spark.stop()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("validate", "run"):
        c = sub.add_parser(name)
        c.add_argument("--store", required=True, help="parallel_store directory (local or s3://)")
        c.add_argument("--reference", required=True)
        c.add_argument("--thresholds", required=True)
        c.add_argument("--trace", help="saved development events.jsonl (PSI component compared)")
    v = sub.choices["validate"]
    v.add_argument("--expect-manifest", default=STORE_MANIFEST_SHA256)
    v.add_argument("--strict-hashes", action="store_true", help="require the handoff's reference/threshold/trace hashes")
    v.add_argument("--no-allowlist", action="store_true", help="skip the capture allowlist (synthetic tests only)")
    v.add_argument("--out", required=True)
    r = sub.choices["run"]
    r.add_argument("--mode", choices=["sequential", "spark"], required=True)
    r.add_argument("--workers", type=int, default=0)
    r.add_argument("--replicas", type=int, nargs="+", default=[1])
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--in-flight", type=int, default=8, help="jobs outstanding at once (fixed across worker counts)")
    r.add_argument("--windows-per-job", type=int, default=1, help="consecutive windows per Spark job")
    r.add_argument("--shards-per-task", type=int, default=1, help="consecutive shards of a window per Spark task")
    r.add_argument("--cores-per-worker", type=int, default=2)
    r.add_argument("--executor-memory", default="5g")
    r.add_argument("--truth-dir", help="where the sequential reference results are saved and read")
    r.add_argument("--only-warm", action="store_true")
    r.add_argument("--cold-replicas", type=int, nargs="+", default=[1],
                   help="replica factors that also get a cold run from S3 (cold measures S3 access and start-up)")
    r.add_argument("--price-per-hour", type=float, default=0.0)
    r.add_argument("--label", default="")
    r.add_argument("--out", required=True)
    args = p.parse_args(argv)
    {"validate": validate, "run": run}[args.command](args)


if __name__ == "__main__":
    # Run through the importable module, so tasks pickle as psi_dev.Task (executors cannot load __main__).
    import psi_dev
    psi_dev.main()

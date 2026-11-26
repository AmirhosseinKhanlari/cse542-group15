"""Distributed PSI histogram counts on Spark: the RQ3 variants and their measurements.

PSI needs, for every window w, feature f and reference bin b, the count of finite values of f in w
that fall in b. Every variant computes exactly these integer counts from the same partitioned Parquet
input, with the same binning as drift_detection/drift_psi.py (np.searchsorted(edges, x, side="left"),
NaN/inf left out). PSI itself is then computed on the driver with drift_psi's formula, so PSI values
are identical whenever the counts are.

Variants (the map function is shared by D1-D3, so they differ only in how the counts are aggregated):
  S   sequential: the driver reads the files one by one and adds numpy histograms (no Spark job)
  D1  per-value pairs ((w, f, b), 1) -> partitionBy -> count  (no combining: every pair is shuffled)
  D2  per-value pairs ((w, f, b), 1) -> reduceByKey(add)       (map-side combiner)
  D3  per-value rows (w, f, b) -> DataFrame groupBy().count()  (Spark SQL partial aggregation)
  D4  per-partition numpy histograms ((w, f), counts) -> reduceByKey(np.add)   (in-mapper combining)

Input files are read with pyarrow inside each task (local paths or s3://bucket/prefix), so no Hadoop
S3 connector is needed. One Parquet file is one input split / map task.
"""
from __future__ import annotations

import hashlib
import json
import operator
import struct
import time
import urllib.request
from dataclasses import dataclass

import numpy as np

EPS = 1e-4                       # drift_psi.EPS: floor for empty bins
VARIANTS = ("S", "D1", "D2", "D3", "D4")


# ------------------------------------------------------------------ reference and binning
def load_reference(path_or_obj) -> dict:
    """Reference written by prepare_psi_data.py: {feature: {"edges": [...], "expected": [...]}}."""
    if isinstance(path_or_obj, dict):
        return path_or_obj
    return json.loads(read_text(path_or_obj))


def bin_columns(ref: dict, table_columns: dict) -> list[np.ndarray]:
    """Per feature (in reference order), the bin index of each row, or -1 for NaN/inf.
    Identical to drift_psi.bin_indices: searchsorted(edges, x, side='left') on finite values."""
    out = []
    for f, r in ref.items():
        x = np.asarray(table_columns[f], dtype=float)
        b = np.full(len(x), -1, dtype=np.int64)
        ok = np.isfinite(x)
        b[ok] = np.searchsorted(np.asarray(r["edges"], dtype=float), x[ok], side="left")
        out.append(b)
    return out


def n_bins(ref: dict) -> list[int]:
    return [len(r["edges"]) + 1 for r in ref.values()]


def smooth(counts: np.ndarray) -> np.ndarray:
    """drift_psi._smooth."""
    p = counts / max(counts.sum(), 1.0)
    p = np.clip(p, EPS, None)
    return p / p.sum()


def feature_psi(c: np.ndarray, exp: np.ndarray) -> float:
    """PSI of one window and feature from its bin counts; NaN without finite values (drift_psi)."""
    if c.sum() == 0:
        return float("nan")
    a = smooth(c.astype(float))
    return float(np.sum((a - exp) * np.log(a / exp)))


def expected(ref: dict) -> list[np.ndarray]:
    return [np.asarray(r["expected"], dtype=float) for r in ref.values()]


def psi_table(ref: dict, counts: dict) -> np.ndarray:
    """(windows x features) PSI from dense counts {window: [array per feature]}; NaN where a window has
    no finite value of a feature (drift_psi.psi_from_bins)."""
    exps = expected(ref)
    windows = sorted(counts)
    res = np.full((len(windows), len(exps)), np.nan)
    for i, w in enumerate(windows):
        for j, exp in enumerate(exps):
            res[i, j] = feature_psi(counts[w][j], exp)
    return res


# ------------------------------------------------------------------ order-independent exact digests
# For large scales the counts stay on the executors: each (window, feature) is finalised where it is
# reduced, and only these digests reach the driver. A digest is the sum (mod 2^64) of a 64-bit BLAKE2b
# hash of every key with its counts or PSI value, so it does not depend on partitioning or order.
MASK = (1 << 64) - 1
NAN = struct.pack("<d", float("nan"))


def _h(data: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def key_digests(w: int, j: int, c: np.ndarray, exp: np.ndarray) -> tuple[int, int, int, int]:
    """(keys, finite values, counts hash, PSI hash) of one finalised (window, feature)."""
    c = np.asarray(c, dtype="<i8")
    head = struct.pack("<qi", int(w), int(j))
    psi = feature_psi(c, exp)
    psi_bytes = NAN if psi != psi else struct.pack("<d", psi)
    return 1, int(c.sum()), _h(head + c.tobytes()), _h(head + psi_bytes)


def add_digests(a, b):
    return a[0] + b[0], a[1] + b[1], (a[2] + b[2]) & MASK, (a[3] + b[3]) & MASK


def digest_of_counts(ref: dict, counts: dict) -> dict:
    """The same digests for counts held on the driver ({window: [array per feature]})."""
    exps = expected(ref)
    total = (0, 0, 0, 0)
    for w, row in counts.items():
        for j, c in enumerate(row):
            total = add_digests(total, key_digests(w, j, c, exps[j]))
    return as_digest(total)


def as_digest(t) -> dict:
    return {"keys": t[0], "values": t[1], "counts_digest": f"{t[2]:016x}", "psi_digest": f"{t[3]:016x}"}


# ------------------------------------------------------------------ input files (local or S3)
def _fs_and_path(uri: str):
    import pyarrow.fs as pafs
    if uri.startswith("s3://"):
        return pafs.FileSystem.from_uri(uri)
    return pafs.LocalFileSystem(), uri


def read_text(uri: str) -> str:
    fs, path = _fs_and_path(uri)
    with fs.open_input_stream(path) as fh:
        return fh.read().decode()


def list_parts(uri: str) -> list[str]:
    """Parquet files under a directory URI, sorted, as URIs."""
    import pyarrow.fs as pafs
    fs, path = _fs_and_path(uri)
    infos = fs.get_file_info(pafs.FileSelector(path.rstrip("/"), recursive=False))
    files = sorted(i.path for i in infos if i.type == pafs.FileType.File and i.path.endswith(".parquet"))
    prefix = "s3://" if uri.startswith("s3://") else ""
    return [prefix + f for f in files]


def read_part(uri: str, columns: list[str]) -> dict:
    """{column: numpy array} for one Parquet file."""
    import pyarrow.parquet as pq
    fs, path = _fs_and_path(uri)
    table = pq.read_table(path, columns=columns, filesystem=fs)
    return {c: table.column(c).to_numpy(zero_copy_only=False) for c in columns}


# ------------------------------------------------------------------ map functions (run in the tasks)
def part_bins(uri: str, ref: dict, window: int):
    """Window id per row and bin columns for one file."""
    cols = read_part(uri, ["row_id", *ref])
    return cols["row_id"] // window, bin_columns(ref, cols)


def part_histograms(uri: str, ref: dict, window: int):
    """In-mapper combining: ((w, j), counts) for every window and feature present in one file."""
    return _histograms(ref, *part_bins(uri, ref, window))


def part_histograms_frame(frame, ref: dict, window: int):
    """part_histograms for rows already in memory (a pandas DataFrame with row_id)."""
    return _histograms(ref, frame["row_id"].to_numpy() // window,
                       bin_columns(ref, {f: frame[f].to_numpy() for f in ref}))


def _histograms(ref: dict, win: np.ndarray, bins: list[np.ndarray]):
    sizes = n_bins(ref)
    out = []
    for w in np.unique(win):
        rows = win == w
        for j, b in enumerate(bins):
            col = b[rows]
            col = col[col >= 0]
            out.append(((int(w), j), np.bincount(col, minlength=sizes[j]).astype(np.int64)))
    return out


def part_pairs(uri: str, ref: dict, window: int):
    """One ((w, j, b), 1) pair per finite value: the record stream D1-D3 aggregate."""
    win, bins = part_bins(uri, ref, window)
    for j, b in enumerate(bins):
        ok = b >= 0
        for w, k in zip(win[ok].tolist(), b[ok].tolist()):
            yield (w, j, k), 1


# ------------------------------------------------------------------ the variants
def _count_pairs(pairs):
    """Reduce side of D1: count the (key, 1) pairs that arrived in this partition."""
    counts: dict = {}
    for key, one in pairs:
        counts[key] = counts.get(key, 0) + one
    return iter(counts.items())


def dense(ref: dict, items) -> dict:
    """{window: [counts per feature]} from ((w, j, b), n) or ((w, j), array) items."""
    sizes = n_bins(ref)
    out: dict[int, list[np.ndarray]] = {}
    for key, value in items:
        w, j = int(key[0]), int(key[1])
        row = out.setdefault(w, [np.zeros(s, dtype=np.int64) for s in sizes])
        if len(key) == 3:
            row[j][int(key[2])] += int(value)
        else:
            row[j] += np.asarray(value, dtype=np.int64)
    return out


def sequential_digest(parts: list[str], ref: dict, window: int) -> dict:
    """S with bounded memory: read the files in row order, keep only the windows still open, and digest
    each window as soon as no later file can contain it (row_ids increase across sorted files)."""
    sizes, exps = n_bins(ref), expected(ref)
    total, open_rows = (0, 0, 0, 0), {}
    for i, uri in enumerate(parts):
        for (w, j), c in part_histograms(uri, ref, window):
            row = open_rows.setdefault(w, [np.zeros(n, dtype=np.int64) for n in sizes])
            row[j] += c
        nxt = first_window(parts[i + 1], window) if i + 1 < len(parts) else None
        for w in sorted(open_rows):
            if nxt is not None and w >= nxt:
                break
            for j, c in enumerate(open_rows.pop(w)):
                total = add_digests(total, key_digests(w, j, c, exps[j]))
    return as_digest(total)


def first_window(uri: str, window: int) -> int:
    """Smallest window id in a file, from the Parquet row_id statistics (no data read)."""
    import pyarrow.parquet as pq
    fs, path = _fs_and_path(uri)
    meta = pq.ParquetFile(fs.open_input_file(path)).metadata
    col = meta.schema.to_arrow_schema().get_field_index("row_id")
    lows = [meta.row_group(g).column(col).statistics.min for g in range(meta.num_row_groups)]
    return int(min(lows)) // window


def run_variant_reducers(spark, variant: str, parts: list[str], ref: dict, window: int) -> dict:
    """Like run_variant, but PSI is computed where each (window, feature) is reduced; returns digests.
    Implemented for S (streaming on the driver) and D4."""
    if variant == "S":
        return sequential_digest(parts, ref, window)
    if variant != "D4":
        raise ValueError(f"--psi-on reducers is implemented for S and D4, not {variant}")
    sc = spark.sparkContext
    ref_b = sc.broadcast(ref)
    exps_b = sc.broadcast(expected(ref))
    files = sc.parallelize(parts, len(parts))
    reduced = files.flatMap(lambda u: part_histograms(u, ref_b.value, window)).reduceByKey(np.add)
    total = reduced.map(lambda kv: key_digests(kv[0][0], kv[0][1], kv[1], exps_b.value[kv[0][1]])) \
                   .treeReduce(add_digests, depth=2)
    return as_digest(total)


def run_sequential(parts: list[str], ref: dict, window: int) -> dict:
    items = []
    for uri in parts:
        items.extend(part_histograms(uri, ref, window))
    return dense(ref, items)


def run_variant(spark, variant: str, parts: list[str], ref: dict, window: int) -> dict:
    if variant == "S":
        return run_sequential(parts, ref, window)
    sc = spark.sparkContext
    ref_b = sc.broadcast(ref)
    files = sc.parallelize(parts, len(parts))           # one task per input file
    if variant == "D4":
        pairs = files.flatMap(lambda u: part_histograms(u, ref_b.value, window))
        return dense(ref, pairs.reduceByKey(np.add).collect())
    records = files.flatMap(lambda u: part_pairs(u, ref_b.value, window))
    if variant == "D1":
        # No combining: every pair is shuffled as it is, then counted on the reduce side. (PySpark's
        # groupByKey already groups values into lists before the shuffle, so it would not be a clean
        # no-combiner baseline.)
        shuffled = records.partitionBy(len(parts))
        return dense(ref, shuffled.mapPartitions(_count_pairs).collect())
    if variant == "D2":
        return dense(ref, records.reduceByKey(operator.add).collect())
    if variant == "D3":
        rows = records.map(lambda kv: kv[0])
        df = spark.createDataFrame(rows, "w long, f int, b long")
        counted = df.groupBy("w", "f", "b").count().collect()
        return dense(ref, (((r["w"], r["f"], r["b"]), r["count"]) for r in counted))
    raise ValueError(f"unknown variant {variant}")


def equal_counts(a: dict, b: dict) -> bool:
    if sorted(a) != sorted(b):
        return False
    return all(all(np.array_equal(x, y) for x, y in zip(a[w], b[w])) for w in a)


# ------------------------------------------------------------------ measurements from the Spark UI
@dataclass
class StageTotals:
    stages: int = 0
    tasks: int = 0
    executor_run_ms: int = 0
    shuffle_write_bytes: int = 0
    shuffle_read_bytes: int = 0
    shuffle_write_records: int = 0
    memory_spilled_bytes: int = 0
    disk_spilled_bytes: int = 0
    peak_execution_memory: int = 0


def _get(url: str):
    with urllib.request.urlopen(url, timeout=30) as fh:
        return json.load(fh)


def stage_totals(spark, job_group: str) -> StageTotals:
    """Sum stage metrics of all jobs in one job group (one variant run), from the Spark REST API."""
    sc = spark.sparkContext
    base = f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}"
    t = StageTotals()
    jobs = [j for j in _get(f"{base}/jobs") if j.get("jobGroup") == job_group]
    for sid in sorted({s for j in jobs for s in j.get("stageIds", [])}):
        for st in _get(f"{base}/stages/{sid}"):
            if st.get("status") not in ("COMPLETE", "FAILED"):
                continue
            t.stages += 1
            t.tasks += st.get("numCompleteTasks", 0)
            t.executor_run_ms += st.get("executorRunTime", 0)
            t.shuffle_write_bytes += st.get("shuffleWriteBytes", 0)
            t.shuffle_read_bytes += st.get("shuffleReadBytes", 0)
            t.shuffle_write_records += st.get("shuffleWriteRecords", 0)
            t.memory_spilled_bytes += st.get("memoryBytesSpilled", 0)
            t.disk_spilled_bytes += st.get("diskBytesSpilled", 0)
            t.peak_execution_memory = max(t.peak_execution_memory, st.get("peakExecutionMemory", 0))
    return t


def executor_peaks(spark) -> dict:
    """Peak JVM heap and Python worker RSS over executors (needs spark.executor.processTreeMetrics.enabled)."""
    sc = spark.sparkContext
    base = f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}"
    jvm, py, n, per = 0, 0, 0, []
    for e in _get(f"{base}/allexecutors"):
        if e.get("id") == "driver":
            continue
        n += 1
        m = e.get("peakMemoryMetrics") or {}
        jvm = max(jvm, m.get("JVMHeapMemory", 0))
        py = max(py, m.get("ProcessTreePythonRSSMemory", 0))
        per.append({"executor": e.get("id"), "host": str(e.get("hostPort", "")).split(":")[0],
                    "active": bool(e.get("isActive")), "jvm_heap_bytes": m.get("JVMHeapMemory", 0),
                    "jvm_rss_bytes": m.get("ProcessTreeJVMRSSMemory", 0),
                    "python_rss_bytes": m.get("ProcessTreePythonRSSMemory", 0)})
    return {"executors": n, "peak_executor_jvm_heap_bytes": jvm, "peak_executor_python_rss_bytes": py,
            "executor_peaks": per}


def timed(spark, variant: str, parts, ref, window, job_group: str, psi_on: str = "driver"):
    """Run one variant; return (counts or digests, wall seconds, stage totals or None)."""
    if variant != "S":
        spark.sparkContext.setJobGroup(job_group, f"PSI counts {variant}")
    start = time.perf_counter()
    # Reducer-side PSI exists for S and D4; the record-per-value variants (D1-D3, x1-x10 only) keep
    # collecting their counts on the driver.
    run = run_variant_reducers if psi_on == "reducers" and variant in ("S", "D4") else run_variant
    counts = run(spark, variant, parts, ref, window)
    wall = time.perf_counter() - start
    totals = stage_totals(spark, job_group) if variant != "S" and spark is not None else None
    return counts, wall, totals

"""Distributed PSI on the development workload (spark/psi_dev.py): protocol, reducer and Spark parity.

Builds small stores in the parallel_store format (one Parquet file per window, ordered row groups, columns
id and x as float32 bytes). Spark parts are skipped without pyspark and Java.
"""
import dataclasses
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "drift_detection"), str(ROOT / "spark")]
import drift_psi as psi  # noqa: E402
import psi_dev as pd_  # noqa: E402

FEATURES = ["f0", "f1", "f2", "f3"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def build_store(root, windows=5, rows=1000, row_group=125, seed=0):
    """Store + reference.json + thresholds.json, with ties on bin edges and NaN/inf values."""
    rng = np.random.default_rng(seed)
    train = pd.DataFrame({f: rng.lognormal(1, 1, 4000) for f in FEATURES})
    train["f3"] = rng.integers(0, 4, 4000).astype(float)               # few distinct values: merged edges
    ref = psi.fit_reference(train, FEATURES)
    (root / "reference.json").write_text(json.dumps(ref))
    thr = {"psi_feat": {f: 0.02 for f in ref}, "psi_m": 2, "flag_lo": 0.0, "flag_hi": 1.0, "unc_hi": 1.0,
           "alpha": 0.05, "n_boot": 10}
    (root / "thresholds.json").write_text(json.dumps(thr))
    store = root / "store"
    store.mkdir()
    batches = []
    for b in range(windows):
        x = np.stack([rng.lognormal(1 + 0.3 * b, 1, rows) for _ in FEATURES], axis=1).astype(np.float32)
        x[:, 3] = rng.integers(0, 5, rows)
        edges = np.asarray(ref["f0"]["edges"], dtype=np.float32)
        x[:20, 0] = edges[rng.integers(0, len(edges), 20)]                # exact ties on edges
        x[20:30, 1] = np.nan
        x[30:35, 2] = np.inf
        ids = np.arange(b * 10_000, b * 10_000 + rows, dtype=np.int64)
        table = pa.table({"id": ids, "x": pa.array([r.tobytes() for r in x], type=pa.binary())})
        pq.write_table(table, store / f"{b}.parquet", row_group_size=row_group)
        side = pa.table({"id": ids, "cap": [f"cap{b}"] * rows})
        pq.write_table(side, store / f"{b}.labels.parquet")
        parts = [{"part": i, "offset": o, "rows": len(ids[o:o + row_group]), "row_hash": pd_.row_digest(ids[o:o + row_group])}
                 for i, o in enumerate(range(0, rows, row_group))]
        batches.append({"batch_id": b, "worker_file": f"{b}.parquet",
                        "worker_sha256": sha((store / f"{b}.parquet").read_bytes()),
                        "sidecar_file": f"{b}.labels.parquet",
                        "sidecar_sha256": sha((store / f"{b}.labels.parquet").read_bytes()), "parts": parts})
    (store / "manifest.json").write_text(json.dumps({"schema": FEATURES, "batches": batches}))
    return store, ref, psi.Thresholds(**thr)


class Fixture(unittest.TestCase):
    rows, row_group = 1000, 125

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store, self.ref, self.thr = build_store(self.root, rows=self.rows, row_group=self.row_group)
        self.ref_bytes = (self.root / "reference.json").read_bytes()
        self.thr_sha = sha((self.root / "thresholds.json").read_bytes())
        self.manifest = json.loads((self.store / "manifest.json").read_text())
        self.hashes = (sha(json.dumps(FEATURES).encode()), sha(self.ref_bytes), self.thr_sha)

    def tearDown(self):
        self.tmp.cleanup()

    def plan(self, replicas=1):
        return pd_.make_tasks(self.manifest, "test", replicas, *self.hashes)

    def results(self, tasks):
        return [pd_.count_shard(t, str(self.store), "s3", self.ref_bytes, self.thr_sha, FEATURES) for t in tasks]


class ReducerMatchesDetector(Fixture):
    def test_window_psi_and_alarm_equal_the_in_memory_detector(self):
        for _, b, tasks in self.plan():
            w = pd_.reduce_window(tasks, self.results(tasks), self.ref, self.thr)
            table = pq.read_table(self.store / f"{b}.parquet")
            x = np.frombuffer(b"".join(table["x"].to_pylist()), np.float32).reshape(-1, len(FEATURES))
            frame = pd.DataFrame(x, columns=FEATURES)
            expected = psi.psi_from_bins(self.ref, psi.bin_indices(self.ref, frame))
            np.testing.assert_array_equal(w["psi"], expected)                   # exact, including NaN
            alarm = psi.alarms(psi.WindowStats(expected, np.nan, np.nan, np.nan, np.nan, len(x)), self.thr)
            self.assertEqual((w["psi_alarm"], w["k"]), (alarm["psi"], alarm["k"]))
            self.assertEqual(w["valid"][1], self.rows - 10)                     # NaN rows are not counted
            self.assertEqual(w["valid"][2], self.rows - 5)                      # nor inf

    def test_duplicates_missing_late_and_stale_results(self):
        _, _, tasks = self.plan()[0]
        res = self.results(tasks)
        base = pd_.reduce_window(tasks, res, self.ref, self.thr)
        late = list(reversed(res)) + [res[3]]                                 # out of order + exact duplicate
        again = pd_.reduce_window(tasks, late, self.ref, self.thr)
        self.assertIsNone(pd_.first_mismatch([dict(again, duplicates=0)], [base]))
        self.assertEqual(again["duplicates"], 1)
        bad = dict(res[2], counts=[c + 1 for c in res[2]["counts"]])
        with self.assertRaisesRegex(ValueError, "conflicting"):
            pd_.reduce_window(tasks, res + [bad], self.ref, self.thr)
        with self.assertRaisesRegex(ValueError, "missing"):
            pd_.reduce_window(tasks, res[1:], self.ref, self.thr)
        stale = dataclasses.replace(tasks[0], reference_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "version mismatch"):
            pd_.count_shard(stale, str(self.store), "s3", self.ref_bytes, self.thr_sha, FEATURES)
        other_run = dict(res[0], task=dataclasses.replace(tasks[0], run_id="other"))
        with self.assertRaisesRegex(ValueError, "unexpected or stale"):
            pd_.reduce_window(tasks, res[1:] + [other_run], self.ref, self.thr)

    def test_first_mismatch_and_trace_comparison(self):
        windows = [pd_.reduce_window(t, self.results(t), self.ref, self.thr) for _, _, t in self.plan()]
        self.assertIsNone(pd_.first_mismatch(windows, windows))
        changed = [dict(w) for w in windows]
        changed[3] = dict(changed[3], counts=[c.copy() for c in changed[3]["counts"]])
        changed[3]["counts"][2][1] += 1
        report = pd_.first_mismatch(windows, changed)
        self.assertEqual((report["window"], report["field"], report["feature"]), (3, "counts", 2))
        lines = [{"row": {"psi": [None if np.isnan(v) else v for v in w["psi"]], "psi_alarm": w["psi_alarm"],
                          "alarm": True}} for w in windows]
        report = pd_.compare_trace(windows, "\n".join(map(json.dumps, lines)))
        self.assertTrue(report["ok"] and report["psi_exact"])
        lines[2]["row"]["psi_alarm"] = not lines[2]["row"]["psi_alarm"]          # the combined alarm is ignored
        report = pd_.compare_trace(windows, "\n".join(map(json.dumps, lines)))
        self.assertFalse(report["ok"])
        self.assertEqual(report["first_mismatch"]["window"], 2)

    def test_staged_reads_equal_s3_reads(self):
        _, _, tasks = self.plan()[0]
        files = {b["worker_file"]: b["worker_sha256"] for b in self.manifest["batches"]}
        pd_.stage_store(str(self.store), files)
        staged = [pd_.count_shard(t, str(self.store), "staged", self.ref_bytes, self.thr_sha, FEATURES) for t in tasks]
        self.assertIsNone(pd_.first_mismatch([pd_.reduce_window(tasks, staged, self.ref, self.thr)],
                                             [pd_.reduce_window(tasks, self.results(tasks), self.ref, self.thr)]))


class UnevenShards(Fixture):
    rows, row_group = 1000, 300                                                 # 300, 300, 300, 100

    def test_uneven_and_empty_shards(self):
        _, _, tasks = self.plan()[0]
        res = self.results(tasks)
        self.assertEqual([r["rows"] for r in res], [300, 300, 300, 100])
        w = pd_.reduce_window(tasks, res, self.ref, self.thr)
        empty_task = dataclasses.replace(tasks[-1], shard=4, offset=1000, rows=0, row_hash=pd_.row_digest([]))
        empty = {"task": empty_task, "rows": 0, "row_hash": empty_task.row_hash, "valid": [0] * 4,
                 "counts": [np.zeros(len(r["expected"]), np.int64) for r in self.ref.values()]}
        w2 = pd_.reduce_window(tasks + [empty_task], res + [empty], self.ref, self.thr)
        self.assertIsNone(pd_.first_mismatch([w], [w2]))


@unittest.skipUnless(shutil.which("java") and __import__("importlib").util.find_spec("pyspark"), "needs pyspark and Java")
class SparkEqualsSequential(Fixture):
    def test_spark_with_replicas_equals_sequential(self):
        from pyspark.sql import SparkSession
        spark = SparkSession.builder.master("local[2]").appName("psi-dev-test") \
            .config("spark.ui.showConsoleProgress", "false").getOrCreate()
        try:
            for f in (psi.__file__, pd_.ps.__file__, pd_.__file__):
                spark.sparkContext.addPyFile(f)
            plan = self.plan(replicas=2)
            thr = self.thr
            seq, _ = pd_.run_sequential(plan, str(self.store), "s3", self.ref_bytes, thr, self.thr_sha, FEATURES)
            dist, timing = pd_.run_spark(spark, plan, str(self.store), "s3", self.ref_bytes, thr, self.thr_sha,
                                         FEATURES, in_flight=3)
            self.assertIsNone(pd_.first_mismatch(seq, dist))
            self.assertEqual(len(dist), 10)
            self.assertEqual([(w["replica"], w["window"]) for w in dist], [(r, b) for r in range(2) for b in range(5)])
            self.assertEqual(len(timing["window_latency_s"]), 10)
            batched, _ = pd_.run_spark(spark, plan, str(self.store), "s3", self.ref_bytes, thr, self.thr_sha,
                                       FEATURES, in_flight=2, windows_per_job=3, shards_per_task=4)
            self.assertIsNone(pd_.first_mismatch(seq, batched))
        finally:
            spark.stop()


if __name__ == "__main__":
    unittest.main()

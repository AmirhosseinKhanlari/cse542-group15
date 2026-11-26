"""Distributed PSI counts (spark/psi_spark.py) must equal the drift detector's own PSI exactly.

The binning and PSI tests need only numpy/pandas/pyarrow. The Spark test runs every variant in local
mode and is skipped when pyspark or Java is not installed (as in the fast suite on most machines).
"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "drift_detection"))
sys.path.insert(0, str(ROOT / "spark"))
import drift_psi  # noqa: E402
import psi_spark as ps  # noqa: E402


def flows(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "a": rng.lognormal(3, 1.5, n),
        "b": rng.integers(0, 4, n).astype(float),          # few distinct values: merged edges
        "c": rng.normal(0, 1, n),
    })
    df.loc[rng.choice(n, 60, replace=False), "a"] = np.inf  # CICFlowMeter writes inf/NaN
    df.loc[rng.choice(n, 60, replace=False), "c"] = np.nan
    df["row_id"] = np.arange(n, dtype=np.int64)
    return df


class BinningMatchesDetector(unittest.TestCase):
    def setUp(self):
        self.df = flows()
        self.ref = drift_psi.fit_reference(self.df.iloc[:2000], ["a", "b", "c"])

    def test_bins_equal_drift_psi(self):
        ours = np.stack(ps.bin_columns(self.ref, {f: self.df[f].to_numpy() for f in self.ref}), axis=1)
        np.testing.assert_array_equal(ours, drift_psi.bin_indices(self.ref, self.df).astype(np.int64))

    def test_psi_from_counts_equals_score_window(self):
        window = 1500
        counts = ps.dense(self.ref, ps.part_histograms_frame(self.df, self.ref, window))
        table = ps.psi_table(self.ref, counts)
        for i, w in enumerate(sorted(counts)):
            rows = self.df[self.df.row_id // window == w]
            expected = drift_psi.score_window(self.ref, rows).to_numpy()
            np.testing.assert_allclose(table[i], expected, rtol=0, atol=1e-12)

    def test_streaming_sequential_digest_equals_full_counts(self):
        # Windows of 1,500 straddle the files of 2,000 rows; the streaming pass must close each window
        # only after its last file and give the digests of the full counts.
        with tempfile.TemporaryDirectory() as tmp:
            for i, start in enumerate(range(0, len(self.df), 2000)):
                self.df.iloc[start:start + 2000].to_parquet(f"{tmp}/part-{i:05d}.parquet", index=False)
            parts = ps.list_parts(tmp)
            full = ps.run_sequential(parts, self.ref, 1500)
            self.assertEqual(ps.sequential_digest(parts, self.ref, 1500), ps.digest_of_counts(self.ref, full))
            # A changed count changes the digest.
            full[0][0][0] += 1
            self.assertNotEqual(ps.sequential_digest(parts, self.ref, 1500)["counts_digest"],
                                ps.digest_of_counts(self.ref, full)["counts_digest"])


@unittest.skipUnless(shutil.which("java") and __import__("importlib").util.find_spec("pyspark"),
                     "needs pyspark and Java")
class SparkVariantsEqualSequential(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pyspark.sql import SparkSession
        cls.tmp = tempfile.mkdtemp()
        df = flows(n=9000, seed=1)
        cls.ref = drift_psi.fit_reference(df.iloc[:3000], ["a", "b", "c"])
        for i, start in enumerate(range(0, len(df), 2000)):
            df.iloc[start:start + 2000].to_parquet(f"{cls.tmp}/part-{i:05d}.parquet", index=False)
        cls.parts = ps.list_parts(cls.tmp)
        cls.spark = (SparkSession.builder.master("local[2]").appName("test-psi")
                     .config("spark.ui.showConsoleProgress", "false").getOrCreate())
        cls.spark.sparkContext.addPyFile(ps.__file__)

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()
        shutil.rmtree(cls.tmp)

    def test_every_variant_gives_identical_counts(self):
        truth = ps.run_variant(None, "S", self.parts, self.ref, 2500)
        self.assertEqual(len(truth), 4)                      # windows straddle file boundaries
        for variant in ("D1", "D2", "D3", "D4"):
            with self.subTest(variant=variant):
                got = ps.run_variant(self.spark, variant, self.parts, self.ref, 2500)
                self.assertTrue(ps.equal_counts(got, truth))
                np.testing.assert_array_equal(ps.psi_table(self.ref, got), ps.psi_table(self.ref, truth))

    def test_reducer_side_psi_gives_the_sequential_digests(self):
        truth = ps.digest_of_counts(self.ref, ps.run_variant(None, "S", self.parts, self.ref, 2500))
        self.assertEqual(ps.run_variant_reducers(None, "S", self.parts, self.ref, 2500), truth)
        self.assertEqual(ps.run_variant_reducers(self.spark, "D4", self.parts, self.ref, 2500), truth)

    def test_stage_metrics_are_read_back(self):
        counts, wall, totals = ps.timed(self.spark, "D2", self.parts, self.ref, 2500, "metrics-test")
        self.assertGreater(totals.tasks, 0)
        self.assertGreater(totals.shuffle_write_bytes, 0)


if __name__ == "__main__":
    unittest.main()

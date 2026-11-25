"""Benchmark the PSI count variants on one Spark application, checking every result against S.

    spark-submit --master spark://<master>:7077 --py-files spark/psi_spark.py spark/psi_bench.py \
        --data s3://cse542-g15/data/psi --scale 1 --workers 2 --window 1000 --variants S D2 D3 D4 --repeats 3 \
        --price-per-hour 0.0958 --out results/spark/run.jsonl

One JSON line per (variant, repeat): wall time, rows/s, Spark stage totals (tasks, executor time, shuffle
bytes and records, spills, peak execution memory), executor peak JVM heap and Python RSS, whether the counts
and PSI equal the sequential result exactly, and the instance cost of the run's wall time.
The sequential run S is always done first: it is the ground truth for the equivalence check.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import psi_spark as ps  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="directory with reference.json and x<K>/ (local or s3://)")
    p.add_argument("--scale", type=int, default=1)
    p.add_argument("--window", type=int, default=1_000,
                   help="flows per PSI window (the detector's batch size is 1,000)")
    p.add_argument("--variants", nargs="+", default=["S", "D1", "D2", "D3", "D4"], choices=ps.VARIANTS)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--workers", type=int, default=0,
                   help="workers to use on a standalone cluster (sets spark.cores.max); 0 = whatever --master gives")
    p.add_argument("--cores-per-worker", type=int, default=2)
    p.add_argument("--executor-memory", default="5g")
    p.add_argument("--master", default=None, help="Spark master URL; default from spark-submit / SPARK_MASTER")
    p.add_argument("--max-d1-rows", type=int, default=2_000_000,
                   help="skip D1 (no combining) above this many rows; it shuffles every value")
    p.add_argument("--max-d3-rows", type=int, default=2_000_000,
                   help="skip D3 (DataFrame of per-value records) above this many rows; its cost grows linearly "
                        "and x1 already measures it")
    p.add_argument("--price-per-hour", type=float, default=0.0, help="price of one node, USD per hour")
    p.add_argument("--nodes", type=int, default=0, help="nodes billed for this run (default: workers + 1)")
    p.add_argument("--label", default="", help="free text recorded with every line, e.g. cluster id")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    from pyspark.sql import SparkSession

    data = args.data.rstrip("/")
    ref = ps.load_reference(f"{data}/reference.json")
    parts = ps.list_parts(f"{data}/x{args.scale}")
    if not parts:
        sys.exit(f"no parquet files under {data}/x{args.scale}")
    manifest = json.loads(ps.read_text(f"{data}/manifest.json"))
    rows = manifest["scales"][f"x{args.scale}"]["rows"]

    builder = SparkSession.builder.appName(f"psi-bench x{args.scale} w{args.workers}")
    if args.master:
        builder = builder.master(args.master)
    conf = {"spark.executor.processTreeMetrics.enabled": "true",
            "spark.executor.metrics.pollingInterval": "500ms",
            "spark.executor.memory": args.executor_memory,
            "spark.pyspark.python": sys.executable,
            "spark.ui.showConsoleProgress": "false"}
    if args.workers:
        conf["spark.executor.cores"] = str(args.cores_per_worker)
        conf["spark.cores.max"] = str(args.workers * args.cores_per_worker)
    for k, v in conf.items():
        builder = builder.config(k, v)
    t0 = time.perf_counter()
    spark = builder.getOrCreate()
    session_s = time.perf_counter() - t0
    spark.sparkContext.addPyFile(ps.__file__)          # ship the map functions to every executor
    master = spark.sparkContext.master
    if args.workers:   # wait until the requested executors have registered, so the first repeat is fair
        deadline = time.time() + 120
        while time.time() < deadline and ps.executor_peaks(spark)["executors"] < args.workers:
            time.sleep(1)
        got = ps.executor_peaks(spark)["executors"]
        if got < args.workers:
            spark.stop()
            sys.exit(f"only {got} of {args.workers} executors registered within 120 s: does the cluster have "
                     f"{args.workers} workers with {args.cores_per_worker} free cores and "
                     f"{args.executor_memory} memory each?")
    nodes = args.nodes or ((args.workers + 1) if args.workers else 1)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out = open(args.out, "a")
    base = {"label": args.label, "scale": args.scale, "rows": rows, "files": len(parts), "window": args.window,
            "features": len(ref), "workers": args.workers, "master": master, "nodes_billed": nodes,
            "price_per_hour": args.price_per_hour, "session_start_s": round(session_s, 3),
            "python": platform.python_version(), "data": data}

    truth, truth_psi = None, None
    order = ["S"] + [v for v in args.variants if v != "S"]
    for variant in order:
        cap = {"D1": args.max_d1_rows, "D3": args.max_d3_rows}.get(variant)
        if cap is not None and rows > cap:
            print(f"skip {variant} at {rows:,} rows (> --max-{variant.lower()}-rows {cap:,})")
            out.write(json.dumps(dict(base, variant=variant, skipped=f"rows > {cap}")) + "\n")
            continue
        for rep in range(args.repeats if variant in args.variants else 1):
            group = f"{variant}-{rep}"
            counts, wall, totals = ps.timed(spark, variant, parts, ref, args.window, group)
            table = ps.psi_table(ref, counts)
            if truth is None:
                truth, truth_psi = counts, table
            line = dict(base, variant=variant, repeat=rep, wall_s=round(wall, 3),
                        rows_per_s=round(rows / wall, 1), windows=len(counts),
                        counts_equal_S=ps.equal_counts(counts, truth),
                        psi_equal_S=bool(np.array_equal(table, truth_psi, equal_nan=True)),
                        cost_usd=round(nodes * args.price_per_hour * wall / 3600, 6),
                        driver_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
            if totals is not None:
                line.update(vars(totals))
                line.update(ps.executor_peaks(spark))
            out.write(json.dumps(line) + "\n")
            out.flush()
            print(f"{variant} rep {rep}: {wall:.2f} s, {rows / wall:,.0f} rows/s, "
                  f"shuffle {line.get('shuffle_write_bytes', 0) / 2**20:.1f} MiB, "
                  f"equal to S: {line['counts_equal_S'] and line['psi_equal_S']}")
            if not (line["counts_equal_S"] and line["psi_equal_S"]):
                print(f"ERROR: {variant} differs from the sequential result", file=sys.stderr)
                os._exit(3)
    out.close()
    spark.stop()


if __name__ == "__main__":
    main()

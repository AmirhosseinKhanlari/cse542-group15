"""Spark baseline for the exact kNN class votes of the Rust retrieval study (docs/developer/aws-rust.md).

Same inputs, layout and oracle as experiments/rust_distributed_bench.py: the physical package of one population
(scripts/benchmark_rust_distributed.sh prepare), its W-shard layout, the same 2,000 ordered queries and the same
(k, radius) grid. Map-reduce, nothing new: the shards are read from each host's local disk into a cached RDD (one
partition per shard, one executor core per worker host); every query batch is one Spark job that broadcasts the
batch, maps each shard to its class-distance histogram with `cells` (the repository's independent NumPy direct
comparison, imported unchanged) and collects the partial histograms; the driver sums them and extracts the votes
with `votes`. Every run is compared with the oracle, votes(base cells, copies, grid), on every cell.

    python -m experiments.spark_knn --input PACKAGE --stage DIR --workers W --master spark://HOST:7077 --out DIR

PACKAGE (on the driver host) holds package.json, base-cells.npy and the layouts w1, w2, w4; the driver reads the
manifest and queries from PACKAGE/wW. DIR is a copy of that layout directory (manifest.txt, worker-0000, ...) at the
same path on every worker host; only executors read it. Writes OUT/trials.jsonl and OUT/votes-*.npy.
"""
import argparse
import hashlib
import json
import pickle
import time
from pathlib import Path

import numpy as np

from experiments.rust_distributed_bench import GRIDS, cells, votes


def load_shard(stage, i):
    d = Path(stage) / f'worker-{i:04d}'
    return np.load(d / 'reference.npy'), np.load(d / 'labels.npy')


def run(args):
    from pyspark import StorageLevel
    from pyspark.sql import SparkSession

    meta = json.loads((args.input / 'package.json').read_text())
    hist = np.load(args.input / 'base-cells.npy')
    layout = args.input / f'w{args.workers}'          # the driver reads the package; executors read --stage
    manifest = dict(line.split(' ', 1) for line in (layout / 'manifest.txt').read_text().splitlines() if ' ' in line)
    if int(manifest['workers']) != args.workers or int(manifest['total_rows']) != meta['population']:
        raise ValueError('layout does not match --workers / package population')
    grid = GRIDS[args.grid]
    queries = np.load(layout / 'queries.npy')[:args.queries]
    expected = votes(hist[:len(queries)], meta['copies'], grid)
    args.out.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic_ns()
    spark = (SparkSession.builder.master(args.master).appName(f'spark-knn-N{meta["population"]}-w{args.workers}')
             .config('spark.executor.cores', '1').config('spark.cores.max', str(args.workers))
             .config('spark.executor.memory', args.executor_memory).config('spark.task.cpus', '1')
             .config('spark.pyspark.python', args.python).config('spark.executorEnv.PYTHONPATH', args.pythonpath)
             .config('spark.executorEnv.OPENBLAS_NUM_THREADS', '1').config('spark.executorEnv.OMP_NUM_THREADS', '1')
             .config('spark.ui.enabled', 'false').config('spark.ui.showConsoleProgress', 'false').getOrCreate())
    sc = spark.sparkContext
    sc.setLogLevel('WARN')
    deadline = time.monotonic() + 180
    while sc._jsc.sc().getExecutorMemoryStatus().size() - 1 < args.workers:   # minus the driver
        if time.monotonic() > deadline:
            raise RuntimeError('executors did not register')
        time.sleep(0.2)
    started = time.monotonic_ns()
    stage = str(args.stage)
    shards = sc.parallelize(range(args.workers), args.workers).map(lambda i: load_shard(stage, i)) \
        .persist(StorageLevel.MEMORY_ONLY)
    rows = shards.map(lambda s: len(s[0])).collect()
    built = time.monotonic_ns()
    hosts = sorted(shards.map(lambda s: __import__('socket').gethostname()).collect())
    if sum(rows) != meta['population']:
        raise ValueError(f'loaded {sum(rows)} rows, expected {meta["population"]}')

    batch_ns, out, request, response, reduce_ns = [], [], 0, 0, 0
    q_start = time.monotonic_ns()
    for s in range(0, len(queries), args.batch):
        part = np.ascontiguousarray(queries[s:s + args.batch])
        b0 = time.monotonic_ns()
        bq = sc.broadcast(part)
        partials = shards.map(lambda sh: cells(sh[0], sh[1], bq.value)).collect()
        r0 = time.monotonic_ns()
        total = np.sum(partials, axis=0)
        out.append(votes(total, 1, grid))
        b1 = time.monotonic_ns()
        bq.unpersist(blocking=False)
        batch_ns.append(b1 - b0)
        reduce_ns += b1 - r0
        request += len(pickle.dumps(part, protocol=pickle.HIGHEST_PROTOCOL)) * args.workers
        response += sum(len(pickle.dumps(p, protocol=pickle.HIGHEST_PROTOCOL)) for p in partials)
    end = time.monotonic_ns()
    spark.stop()

    actual = np.concatenate(out, axis=1)
    np.testing.assert_array_equal(actual, expected, err_msg=str(args.out))
    name = args.label or f'spark-N{meta["population"]}-w{args.workers}-{args.grid}-b{args.batch}'
    np.save(args.out / f'votes-{name}.npy', actual.astype('<i8'))
    rec = dict(population=meta['population'], arm='S', w=args.workers, grid=args.grid, configs=grid,
               batch=args.batch, run=name, queries=len(queries), hosts=hosts, shard_rows=rows,
               app_start_ns=started - t0, build_ns=built - started, end_to_end_ns=end - q_start,
               batch_ns=batch_ns, reduce_ns=reduce_ns, request_bytes=request, response_bytes=response,
               qps=len(queries) * 1e9 / (end - q_start),
               vote_sha256=hashlib.sha256(actual.astype('<i8').tobytes()).hexdigest())
    with (args.out / 'trials.jsonl').open('a') as f:
        f.write(json.dumps(rec) + '\n')
    print(f'{name}: {rec["qps"]:.1f} verified q/s, build {rec["build_ns"] / 1e6:.0f} ms, hosts {",".join(hosts)}',
          flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--stage', type=Path, required=True)
    p.add_argument('--workers', type=int, required=True)
    p.add_argument('--master', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--grid', choices=sorted(GRIDS), default='grid')
    p.add_argument('--batch', type=int, default=200)
    p.add_argument('--queries', type=int, default=2000)
    p.add_argument('--label')
    p.add_argument('--executor-memory', default='2g')
    p.add_argument('--python', default='/opt/venv/bin/python')
    p.add_argument('--pythonpath', default=str(Path(__file__).resolve().parents[1]))
    run(p.parse_args())


if __name__ == '__main__':
    main()

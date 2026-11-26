# Class-distance histogram kNN prototype

**Status:** implemented with lightweight correctness tests. The heavy benchmark is **prepared but not executed**. This is a systems prototype on the bounded packed representation; it is not a classifier, does not retrain anything, and has no AWS or distributed runtime.

## What it does

`pipeline/class_distance_knn.py` reuses `BoundedBruteForce`'s packed XOR/popcount kernel through `PackedMismatchScanner`, which yields mismatch counts for bounded `(query block × reference chunk)` tiles. Reference rows must be complete and packable (the verified decile-binned workload is); incomplete or wide-bin references are rejected rather than silently changing semantics.

For a query with `V` valid bins (`q >= 0`, including out-of-vocabulary bins), the distance to a reference row is the integer number of differing bins among those `V` dimensions, `d = total_packed_mismatches - (D - V)`. It is exactly `V × (1 - score)` for the existing `BruteForce` score, so missing and out-of-vocabulary query bins keep their current meaning. A query with `V = 0` has no eligible neighbours and returns an all-zero class-count vector.

`ClassDistanceHistogram` holds an int64 array of shape `(queries, classes, max_distance + 1)`. Each bounded reference chunk increments the per-class distance counts; `build_shard_histograms` builds the same structure from row subsets, and `merge_histograms` adds them. Integer counts make a sharded merge bit-identical to a single-machine scan, independent of shard order, for contiguous, interleaved and empty shards.

The kNN answer for `(k, radius)` is a per-class count vector, not neighbour identities. Let `t` be the k-th smallest eligible distance with `d <= radius`; **all** neighbours with `d <= t` are counted, so ties at the boundary are never split and there is no class-ID tie-break. If fewer than `k` rows are eligible, `t` is the largest eligible distance. The radius comparison is inclusive. Results do not depend on row order.

## One-pass baseline investigation

A conventional top-k max-heap of `O(k)` entries is **not sufficient** for these semantics: when several rows share the k-th distance, the heap holds only some of them, so the class distribution of the tied remainder is unknown. Splitting the tie by class ID or row identity would change the required result.

The implemented `one_pass_knn_counts` therefore keeps two bounded structures per query block:

- a max-heap of at most `k` eligible distances, which determines the current k-th distance;
- per-class counts for distances up to that threshold.

The threshold only decreases as more rows are seen, so counts above it are discarded safely. Its state is `O(k + classes × (radius + 1))`, i.e. a truncated class-distance histogram plus a heap. There is no strictly smaller one-pass state that returns the full tie-inclusive class vector. The histogram can likewise be built with `max_distance = radius`, giving `O(classes × (radius + 1))`; the baseline thus carries at least the histogram's counting state plus heap overhead, so the comparison does not unfairly favour the histogram. `two_pass_knn_counts` is an independent oracle used in tests to validate the one-pass baseline.

## Verification performed

With the provided `replay-env` interpreter:

```sh
python3 -m unittest tests.test_class_distance_knn
python3 -m unittest tests.test_flow_retrieval_bounded
```

The new tests cover distance identity against `BruteForce`, shard merges (contiguous, interleaved, empty, reversed order), `(k, radius)` grids including ties and out-of-range radii, explicit boundary-tie cases, zero-valid and empty inputs, validation rejections, and bounded scratch growth. All passed; the bounded-retrieval regression suite also passed. No heavy benchmark was run.

## Prepared benchmark commands (do not run until approved)

From the repository root, with the verified read-only workload at its symlinked path and single numeric threads:

```sh
source /var/folders/0w/2y00tghn5t57zbc1f0st4trh0000gn/T/opencode/replay-env/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CSE542_ALLOW_FINAL_TEST
python3 -m experiments.class_distance_knn \
  results/flow_retrieval_workload_extended_20261125 \
  results/class_distance_knn_bench_<date>_<unique> \
  --queries 128 --shards 4 --sizes 1000 4000 16000 30000 \
  --k 1 10 128 1000 --radius 0 5 17 57 --repeats 3
```

The runner requires a **new** output directory, checks the workload hash, and gates timing on exact histogram/shard/baseline equality for every `(k, radius)` combination. Default `k` values include 128 and 1000 to expose the communication trade-off: the histogram merge sends a fixed `classes × (radius + 1)` count vector regardless of `k`, whereas a conventional top-k exchange grows with `k`. The run records state bytes, neighbour counts and result digests, but that trade-off is unmeasured until the benchmark is executed.

## Limits

Packed complete references only; no row identities, no adaptive policy role, no Spark/AWS runner, no measured speedup or memory advantage. The benchmark has not been executed, so there are no performance claims or result artifacts.

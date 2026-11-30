# Exact tie-inclusive kNN over historical flows

**Status:** three exact retrieval arms and their shard reducers passed the full test suite and the [local measurements](#local-measurements-2026-11-26) below. The histogram won most measured larger-radius timings; partition was competitive at a tight radius and communicated less at small `k`. The communication crossover depends on radius, shard layout and data; there is no established universal crossover.

## What is retrieved

For each query, return one integer count per reference class. Labels belong to historical **reference rows**; neither labels nor query metadata are distance features. Reference positions count separately, even if their features repeat. The [frozen development workload](flow-retrieval-benchmark.md#git-ignored-input-transfer) has 57 feature bins per row, training-reference bin edges, two labeled reference pools (the benchmark takes 90% benign, 10% adware up to integer rounding), and ordered evaluation queries. Query labels, a classifier and reserved captures are unnecessary.

For complete, packable references (at most 15 bins per feature), `V` is the number of non-missing query features. Distance `d` is the mismatch count on those `V` features. `-1` is missing; a non-negative out-of-vocabulary bin is valid and cannot match. The packed kernel returns raw nibble mismatches; subtracting `D − V` gives `d` in integer arithmetic. Thus **minimum** `d` corresponds to the existing maximum agreement score for `V > 0`. Padding is not a feature. An all-missing query has no eligible rows.

Keep distances **at most** `radius`. For positive `k`, take the k-th eligible distance and count **every** row at or below it, including all boundary ties. Fewer than `k` eligible? Count them all. No eligible rows? Return zeros. Negative radii select nothing; radii above `D` are equivalent to `D`. No row IDs, fractional votes, or class-ID tie-breaks enter the answer.

## Implementations and invariants

[Retrieval code](../../pipeline/class_distance_knn.py) • [shared packed kernel](../../pipeline/flow_retrieval.py) • [wire codecs](../../pipeline/knn_wire.py).

| Arm | What survives each reference tile |
| --- | --- |
| `histogram` | Per-query counts in `(class, distance)` cells up to the requested radius. A bounded `bincount` increments them. The first cumulative total reaching `k` determines the inclusive cutoff. |
| `heap` | A max-heap of at most `k` **labeled** distances plus overflow counts by class at its one current boundary. For a full heap, an incoming equal distance goes to overflow. Replacing the maximum with a closer row either transfers the evicted label to overflow (same boundary) or clears the old overflow (boundary decreased). |
| `partition` | The same sufficient summary in arrays. Filter the incoming tile, combine candidates with the retained records, and use NumPy `argpartition` if there are more than `k`. Count discarded records **equal to the new cutoff** by class; keep prior overflow only if its cutoff survived. Most per-row work runs inside NumPy. `argpartition` may retain any subset of tied records: retained votes **plus** overflow are invariant. |

The heap works because there are at most `k−1` rows **strictly** below a full heap's cutoff, and they are all retained. When the cutoff falls, no row at the new boundary was previously omitted. A full class-distance table is **not** necessary for one-pass kNN. `two_pass_knn_counts` remains a diagnostic; it is neither the performance comparator nor the correctness oracle.

`retrieve_many(index, labels, queries, [(k,r), ...], method=..., shards=...)` returns an int64 array `[configuration, query, class]` and accepts a preallocated `out`. With multiple configurations, **all three arms scan once** per query block at the maximum requested radius `R`. The histogram builds per-class prefixes once per query. The conventional arms retain up to the maximum requested `K`; at extraction, they sort these records once and sweep the requested cutoffs, without a `K × classes` array. This works even if the maximum `k` and maximum radius come from different configurations: a smaller radius or rank never needs an omitted distance beyond the retained boundary.

`ClassDistanceHistogram.update(offset, distances, labels, valid)` depends only on an integer tile, aligned reference class IDs and the number of valid query bins per row (`0 ≤ d ≤ V`). It trusts that tile contract. `build_histogram` explicitly materializes a whole batch; its returned histogram refuses a radius larger than its coverage (after clamping to `D`). The experimental [bitmap histogram backend](bitmap-histogram-knn.md) produces the same histogram directly without materializing distance tiles; CSR histogram generation is not implemented.

## Exact shard reduction

Workers share ordered queries, the class vocabulary, distance schema and `(K,R)`. Each reference position belongs to exactly one shard. The serial simulator checks slice coverage, overlap and stride and reduces one message at a time. It supports contiguous or interleaved partitions, unequal sizes, empty shards and reordered arrivals.

* **Histograms:** add local cells in int64, then choose the cutoff on the sum. Integer cells equal those from an unsharded scan.
* **Conventional summaries:** a short shard sends all eligible records. A full shard sends representatives of its `K` nearest rows and the omitted class counts specifically at its local boundary. The global K-th distance is the K-th distance in the union of the retained records, if that union has at least `K` rows. An omitted row cannot lower that order statistic: its shard already supplied `K` records no farther away. Merge two sets of representatives by bounded selection, counting any newly discarded ties. Include a child's overflow **only when its boundary equals the merged boundary**. This yields another sufficient summary, so the same rule works for a stream or tree in any order. The identities of retained ties and the bytes of a summary need not be invariant; the final counts are.

For example, with `k=1`, one shard has two class-0 rows at distance 2 and another has three class-1/2 rows at distance 1. Adding the local vote vectors incorrectly includes both class-0 rows. Sending just `C` local votes is not an exact one-round conventional protocol. A two-round protocol that learns and broadcasts a global cutoff before requesting votes is a different comparator.

### Actual wire representation

Each shard reply has a **24-byte** little-endian header (format/version, query count, classes, local row count, `K` or histogram marker, and radius) per query **block**. The following are payload bytes **per query within the frame**. Let `u(x)` be the smallest of 1, 2, 4 or 8 bytes that can encode unsigned `x`; `n` is shard size, `c=u(n)`, `L=C(R+1)`, and `z` is the number of occupied histogram cells.

| Reply | Encoded payload |
| --- | --- |
| Histogram | `1 + min(L·c, u(L) + z·[u(L−1)+c])`: a tag, then dense counts or occupied cell IDs and their counts. |
| Short top-K, `m<K` retained | `ℓ + m·w`, where `ℓ=u(min(K,n))` is the record-count width, `w=u(L−1)` encodes a joint `(distance,class)` symbol. |
| Full top-K | `ℓ + 1 + min(K·w + e·C·c, ℓ + u(R) + s·w + C·c)`. Here `e=1` only if overflow exists, and `s` is the number strictly below the local cutoff. Choose raw representatives with optional overflow, or transmit the strict records, cutoff and **total boundary votes**. Decoding the latter reconstructs at most `K` representatives, never expanding a huge tied population. |

`stats.wire_bytes` sums actual serialized lengths, including all headers; `messages` and `largest_message_bytes` are also recorded. These are simulated **replies**, not observed network traffic. Query fan-out (e.g. `2QD` bytes per worker for raw int16 bins), transport framing, reference placement and the final client response are outside both arms. A real service would also need query/batch IDs, reference versioning and exactly-once shard handling.

**Correctness fixture, not a benchmark:** one query, one shard, 300 rows, 57 features, 2 classes, radius 57, all 116 histogram cells occupied. A joint neighbor symbol is **one byte**, a local count two. Including the header:

| `k` | Histogram | Heap or partition | Smaller reply |
| ---: | ---: | ---: | --- |
| 1 | 257 B | 31 B | conventional |
| 270 | 257 B | 301 B | histogram |

Neither the old 64-bit-record crossover nor a fixed winner follows. Tight radii reduce histogram width **and** eligible neighbors; changing shard size changes count widths and how often heaps fill. Massive boundary ties may be cheap for either codec. These particular encodings are not compression lower bounds.

## Time and memory accounting

Let `N` = reference rows, `Q` = queries, `D` = features, `W=ceil(D/16)` packed words, `C` = dense class vocabulary size, `F` = configurations. `B` = query block (default 32), `T` = reference tile (up to 2048), `J=ceil(N/T)` for a nonempty direct scan. Use `K` below as a bound on retained rows (`min(requested K,N)`). The bounds assume in-memory integer arrays and include the zeroing cost of dense count vectors.

* **Inputs and persistent state:** build takes `O(ND)` time and `O(build_chunk·D)` scratch (4096-row chunks). The packed layout owns `8NW` bytes and `4D` bytes of schema. The aligned labels are separate (one byte per row in the runner). The loader reads the requested C-order int16 NPZ row prefixes directly into destination arrays with bounded reads; it does not keep entire archive members via sliced views. Input bins, queries, schema, packed layout and labels are reported separately. The unpacked reference is released before retrieval; released allocator pages may still count toward RSS.
* **Shared scan:** `O(QNW + QD)` distance work in the direct case plus input validation. Query packing/validity work uses `O(BD)` scratch. Two uint64 tiles and one uint8/uint16 accumulator use `(16+a)·B·min(ref_chunk,max(1,N))` bytes, `a=1` for `D≤255`, else `2`. Words are processed sequentially; scratch is **not** multiplied by `W`. The accumulator is corrected for missing bins **in place**. Tile and shard views borrow storage; do not retain a tile past `next()` or use one scanner concurrently. Labels and signed query validation use reductions, with no `N`-element int64 cast or `Q×D` validation mask. Python sequence-to-array conversion, if requested by callers, is input materialization.
* **Output:** `8FQC` bytes in every timed arm. `retrieve_many` processes at most `B` active queries at a time. Calling `build_histogram` instead returns `8QL` bytes (`L=C(R+1)`); that is requested output. Large class IDs with gaps inflate `C=max(label)+1` unless callers first map to a dense shared vocabulary.

| Arm | Additional direct aggregation time | Aggregation state and temporaries beyond inputs/output/shared scan |
| --- | --- | --- |
| Histogram | `O(Q·(N + J·L))` for filtering, `bincount` and adding bins. Single extraction `O(QL)`; grid extraction `O(Q·[L + F·(log(L+1)+C)])`. | `O(BL)` counts, `O(T+L)` transient keys/masks and one dense bincount. Prefix extraction needs at most one `C × (R+1)` table and a block of votes. |
| Labeled heap | `O(Q·[N log(K+1) + K + C])` worst-case for nonempty input; updates/ignores of equal/worse distances avoid heap replacements. Clearing sparse overflow dictionaries is amortized over inserted ties. | `O(B·(K+C))` including transient compacting of Python heap entries into arrays; no distance histogram. |
| Chunk partition | `O(Q·[N + J·(K+C) + K+C])` with linear NumPy selection per combined tile; no Python loop per candidate. Repeatedly moving retained candidates can hurt for `K` large relative to `T`. | `O(B·(K+C))` retained plus `O(T+K+C)` scratch for the current query's selection indices, candidates, masks and votes. |

Conventional extraction for one configuration costs `O(Q·(K+C))`; for a grid the sorted-record sweep costs up to `O(Q·[K log(K+1) + F·(log(K+1)+log(F+1)+C)])` and `O(K+C+F)` temporary space per active sweep. The legacy two-pass diagnostic scans distances twice and keeps `O(B·(K+C))` plus tile temporaries. None of these methods is constant-total-memory: the reference and returned answers still grow, and `K` can approach `N`.

For `S` shards, sum worker scan costs at each local `n`, including repeated query packing/validation. Slice descriptors take `O(S)` space and their once-only coverage check takes `O(S log S)` time. Basic slices share reference words, labels and scratch. Per query the reducer adds `O(SL)` cells or selects from at most two `K`-record sets per merge (`O(S·(K+C))` selection/counting work). Codec work and buffers also count: histogram packing examines all `L` cells; top-K packing examines at most `K` records and `C` counts. Only the current local summary/frame, its decoded form and the accumulated result are needed, not `S` local histograms or heaps. The simulator runs workers sequentially; shard phase times are not parallel wall times.

## Experimental protocol

The [runner](../../experiments/class_distance_knn.py) pins **both** the development workload and its transfer-certificate hashes and rejects `CSE542_ALLOW_FINAL_TEST`. A fresh untimed process creates kNN result digests from **unpacked** feature comparisons for each requested size/grid; the old nearest-score certificate is not a kNN oracle. The controller checks every timed result, stops on a mismatch or budget failure, and publishes `summary.json` only on complete success.

Each method/size/shard count/configuration (or grid)/repeat gets a **fresh child**, one at a time, with the five numeric thread limits set before import. Admission is 4.50 GiB available; the existing 5 ms RSS watchdog covers loading, packing and retrieval with a 512 MiB child budget. A lifetime peak above budget also invalidates a completed trial. Sampling is not a hard OS limit and sampled phase peaks can miss short allocations. Outputs require a new directory outside the input, with no symlinked path components. `plan.json` records inputs, source hashes, settings and environment; per-trial JSON includes:

* `pack_ns` for reference construction; `retrieval_ns` from the packed index to **all answers**, including first scratch allocation. For a cold index in memory sum the two. Loading, hashing and process startup are excluded. Compare like modes: `single` truncates to that radius for each arm; `reuse` shares one scan over the same Cartesian grid for **each** arm.
* `stats.distance_ns` for producing distance tiles (including packing queries), `aggregation_ns` for consuming them and building local summaries, `extraction_ns` for computing the requested counts, and separate encode/decode/merge times in shard trials. Small instrumentation and orchestration costs remain in the end-to-end time. `--shards 0` is direct; `1` adds the codec/control path; `2/4/8` simulate partitioned retrieval. Compare histogram against **both** conventional arms, particularly vectorized partition. Do not interpret Python heap loop cost as an inherent kNN disadvantage.
* Input/layout/label/output bytes, retained tile bytes, whole-process sampled phase peaks and OS lifetime peak. Separate `--trace` trials report allocations during packing and `traced_auxiliary_peak_bytes` during retrieval with the final output preallocated before tracing. This latter peak includes Python and NumPy-traced scratch, summaries and codec allocations, not inputs/returned storage or all native RSS. Traced trials set `timings_valid=false`.

### Prepared commands — for a dedicated benchmark window

Run at the repo root. Generate a new ID on every invocation of this recipe. Start with **128 queries**. No benchmark results from these commands are claimed here.

```sh
PY=/var/folders/0w/2y00tghn5t57zbc1f0st4trh0000gn/T/opencode/replay-env/bin/python3
INPUT=results/flow_retrieval_workload_extended_20261125
ID=$("$PY" -c 'import uuid; print(uuid.uuid4().hex)')
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset CSE542_ALLOW_FINAL_TEST

"$PY" -m experiments.class_distance_knn "$INPUT" "results/knn_single_$ID" \
  --mode single --sizes 1000 --queries 128 --k 1 128 --radius 5 57 --shards 0 4 --repeats 1

"$PY" -m experiments.class_distance_knn "$INPUT" "results/knn_grid_$ID" \
  --mode reuse --sizes 1000 30000 --queries 128 --k 1 10 128 1000 --radius 0 5 17 57 \
  --shards 0 1 2 4 8 --partition contiguous --repeats 3

"$PY" -m experiments.class_distance_knn "$INPUT" "results/knn_memory_$ID" \
  --mode single --sizes 30000 --queries 128 --k 1 1000 --radius 5 57 --shards 0 4 --trace
```

For the reuse benefit, compare identical grids/partitions in `single` and `reuse` with **separate fresh outputs** (sum independent `single` retrieval times, charge construction according to index lifetime). Repeat with `--partition interleaved` to check sensitivity to the class-ordered reference prefix. A cold 128-query prefix, one host and in-process messages do not establish steady-state performance, accuracy or distributed speedup.

## Verification on this revision

* **26 lightweight tests passed** with the supplied interpreter and one numeric thread: 13 algorithm/codec tests, 9 runner tests, and 4 existing exact/bounded scorer regressions (missing/unseen, invalid inputs and wide accumulator). The [algorithm fixtures](../../tests/test_class_distance_knn.py) use independent scalar bin comparisons, sort eligible distances and count classes. They check intermediate cutoff drops, cross-class ties, input order, zero valid bins, empty and uneven shards, 1/2/4/8 shards, reversed arrival and tree reduction, wide symbols, and actual reply lengths. [Runner tests](../../tests/test_class_distance_knn_runner.py) cover prefix ownership, CLI routing, admission/refusal, output protection and stopping on incorrect votes. Child launching is mocked in the harness tests.
* **Read-only development check:** the first 128 archived queries against 250 reference rows, for `(1,0)`, `(10,5)`, `(128,57)` and `(1000,57)`. All three methods matched the unpacked oracle digests both directly and with four serialized shards. This is a correctness check only.
* Subsequently, `python3 -B -m unittest discover -s tests` passed **323 tests (7 skipped)** in 119.560 s, including `test_scratch_does_not_grow_with_reference_or_batch` (4,000/16,000 references, 50/2,000 queries). `python3 -B drift_detection/test_drift_psi.py` passed **20/20**. Both used the supplied Python and one numeric thread. The full suite emitted existing unclosed-file and timestamp-format warnings.

```sh
"$PY" -m unittest tests.test_class_distance_knn tests.test_class_distance_knn_runner
# Deferred broader checks, on a clear machine:
"$PY" -m unittest discover -s tests
"$PY" drift_detection/test_drift_psi.py
```

## Local measurements: 2026-11-26

Apple M2 MacBook Air, macOS 15.8.3 ARM64, Python 3.12.0, NumPy 1.26.4 and psutil 7.2.2. The frozen development workload and certificate matched the pinned hashes. Each child was isolated, one numeric thread, with the 4.50 GiB admission guard and 512 MiB 5-ms RSS watchdog. All **330 completed timed trials** (24 pilot, 90 reuse-grid, 192 matched single-configuration and 24 trace diagnostics) passed the independent unpacked kNN oracle; no completed trial exceeded the budget. The 24 trace trials are allocation diagnostics, not timing measurements. The benchmark uses 128 ordered queries; results are not classification accuracy or independent application samples. The simulator is serial on one host, not a distributed runtime.

**Repeatability:** the reuse-grid rows below are medians of three independent child trials per arm. The matched single-configuration rows and diagnostic rows are **one trial per arm**. A proposed three-repeat single-configuration follow-up was refused at **4.34 GiB available**, below the 4.50 GiB guard, before creating its output. Do not treat its refusal as a successful trial or pool it with completed measurements. Some single-trial values exhibit substantial host noise; comparisons within a few milliseconds are not reliable speedup claims.

### Same 16-configuration grid, shared scan

`k = 1, 10, 128, 1000`, radius `0, 5, 17, 57`; contiguous partitions. Retrieval includes scan, aggregation and extraction for the **whole grid**, but excludes reference packing and workload loading. Throughput is `128 / retrieval_seconds`: a query/s is one query answered for all 16 configurations, not 16 independent queries. Peak is sampled whole-process retrieval RSS, not index memory.

| References | Shards | Arm | Median retrieval ms / 128 queries | Queries/s | Median sampled RSS MiB | Reply bytes, all queries | Merge ms |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1,000 | direct | histogram | 7.59 | 16,864 | 38.55 | 0 | — |
| 1,000 | direct | heap | 84.71 | 1,511 | 41.91 | 0 | — |
| 1,000 | direct | partition | 12.11 | 10,570 | 38.08 | 0 | — |
| 30,000 | direct | histogram | 121.10 | 1,057 | 49.17 | 0 | — |
| 30,000 | direct | heap | 973.06 | 132 | 53.06 | 0 | — |
| 30,000 | direct | partition | 194.98 | 656 | 48.50 | 0 | — |
| 30,000 | 1 | histogram / heap / partition | 122.43 / 979.71 / 203.45 | 1,046 / 131 / 629 | 47.38 / 52.11 / 47.38 | 29,920 / 112,312 / 112,312 | ~0.001 each |
| 30,000 | 2 | histogram / heap / partition | 126.68 / 1,202.34 / 240.90 | 1,010 / 106 / 531 | 49.38 / 51.94 / 48.72 | 49,613 / 222,887 / 222,887 | 0.023 / 6.703 / 5.521 |
| 30,000 | 4 | histogram / heap / partition | 151.18 / 1,557.81 / 306.92 | 847 / 82 / 417 | 46.62 / 51.92 / 50.25 | 87,853 / 469,482 / 469,482 | 0.065 / 19.652 / 18.214 |
| 30,000 | 8 | histogram / heap / partition | 205.09 / 2,053.86 / 399.40 | 624 / 62 / 320 | 48.89 / 52.72 / 52.84 | 161,132 / 941,875 / 941,875 | 0.141 / 41.254 / 40.142 |

At 30,000 direct, the histogram's median 121.10 ms was 1.61× faster than vectorized partition; median packed-reference construction was 13.16 / 13.36 / 13.58 ms for histogram / heap / partition, respectively. Median distance computation was 101.1 / 102.4 / 100.1 ms; median aggregation was 16.6 / 866.4 / 87.3 ms. The large heap difference includes Python per-row work and is not evidence that a compiled heap must be that slow. Four simulated shards took longer than direct for every arm: these are sequential worker-plus-codec costs, not parallel speedup. Median sampled process RSS fluctuated between repeats (e.g. 30k direct histogram 45.8–49.3 MiB, partition 47.8–58.0 MiB), so these results do **not** establish a process-RSS advantage over partition.

### Matched end-to-end single configurations and communication

One run per arm; 30,000 references, four simulated shards, 128 queries. Times include retrieval and extraction; bytes are all four shard replies including headers. Heap and partition emitted identical reply sizes. The histogram uses a radius-truncated histogram, not the prebuilt 57-bin grid. Compare with the direct 30k one-run timings: at `(k=1,r=5)` histogram / heap / partition were **116.16 / 304.55 / 117.00 ms**, and at `(1000,57)` **118.03 / 1046.58 / 190.84 ms**. This shows partition essentially tied the histogram at the tight radius in this single run, while histogram won the large-`k`, full-radius comparison.

| k | Radius | Histogram ms | Partition ms | Heap ms | Histogram bytes | Conventional bytes | Histogram / partition merge ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 | 150.55 | 158.91 | 415.34 | 7,452 | **2,832** | 0.032 / 3.349 |
| 10 | 5 | 149.8 | 172.2 | 513.3 | 7,452 | **4,609** | 0.03 / 5.38 |
| 128 | 5 | 153.9 | 156.3 | 523.6 | **7,452** | 20,209 | 0.03 / 4.86 |
| 1000 | 5 | 160.1 | 162.8 | 511.7 | **7,452** | 27,956 | 0.034 / 2.985 |
| 1 | 17 | 174.7 | 168.9 | 485.8 | 26,767 | **3,040** | 0.05 / 3.50 |
| 10 | 17 | 169.0 | 252.7 | 716.3 | 26,767 | **7,014** | 0.04 / 7.44 |
| 128 | 17 | 171.6 | 211.9 | 846.7 | **26,767** | 51,544 | 0.04 / 8.50 |
| 1000 | 17 | 168.1 | 196.6 | 842.2 | **26,767** | 270,082 | 0.04 / 12.24 |
| 1 | 57 | 151.6 | 170.2 | 495.6 | 87,853 | **3,040** | 0.09 / 3.52 |
| 10 | 57 | 307.2 | 212.2 | 844.3 | 87,853 | **7,048** | 0.17 / 6.97 |
| 128 | 57 | 147.1 | 228.5 | 838.1 | 87,853 | **59,276** | 0.07 / 9.42 |
| 1000 | 57 | 147.8 | 298.9 | 1,636.9 | **87,853** | 469,482 | 0.07 / 18.06 |

For this sample, the reply-size crossover falls **between k=10 and 128** at radii 5 and 17, and **between k=128 and 1000** at radius 57; the exact crossover was not searched. Histogram lost in size at small `k`, sometimes by more than 28×. The `(10,57)` histogram timing is an obvious noisy observation relative to adjacent arms and is retained, not excluded. Merge timings measure only the reducer's in-process merge operations; retrieval includes serialization and decoding as well.

### Grid reuse and auxiliary memory

At 30,000 references, the sum of the 16 independent **single-repeat** direct retrievals was histogram / heap / partition **2,028.68 / 7,749.13 / 2,288.25 ms**. The respective three-repeat median **reuse** times were **121.10 / 973.06 / 194.98 ms**. With four shards: single sums **2,617.88 / 9,747.82 / 3,014.41 ms**, reuse medians **151.18 / 1,557.81 / 306.92 ms**. These are descriptive comparisons across separate runs with different repeat counts and host conditions; `single` scans each configuration separately and `reuse` retains one summary for all 16, for every arm. Packing is excluded from both; add one construction when modeling a shared index lifetime.

At 30,000 rows the isolated `--trace` diagnostics measured direct retrieval auxiliary peaks of **1.263 / 1.271 / 1.281 MiB** at `(1,5)` and **1.291 / 4.216 / 1.344 MiB** at `(1000,57)` for histogram / heap / partition. Four shards at `(1000,57)` measured **1.318 / 4.317 / 1.432 MiB**. These tracemalloc peaks exclude the preallocated answer and existing input/reference arrays and do not replace whole-process RSS; trace substantially slows Python-heavy code and its timings are invalid. The 30k packed reference/schema is 960,228 bytes; the int16 reference input is 3,420,000 bytes, and labels add 30,000 bytes. They are distinct from scratch and outputs.

The ignored local snapshots are `results/knn_review_small_20261126_b1/`, `results/knn_review_grid_20261126_b1/`, `results/knn_review_single_20261126_b1/` and `results/knn_review_memory_20261126_b1/`. Each contains the plan, oracle certificate, per-trial records and completed summary. Inputs are shared symlinks and were only read. Timings exclude cold artifact loading and network traffic; communication sizes are codec bytes, not measured network performance.

## Repeated single-configuration follow-up and independent reference availability

On the same macOS host and pinned environment, `results/knn_followup_single_20261126_c1/` contains **270 completed, independently oracle-checked trials**: 30,000 reference positions, 128 fixed query appearances, `k=1,128,1000`, radii 5 and 57, direct and 1/2/4/8 contiguous simulated shards, three methods and three repetitions each. Children ran sequentially with the 4.50 GiB admission guard, 512 MiB RSS watchdog and one numeric thread. Every trial scanned the same packed distance representation; retrieval time includes distance computation, aggregation, shard serialization/reduction where applicable, and final answer extraction. Construction, input loading and the independent oracle are outside retrieval time. This corrects the preceding section's single-repetition limitation for these six configurations, but does not increase the number of independent queries or hosts.

With the interpreter, input and thread exports set as in the prepared commands above, reproduce into a **new** output directory:

```sh
"$PY" -m experiments.class_distance_knn "$INPUT" "results/knn_followup_$ID" \
  --mode single --sizes 30000 --queries 128 --k 1 128 1000 --radius 5 57 \
  --shards 0 1 2 4 8 --repeats 3
```

### Direct retrieval, three repetitions

Times are median **[minimum–maximum]** milliseconds for 128 queries; queries/s is 128 divided by median retrieval seconds. Sampled RSS and aggregation are medians. RSS is whole-process and includes runtime/input/allocator state; it is not an index-only measurement. Construction is independently timed and excluded from retrieval.

| k, radius | Arm | Retrieval ms [range] | Queries/s | Aggregation ms | Retrieval RSS MiB | Pack ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1, 5 | histogram | 116.9 [116.7–117.1] | 1,095 | 16.4 | 49.2 | 13.1 |
| 1, 5 | partition | 118.8 [117.6–131.9] | 1,077 | 17.1 | 54.8 | 14.2 |
| 1, 5 | heap | 304.2 [302.9–306.3] | 421 | 203.0 | 47.6 | 13.0 |
| 1000, 5 | histogram | 117.5 [116.7–117.6] | 1,089 | 16.2 | 48.2 | 13.9 |
| 1000, 5 | partition | 115.3 [115.0–116.8] | 1,110 | 15.1 | 47.9 | 13.5 |
| 1000, 5 | heap | 487.6 [482.1–488.1] | 263 | 385.0 | 48.5 | 13.5 |
| 1, 57 | histogram | 119.9 [117.8–119.9] | 1,068 | 16.6 | 48.8 | 13.3 |
| 1, 57 | partition | 121.5 [121.2–121.8] | 1,053 | 19.5 | 48.7 | 13.6 |
| 1, 57 | heap | 324.0 [321.9–325.4] | 395 | 222.4 | 47.8 | 13.8 |
| 128, 57 | histogram | 118.1 [116.7–119.9] | 1,084 | 16.7 | 47.0 | 13.6 |
| 128, 57 | partition | 155.8 [153.6–157.8] | 822 | 54.1 | 48.4 | 13.5 |
| 128, 57 | heap | 669.4 [660.6–670.7] | 191 | 566.0 | 47.7 | 13.1 |
| 1000, 57 | histogram | 122.0 [117.3–127.1] | 1,049 | 17.4 | 49.2 | 13.5 |
| 1000, 57 | partition | 190.7 [189.4–204.6] | 671 | 87.7 | 50.5 | 13.7 |
| 1000, 57 | heap | 979.2 [966.7–1033.8] | 131 | 873.4 | 59.5 | 13.6 |

At radius 5 the histogram and vectorized partition are close; partition has the lower median at `k=1000`. At radius 57 and larger `k`, histogram retrieval is faster in these trials (1.32× at `k=128`, 1.56× at `k=1000`, relative to partition). At `k=1,r=57` the small difference should not be generalized from three measurements. The heap is Python-loop-heavy; do not extrapolate its overhead to a compiled conventional baseline. A cold in-memory index needs packing time as well; disk I/O and startup are not in these figures. Median RSS does not show a consistent memory winner.

### Shards and communication

The values below are **actual serialized reply bytes** for all 128 queries including message headers, identical between the heap and partition arms; they are not network timings. Size was deterministic over three repeats. `H/P` means histogram / conventional partition. Radius 5 crosses between the measured `k=1` and `128` at every shard count; radius 57 crosses between `k=128` and `1000`. No intermediate `k` was tested, so these are intervals, not exact crossover points.

| Simulated shards | r=5, k=1 H/P | r=5, k=128 H/P | r=5, k=1000 H/P | r=57, k=1 H/P | r=57, k=128 H/P | r=57, k=1000 H/P |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2,608 / **810** | **2,608** / 6,506 | **2,608** / 25,591 | 29,920 / **832** | 29,920 / **12,901** | **29,920** / 112,312 |
| 2 | 4,345 / **1,544** | **4,345** / 12,518 | **4,345** / 27,252 | 49,613 / **1,616** | 49,613 / **28,203** | **49,613** / 222,887 |
| 4 | 7,452 / **2,832** | **7,452** / 20,209 | **7,452** / 27,956 | 87,853 / **3,040** | 87,853 / **59,276** | **87,853** / 469,482 |
| 8 | 12,791 / **5,130** | **12,791** / 27,102 | **12,791** / 29,364 | 161,132 / **5,804** | 161,132 / **121,633** | **161,132** / 941,875 |

At `(k=1000,r=57)`, median retrieval for 1/2/4/8 shards was histogram **120.8/125.6/153.7/197.2 ms**, partition **197.0/233.3/301.2/399.0 ms**, and heap **972.9/1265.0/1587.9/2140.2 ms**. Median merge time was histogram **approximately 0/0.03/0.07/0.17 ms** versus partition **approximately 0/5.51/18.48/40.04 ms**. These are serial local simulations; more shards add work here and the results do not measure distributed speedup or actual network transfer.

### Independent-flow scaling: blocked by the frozen population

The larger requested sizes were **not** benchmarked using tiled or duplicated flows. A read-only audit of all 130 staged development shards verified the existing config, app-group, reference-edge, store-manifest and individual shard hashes, checked every capture against the final-test guard and replay allowlist, used the frozen package roles and bin edges, and counted distinct source row IDs whose 57 bins were all valid. Among **reference-role, older-benign** rows there are **28,797** distinct complete source IDs; among **reference-role known-adware** rows there are **5,800**. No selected reference-role occurrence had a missing bin. At an exact 90:10 mixture, the maximum in this *staged, original-role* population is therefore `10 × min(floor(28,797/9), 5,800) = 31,990` unique source IDs. This is not a claim about all development data outside this particular staged replay or about statistically independent devices/sessions.

The requested 60,000, 100,000, 200,000 and 300,000 sizes exceed that limit; even ignoring the 90:10 constraint, those two reference strata contain only 34,597 distinct IDs in this staged population. The frozen 30,000-position workload used above contains **29,992 distinct source IDs** because its original 1,000-row prefix was sampled with replacement. It is consequently a useful historical workload comparison but **not** a 30,000-unique-flow scalability measurement. No new 30,000-unique workload was staged or benchmarked in this follow-up: the existing runner explicitly pins the frozen archive and caps `--sizes` at 30,000. Producing a new unique-prefix artifact requires a separately validated staging/provenance and certification path rather than substituting data into the pinned runner. No 31,990-size performance or reference-size scaling curve was measured. The earlier 1,000/30,000 reference-position grid provides the only existing size comparison; it must not be presented as the requested independent-flow scaling.

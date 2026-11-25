# Exact color-class feasibility for historical flow retrieval

**Recommendation:** implement a small, standalone exact inverted-index and color-class benchmark. Redundancy persists at larger reference sizes and is exercised by actual development queries. This establishes a reason to prototype, not a measured retrieval speedup or an adaptive-retraining benefit.

## Workload and method

`experiments/color_class_feasibility.py` reconstructs the existing [feature-overlap workload](feature-overlap-feasibility.md) from hash-checked, already-staged v3 development shards. It checks capture IDs against the replay whitelist and reserved-data guard before reading features. It reuses all 57 frozen PSI features and the original binning function, producing 316 possible `(feature, bin)` tokens. The 1,000-row reference is the original fixed-seed 900 older-benign / 100 known-adware draw from reference packages. Its 992 distinct source IDs reflect the original sampling with replacement; posting IDs are **reference row positions**, so those occurrences retain their original meaning. Smaller sizes are 90/10 prefixes within each stratum. Larger sizes retain those prefixes and add seeded draws without replacement from the same reference reservoirs, excluding already selected source IDs. Rows are renumbered within each size.

All sizes use the same 16,000 query appearances in the 80 original sampled evaluation windows, including unfamiliar benign traffic and the Selfmite substitutions. Each window's ordered row-ID hash must match the archive. Query appearances may repeat and do not represent 16,000 independent flows or applications. No model, saved probabilities, or raw shared Parquet is needed.

For each nonempty token, the probe forms its sorted list of reference row positions. Colors are keyed by the **entire canonical uint32 byte sequence**: a hash collision alone cannot merge lists. Empty tokens are not counted as nonempty lists and require no traversal. This script counts redundancy and projected work; it does not build a queryable index or run indexed similarity queries.

## Measurements

“Excess duplicates” counts lists beyond the first exact copy; “shared lists” counts all lists in a class of size at least two. Lengths are in row IDs.

| Reference rows | Nonempty / unique | Excess duplicates | Shared lists | Length min / median / p90 / max | Conventional bytes | Color-class bytes | Estimated saving |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 250 | 310 / 279 | 31 | 45 | 1 / 26 / 120 / 247 | 58,268 | 46,780 | 19.7% |
| 500 | 310 / 284 | 26 | 35 | 4 / 53 / 234 / 496 | 115,268 | 93,608 | 18.8% |
| 1,000 | 311 / 285 | 26 | 35 | 1 / 103 / 485 / 993 | 229,268 | 184,668 | 19.5% |
| 4,000 | 311 / 288 | 23 | 34 | 7 / 407 / 1,936 / 3,959 | 913,268 | 751,044 | 17.8% |
| 16,000 | 311 / 288 | 23 | 34 | 29 / 1,612 / 7,937 / 15,830 | 3,649,268 | 2,990,812 | 18.0% |

At the original size, **8.4% of nonempty lists are excess exact copies** and 11.3% are in shared classes. There are nine shared classes, with two to six tokens each. At 16,000 rows the excess-copy fraction is 7.4%. The number of opportunities falls as additional rows distinguish some previously equal lists, but the savings remain material under this layout.

### Reuse on the queries

For each query, conventional lookup visits each matching nonempty token's posting list; a grouped lookup would visit each touched class once with weight equal to the number of matching tokens in that class. Keeping the multiplicity is necessary for exact match counts. The table reports modeled work, including the full length of every list visited, before counting accumulator or grouping overhead.

| Reference rows | List traversals, conventional → grouped | Fewer traversals | Fewer row-ID entries visited |
| ---: | ---: | ---: | ---: |
| 250 | 911,955 → 709,181 | 22.2% | 31.6% |
| 500 | 911,955 → 727,098 | 20.3% | 28.9% |
| 1,000 | 912,000 → 727,143 | 20.3% | 29.1% |
| 4,000 | 912,000 → 747,655 | 18.0% | 25.5% |
| 16,000 | 912,000 → 747,655 | 18.0% | 25.6% |

Every archived query appearance touched at least one color more than once at every tested size. At 1,000 rows, grouping would skip **4–18 repeated list visits per query**, mean **11.55**, and reduce row-ID visits from 382,747,587 to 271,250,129. Longer shared lists help explain why entry savings exceed traversal savings. Query reuse is specific to these traffic mixes and bins, not a guarantee for other captures or a changed reference.

### What the byte estimates include

- **Conventional:** concatenated uint32 row IDs and a uint32 offset table of `316 + 1` entries, including offsets for empty lists.
- **Color-class:** concatenated unique uint32 postings, uint32 offsets for `unique + 1` classes, and a uint32 token-to-color array of length 316 with a sentinel for empty lists. For 1,000 rows the components are **182,260 + 1,144 + 1,264 bytes**.
- The estimates include the layout's index mapping overhead. Both use the same implicit feature/bin token numbering and frozen reference metadata; common metadata, object/allocator overhead, construction scratch space, and query accumulators are outside both estimates. Different encodings (such as narrower row IDs or compressed bitmaps) can change the comparison.

The **measurement script** took **23.90 s** and reached **260.1 MiB process peak RSS** on macOS ARM64. This covers staging reads, binning, sampling, analysis arrays and the Python runtime. It is neither the resident memory of an index implementation nor query latency. The workload has no nonfinite query/reference cells, so current byte and traversal estimates do not include a missing-dimension denominator path. Future exactness tests must cover missing cells: indexed match counts alone are not enough to reproduce the original common-valid-dimension denominator, and references with zero common valid dimensions must retain the original no-match behavior.

## Reproduce and decide

Use the existing staged shards, frozen reference, population manifest, and archived `windows.json` referenced by the [original screen](feature-overlap-feasibility.md). Use a fresh output path:

```sh
python3 -m unittest tests.test_color_class_feasibility
python3 -m experiments.color_class_feasibility --output results/color_class_feasibility_repeat.json
```

Local ignored run `results/color_class_feasibility_20261125.json` (SHA-256 `2f12e7b55321d64bb021673c3a2ded861b876b224ec39acddc29d0e170d65b74`) includes posting-length percentiles, class multiplicities, full query-reuse histograms and storage components. Timing and RSS can vary between reruns.

Prototype only enough to compare vectorized brute force, conventional compact postings and exact color grouping on the same scores, including missingness, multi-token weights and ties. Then measure build cost, resident bytes and query throughput before adopting the layout. The 1,000-row absolute saving is only about **44 KiB**; do not assume grouping overhead pays off at that size. This is an independent retrieval experiment and the earlier novelty-trigger no-go still holds. MST-based compression between **nonidentical** lists is future work.

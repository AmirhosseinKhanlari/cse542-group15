# Experimental bitmap histogram kNN — incomplete evaluation

This experimental branch adds `BitmapKnnIndex`, a correctness-first ordinary
or color-deduplicated bitmap index for complete references with at most 15
bins per feature. It preserves the packed kNN missing-query, unseen-bin,
radius and tie-inclusive vote contract. Labels are row-aligned metadata used
only to build class masks, not distance features. Color equivalence uses the
existing exact word refinement and is local to each constructed index.

`histogram` returns materialized per-query, per-class distance counts, and
`retrieve_many` extracts multiple configurations from that histogram. It
reuses the existing carry-save counter; repeated color IDs are added once per
occurrence, preserving exact multiplicity. This is **not yet the optimized
weighted-color implementation**. Both arms allocate a full output histogram
for the requested query block; unlike the packed arm, they do not currently
stream summaries within the call. `persistent_bytes` counts logical owned
arrays including class masks, not capacity, allocator overhead, or RSS.

`Histogram::add` now checks all additions before mutation, so overflow is
reported without partially updating the destination. The test
`rust/flow_index/tests/bitmap_knn.rs` checks individual cells against an
independent scalar oracle on seeded small inputs, compares votes and cells to
the packed implementations at word boundaries, and merges independently
constructed uneven and empty physical shards.

The existing `native_bench` has preliminary direct-only
`bitmap-histogram` and `color-bitmap-histogram` arms, alongside packed
histogram and partition. Their benchmark outputs are checked against the same
staged unpacked oracle. For the kNN suite `persistent_bytes` now includes
packed labels as well as bitmap class masks; earlier campaign figures used a
separate packed label field and must not be silently mixed with these.
Bitmap simulated-shard timings are not supported and are skipped. The current
benchmark includes the counting allocator and internal sampler in timing,
does not save an RSS time series, and cannot measure current RSS on macOS.
The bitmap time-component fields are not separately instrumented. **Do not use
this preliminary harness for final matched throughput or memory conclusions.**

Verification in this worktree:

```sh
cargo test --manifest-path rust/flow_index/Cargo.toml
cargo test --release --manifest-path rust/flow_index/Cargo.toml
python3 -m unittest discover -s tests
python3 drift_detection/test_drift_psi.py
```

Debug and release Cargo tests passed. The full Python run had 325 tests,
10 skips and two errors because available memory fell to 4.42–4.43 GiB,
below the existing 4.50 GiB admission guard; the guard was not relaxed.
The detector suite passed 20/20. The prior audit's Python oracle parity
checks apply to the existing packed and score paths, not yet to these new
bitmap arms. No new certified workload benchmark or new RSS measurement
is reported.

Remaining P0–P2 work: compare the new arms directly with the independent
Python oracle and archived development workload, including randomized
physical shards and serialized histograms; implement externally sampled,
timestamped phase-aware RSS plus OS high-water marks, separated from clean
throughput runs; optimize bounded histogram output and color multiplicity only
after correctness; run three or more matched repetitions at 4k, 16k and 30k
with the memory admission guard; publish raw data and variation. The existing
`results` artifacts are Git-ignored and must not be overwritten. Final-test
data must not be accessed. Multiprocess execution and AWS integration are
explicitly deferred.

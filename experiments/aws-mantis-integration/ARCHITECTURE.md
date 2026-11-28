# Worker ownership and exact reduction

**Every coordinator run partitions historical positions.** With one worker it has the whole reference; with W
workers each has only its own shard. `direct` uses one unsplit reference with no TCP. The old proposal's
“non-partition backend” referred to `Backend::is_partition()` selecting **TOP1 for backend A only**. Every arm,
including the histogram arms C, Ck and Mt, uses the same physical partitioning.

## From files to results

1. `distributed/staging.rs` permutes positions using seeded SplitMix64/Fisher–Yates. Shard `i` gets the
   half-open range `[floor(iN/W), floor((i+1)N/W))` in that permutation. Position IDs are unique even for
   identical vectors or replicated input (`--copies`; the A/B uses one copy). The manifest fixes counts,
   global class vocabulary, hashes of each physical assignment and the staged query file.
2. A worker verifies its positions, reference, labels, counts, shapes and class populations. C/Ck build
   `BitmapKnnIndex` in memory. Mt stream-builds a temporary Plain/Tokens `.idx` from its reference (`i1` or
   little-endian `i2`) and an `i64` scratch copy of its labels; opens it on heap or read-only mmap; checks its
   header; then binds its socket and announces the port. The class masks only count real positions, never padding.
   The index file lives through service; there is no prebuilt-index deployment flag. Treat staged files as immutable.
3. The coordinator replays the permutation and checks READY against the manifest. It has query rows but no
   historical index. Each batch fans out to **all** workers, one persistent TCP connection each. Mt calls
   `IndexView::histogram_kstop_batched` in groups of up to eight inside the existing 32-query blocks.
   Each worker replies with class-by-distance counts in one HST1 frame (not local votes).
4. `distributed/service.rs::reduce_histograms` validates frame identity/schema and counts, adds corresponding cells
   with checked arithmetic, and calls `Histogram::votes` on the sum. It waits for all shards for each batch.
   After shutdown acknowledgement the coordinator can write `--cells-out`, an int64 `[query,class,distance]`
   array, as well as int64 `[config,query,class]` votes. A missing shard is an error, never a zero contribution.
   Workers serve one coordinator and exit. For frame limits and fault handling see the
   [native protocol guide](../../docs/developer/rust-distributed.md).

## Why the global boundary and its ties survive local early stopping

Distance is the number of **query-valid features** whose categorical bins differ. Skip `-1` in a query;
an unseen nonnegative bin is a mismatch. References are complete, with at most 15 bins per feature.
A query with no valid feature yields zero cells and votes. Labels select a histogram column, never a feature.

Fix a valid query and a requested `(k,r)` with nonnegative radius. Let `R=min(r,valid_features)`. Let `F_i(d)`
be the number of positions on shard `i` at distances at most `d`. Coverage gives `F(d)=sum_i F_i(d)`; in
particular `F_i(d) <= F(d)`. Define the global cutoff `t` as the first level at which `F(d)>=k`, capped at
`R` (use `R` if fewer than k are eligible). For **any** `d<t`, neither the radius nor the kth row has been
reached globally, hence neither has been reached on any shard. Each shard must evaluate through `t`, and
it counts the **entire** level before testing its stop condition. For a configuration grid it stops only when
*every* configuration settles, so the argument applies to each. Negative radii yield zero votes.

Consequences:

- Through `t` the merged counts are the true global histogram, bin by bin and class by class. All duplicate
  positions and all boundary ties survive. Cells above the last guaranteed cutoff can be partial under Ck/Mt:
  a nonzero there is not necessarily the full count. C computes the full requested radius.
- For unbounded **d1**, send `(1,features)`. The first occupied level is d1, and its count over all classes
  is the exact number of nearest ties. No occupied eligible level means no result, not distance zero.
- For strict **top-k distances**, consume counts in increasing distance, clipping the last level to the remaining
  slots; return fewer if fewer are eligible. For **tie-inclusive votes**, include the entire final level, so
  the sum can exceed k. Neither yields neighbor IDs or selects an individual among tied positions. Summing local
  top-k *votes* would retain rows displaced by closer rows elsewhere; arbitrary tie-broken local lists can
  discard needed ties. The independent TOP1 path uses additional boundary-overflow information.
- An empty shard still verifies and builds a zero-row Tokens index, sends READY, correctly shaped all-zero
  summaries and a shutdown echo. Even a wholly empty reference is supported (one empty class); no d1 exists.

`rust/flow_index/tests/mantis_distributed.rs` tests these claims against a scalar sort and Ck, including
uneven, empty and multi-chunk shards. `tests/test_rust_distributed_mantis.py` exercises the actual codec,
processes and coordinator. See [verification](VERIFICATION.md) for the executed cases.

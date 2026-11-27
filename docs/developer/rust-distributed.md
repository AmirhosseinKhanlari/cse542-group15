# Distributed Rust retrieval

Physical staging permutes position IDs using SplitMix64 Fisher–Yates (seed
542 by default) and splits them at `floor(i*N/W)`. Each `worker-NNNN/`
contains `reference.npy`, `labels.npy`, global `counts.npy`, and
`positions.npy`. With `--copies C`, position `j` denotes source row `j % Nbase`;
duplicate values retain distinct positions. Feature and label files preserve
their scalar dtypes. Labels and position IDs never enter distance calculations.

`manifest.txt` records the run ID, source file hashes, permutation algorithm,
seed and hash, global dimensions, per-shard class counts and file hashes.
The position assignment can be verified from this manifest without access
to reference features. A stage is usable only after the manifest is written.

## Running the native binary

Build on Linux for the target architecture with `cargo build --locked --release
--manifest-path rust/flow_index/Cargo.toml --bin flow_distributed`. Use the same
binary on the coordinator and workers. In the commands below `INPUT` names an
existing `experiments.rust_native_stage` output and the destination `STAGE`
must be new. `VOTES` must also be a new path. From the repository root:

```sh
BIN=rust/flow_index/target/release/flow_distributed
WORK=$(mktemp -d)
STAGE=$WORK/stage
VOTES=$WORK/votes.npy
GRID=1:5,128:5,1000:5,1:57,128:57,1000:57
ARM=A
"$BIN" stage --reference "$INPUT/30000_reference.npy" --labels "$INPUT/30000_labels.npy" \
  --counts "$INPUT/30000_counts.npy" --queries "$INPUT/30000_knn_queries.npy" \
  --out "$STAGE" --workers 2 --seed 542
```

For two local terminals use `ID=0 PORT=7400` in one, `ID=1 PORT=7401` in
the other. Set `BIN`, `STAGE` and `ARM` to the same values in each shell.
The worker binds only after building its index and releasing construction inputs:

```sh
"$BIN" worker --manifest "$STAGE/manifest.txt" --shard-root "$STAGE" \
  --shard-id "$ID" --backend "$ARM" --listen "127.0.0.1:$PORT"
```

```sh
"$BIN" coordinate --manifest "$STAGE/manifest.txt" --queries "$STAGE/queries.npy" \
  --endpoints 127.0.0.1:7400,127.0.0.1:7401 --backend "$ARM" --configs "$GRID" \
  --batch-size 200 --out "$VOTES" --metrics-out "$WORK/metrics.txt"
"$BIN" compare --expected "$INPUT/30000_knn_votes.npy" --actual "$VOTES"
```

For private EC2 hosts, copy `manifest.txt` and **only** `worker-NNNN/` to each
worker's shard root. The coordinator needs only the manifest and query file.
Bind workers to their private addresses and list endpoints in shard-ID order.
Set identical `--max-batch`, `--max-payload` and `--max-frame` on both sides;
defaults are 4096 queries, 64 MiB and 32 MiB. Socket read/write timeouts and
coordinator connect timeout default to 30000 ms (`--*-timeout-ms`, see
`flow_distributed --help`). TCP is unauthenticated and intended for an
isolated private network. No S3 calls occur during a run.

One persistent connection per worker carries a versioned 40-byte header
and bounded payload. Each batch sends one request per worker concurrently.
Application batch size is independent of the packed scan's 32-query blocks;
bitmap accumulation works query by query. The coordinator checks each READY's
identity, file hashes, limits and manifest, then validates the epoch, shard,
batch ID, query count and frame schema before reduction. A merges finalized
TOP1 summaries including class counts at the retained boundary. B/C/D add
the decoded HST1 cells before extracting the requested grid. Output is
little-endian int64 `[config, query, class]`. A failed connection, missing
completion, malformed frame or failed final shutdown acknowledgement prevents
publication. Workers exit after shutdown; start fresh workers for another run.

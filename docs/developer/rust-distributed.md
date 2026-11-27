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

All four workers use internal blocks of at most 32 queries, appending their
per-query encodings to one TOP1 or HST1 batch frame. The coordinator rejects
an application batch if the worst-case decoded keys/overflow or histogram
cells for a shard exceed `--max-payload`; use a smaller `--batch-size` in
that case. Only one batch is in flight. Stage writes reference/label rows in
chunks; the permutation itself occupies memory proportional to the number of
positions. For a population with no labels the stage uses one empty class;
otherwise global class IDs are `0..=max(source_labels)`.

### Local verification

From the repo root, with Rust/Cargo and the project's Python dependencies
(including `numpy` and `psutil`) installed:

```sh
cargo test --locked --manifest-path rust/flow_index/Cargo.toml
cargo test --locked --release --manifest-path rust/flow_index/Cargo.toml
cargo build --locked --release --manifest-path rust/flow_index/Cargo.toml
python3 -m unittest discover -s tests -p test_rust_distributed.py
python3 -m unittest discover -s tests
python3 drift_detection/test_drift_psi.py
```

The socket tests start separate OS processes, using ephemeral loopback ports.
They compare the global vote tensor to direct Python feature comparisons;
for local B/C/D cells they form the expected HST1 frame in Python and compare
bytes. They exercise 0/1/63/64/65/129/1025 source rows, replicated positions,
1/2/4 and tiny 8-worker runs, missing classes, ties, all-missing and unseen
features, negative and wide radii, batches of 35 plus a tail, and empty
queries. Fault cases include a malformed length, wrong identity, stale or
duplicate completion, disconnect and timeout after a successful first batch.
Tests also reject a changed worker file and invalid request dimensions/IDs.

For the real development anchor, set `WORKLOAD` to the approved extended
workload directory with `workload.npz`, `workload.json` and `verified.json`.
Use an existing native stage or make a fresh one with the original oracle:

```sh
python3 -m experiments.rust_native_stage "$WORKLOAD" "$INPUT" --sizes 30000 --knn-queries 2000
python3 -m experiments.rust_distributed_check "$WORKLOAD" "$INPUT" "$WORK/certified"
```

The check verifies the workload and verification-file hashes against the
archived certificate, compares the four staged inputs to the approved source,
and checks the Python oracle digest before launching any retrieval runs. It
uses the existing 4.50 GiB admission check before staging or running each
certified cell. The 30K reference is 27K benign and 3K adware positions;
only reference labels enter the votes. The 2,000 queries retain their archived
order. No query evaluation labels or final-test inputs are required.

`--metrics-out` writes successful-run measurements as `key value` text.
`request_bytes` / `response_bytes` count application QUERY / SUMMARY bytes
over all links, including the 40-byte headers, `.npy` header, inner frame and
metrics. They exclude TCP/IP and startup/shutdown traffic. `serialize_ns` is
coordinator batch preparation, `deserialize_ns` includes summed link payload
unpacking and inner-frame decoding, and `reduce_ns` covers merge, extraction
and placement into the final output. Worker compute and inner-frame encode
times are sums across workers; construction times are per worker. End-to-end
time is wall time from first batch preparation through final vote placement,
excluding startup, shutdown and file publication. Overlapping worker times
must not be added to that wall time.

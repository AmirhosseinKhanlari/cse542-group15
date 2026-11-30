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

All four backends use internal blocks of at most 32 queries, appending their
per-query encodings to one TOP1 or HST1 batch frame. The coordinator rejects
an application batch if the worst-case decoded keys/overflow or histogram
cells for a shard exceed `--max-payload`; use a smaller `--batch-size` in
that case. Only one batch is in flight. Stage writes reference/label rows in
chunks; the permutation itself occupies memory proportional to the number of
positions. For a population with no labels the stage uses one empty class;
otherwise global class IDs are `0..=max(source_labels)`.

### Local verification

The `Mt` / `mantis-bitmap` backend builds a temporary Plain/Tokens file per physical shard; workers and
`direct` accept `--mantis-mode heap|mmap` (default heap). It transmits the same k-stop HST1 summaries as Ck.
For an HST1 `coordinate` run, add `--cells-out NEW.npy` to export int64 `[query,class,distance]`; under k-stop
only the prefix through each requested global cutoff is guaranteed complete. Use `(1,features)` for global
d1 and nearest ties. See the [ownership and reduction proof](../../experiments/aws-mantis-integration/ARCHITECTURE.md)
and the [A/B runbook](../../experiments/aws-mantis-integration/IMPLEMENTATION-PLAN.md).

From the repo root, with Rust/Cargo and the project's Python dependencies
(including `numpy` and `psutil`) installed:

```sh
cargo test --locked --manifest-path rust/flow_index/Cargo.toml
cargo test --locked --release --manifest-path rust/flow_index/Cargo.toml
cargo build --locked --release --manifest-path rust/flow_index/Cargo.toml
python3 -m unittest discover -s tests -p test_rust_distributed.py
python3 -m unittest discover -s tests -p test_rust_distributed_mantis.py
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
Tests also reject a changed worker file, malformed query payloads and invalid request IDs.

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
Direct mode also accepts `--batch-size` and `--metrics-out`. `batch_ns` lists
individual application batch durations in order; `worker.N.index_bytes` is
the logical index size, not RSS. Direct `ready_ns` includes load and build.

`scripts/benchmark_rust_distributed.sh prepare --workload WORKLOAD --out PACKAGE
--population 240000` generates physical 1/2/4-worker assignments and an
independent multiplicity-aware oracle. `bench --input PACKAGE --out NEW` runs
three sequential rotations (W=0 means direct on the same shuffled W=1
reference). `summary --out NEW.csv RUN...` aggregates verified trials.
`verify WORKLOAD NATIVE_STAGE NEW` runs the original 16-control parity check.
`audit --input PACKAGE --workload WORKLOAD` independently checks every stored
position ID, feature row, label, count vector and ordered query for W=1/2/4
against the certified unshuffled source, using bounded row blocks.
Use `bench --help` for batch size, custom configurations, remote endpoints,
profiling or smaller matrices.
For `prepare` and `bench`, `$OUTPUT` supplies the default new destination
when run through a job collector; an explicit `--out` takes precedence.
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

### Verified local result (2026-11-26)

Implementation `c7d9eec`, rustc 1.100.0, portable release build on
`aarch64-apple-darwin`. The four direct controls and every A/B/C/D ×
1/2/4-worker run matched **all 24,000 signed 64-bit vote cells** (six
configurations × 2,000 queries × two classes). Raw vote-array SHA-256:
`123abeed3c540ea96465f67b0c1a7ee61d0e4d6690c877e870960480f71c3b81`.
The expected hash is the one previously archived in
[`stage.json`](../../results/rust_eval_stage_20261126_a1/stage.json). The
existing staged reference (`int16`), labels (`uint8`), counts (`int64`) and
queries (`int16`) were compared to the approved workload before reuse.

One observed four-worker loopback run (10 batches of 200, seed 542):

| Arm | QUERY bytes, all links | SUMMARY bytes, all links |
| --- | ---: | ---: |
| A / TOP1 | 922,880 | 7,257,997 |
| B / HST1 | 922,880 | 1,856,028 |
| C / HST1 | 922,880 | 1,856,027 |
| D / HST1 | 922,880 | 1,856,027 |

The variable-length timing text outside the inner frame can make total
response sizes differ even when HST1 bytes agree. These are application byte
counts for this run; no network speedup or cost conclusion was tested.

Rust: 39 tests passed in each of debug and release. Python discovery: 331
tests, 10 skipped, no failures. Teammate PSI: 20/20. An initial attempt to
restage the workload and two initial Python regression cases were refused by
the host memory guard. The successful run used the verified native stage and
the unchanged admission threshold. Per-run manifests, vote files, byte counts,
timings and worker logs are in the local (Git-ignored) directory
`results/dist-check-b3Ui3O2s/cert-final/`; the commands above regenerate them
under a fresh path. The following review and [performance study](../experiment-results/rust-distributed-local.md)
extend that original integration check. The physical EC2 pilot remains outstanding.

## Final implementation review

Reviewed the five commits from `34b3009` through `6450d02`, the current
code, and the independent socket tests. The coordinator's membership check
regenerates **position IDs** in O(N) memory; it neither opens shard matrices
nor builds a reference index. Workers hash the same file bytes they parse,
check shapes/class populations, then drop decoded build inputs. TOP1's merge
replays retained keys, finalizes the new boundary, and carries another shard's
overflow only if its boundary survives. HST1 checks the advertised schema
and population before adding cells with checked arithmetic. Negative radii
return zeros; unseen nonnegative bins mismatch, and a query with no valid bins
returns zeros. No change to the algorithms was needed.

`110fc2b` removed a per-link copy of the entire request, made metrics/port
creation exclusive, avoided a possible temporary-vote filename collision, and
added actual batch wall times, worker index bytes and matched direct batching.
One connection and one outstanding application batch per worker are maintained
through shutdown. Read/write timeouts are socket I/O timeouts, **not** a
whole-run deadline. Unconnected workers can still be waiting in `accept`
when another host fails: supervise the entire epoch. A READY check must not
probe the service by opening a second TCP connection.

## Physical AWS handoff (commands prepared, not deployed)

A separate local Docker smoke check built the locked release binary offline
with Rust 1.100.0 for `aarch64-unknown-linux-gnu` and ran all four arms
against the restored 30K S3 package. Each four-worker Linux loopback run
matched the 24,000-cell oracle. The container had no external network.
This checks Linux build and socket compatibility, not performance on EC2,
remote launch, security groups, cgroup calibration, S3 role or teardown.

The [performance report](../experiment-results/rust-distributed-local.md)
includes the verified results archive. In the local
`results/review-20261127a/`, `summary.csv`, `audit.log`,
`final-{debug,release,regression,psi,cert}.log`, `linux-smoke.log`,
`{input,results}-upload.log` and `{input,results}-verified.log` identify
the run and its readback. Final regression: 39 Rust tests each in debug and
release, 332 Python tests run (10 skipped), 20/20 PSI and 16/16 certified
controls. All nine physical layouts passed the source audit. An earlier
regression exposed a missing `$OUTPUT` fallback in the benchmark job; the
wrapper now uses the collection path. Spark PSI was not changed.

The measured code is `c354258ccd2d327aa4b3a9b986920177961d8722`
(native changes end at `110fc2b`). Use the later handoff revision on the
same branch for the Linux worker and upload wrappers. Build once per target on
a matching **64-bit Linux** system; never copy the measured macOS executable.
The native crate is dependency-free. The Python driver needs Python ≥3.11,
NumPy, pandas and psutil and the repo's import dependencies. For example:

```bash
git clone -b experiment/aws-rust-integration https://github.com/AmirhosseinKhanlari/cse542-group15.git
cd cse542-group15
git switch --detach 20578ef86a3d1adf4aeeadb42c7d47eef90e148d
git rev-parse HEAD
rustup toolchain install 1.100.0 --profile minimal
cargo +1.100.0 build --locked --release --manifest-path rust/flow_index/Cargo.toml --bin flow_distributed
sha256sum rust/flow_index/target/release/flow_distributed
python3 -m venv .venv
source .venv/bin/activate
uv sync --frozen      # psutil is a core dependency
```

Copy the identical Linux binary or build/check it on each host. Record AMI,
architecture, CPU/affinity, compiler, commit, binary hash, instance IDs and
limits. No `target-cpu=native` flag was used locally. In the following master
commands `R` is a **new** run directory, on mounted storage with space for all
partitions; use the scoped instance role or named workstation profile `cse542`.

```bash
set -euo pipefail
R=$PWD/dist-$(date -u +%Y%m%dT%H%M%SZ)
mkdir "$R" "$R/download" "$R/input" "$R/trials"
PREFIX=s3://cse542-g15/inputs/rust-distributed/20261127-c354258-seed542-v1
aws s3 cp "$PREFIX/ARCHIVE.sha256" "$R/download/ARCHIVE.sha256"
aws s3 cp "$PREFIX/inputs.tar.gz" "$R/download/inputs.tar.gz"
( cd "$R/download"; sha256sum -c ARCHIVE.sha256 )
echo "a05c3ff3b6acf2194026f927598ad03033652441906ffeffa3b19901dd5da78d  $R/download/inputs.tar.gz" | sha256sum -c -
tar xzf "$R/download/inputs.tar.gz" -C "$R/input"
( cd "$R/input"; sha256sum -c SHA256SUMS )
P=$R/input
```

There are 37 payload files plus the inner checksum list. `package.json`
records feature names in archived bin order, counts, classes, seed and
provenance. The base `workload.npz`, metadata and verification JSON already
in `s3://cse542-g15/inputs/retrieval/flow_retrieval_workload_extended_20261125/`
were downloaded and compared byte-for-byte with the local source. There are
no indexes or executables in the new package. To generate synthetic partitions:

```bash
aws s3 cp s3://cse542-g15/inputs/retrieval/flow_retrieval_workload_extended_20261125/ "$R/upstream/" --recursive
scripts/benchmark_rust_distributed.sh audit --workload "$R/upstream" --input "$R/input"
scripts/benchmark_rust_distributed.sh prepare --workload "$R/upstream" --population 240000 \
  --base-cells "$R/input/base-cells.npy" --cells-sha256 "$(sha256sum "$R/input/base-cells.npy" | cut -d' ' -f1)" \
  --out "$R/input240"
# Set P=$R/input240 for that population. For 960K use 960000 and a new output.
```

**Private worker assignment.** For W=4, set the following arrays to the
SSH destinations and private addresses in exactly shard-ID order. Repeat with
W=1/2 for those baselines. Each worker gets one directory; the archive stays
on the staging host. The examples assume SSH access approved by the owner,
the checkout at `~/cse542-group15` on workers, and bash on the master:

```bash
W=4; ARM=B; PORT=7400
HOST=(ubuntu@worker0 ubuntu@worker1 ubuntu@worker2 ubuntu@worker3)
IP=(10.0.0.10 10.0.0.11 10.0.0.12 10.0.0.13)  # replace examples
EPOCH=rust-$(date -u +%Y%m%dT%H%M%SZ)-w$W-$ARM
LINK=(); JOB=()
for ((i=0;i<W;i++)); do
  shard=$(printf 'worker-%04d' "$i")
  ssh "${HOST[i]}" "mkdir '$EPOCH'"
  scp -r "$P/w$W/manifest.txt" "$P/w$W/$shard" "${HOST[i]}:$EPOCH/"
  ssh "${HOST[i]}" "cd cse542-group15 && source .venv/bin/activate && \
    scripts/aws_rust_distributed_worker.sh ~/$EPOCH $i $ARM ${IP[i]}:$PORT ~/$EPOCH/port \
    >~/$EPOCH/worker.log 2>&1" &
  JOB+=("$!"); LINK+=("${IP[i]}:$PORT")
done
for ((i=0;i<W;i++)); do
  ssh "${HOST[i]}" "timeout 120 bash -c 'until test -s ~/$EPOCH/port; do sleep 1; done'"
done
ENDPOINTS=$(IFS=,; echo "${LINK[*]}")
T=$R/trials/$EPOCH
scripts/benchmark_rust_distributed.sh bench --input "$P" --out "$T" \
  --arms "$ARM" --workers "$W" --endpoints "$ENDPOINTS" --grids grid --batch 200 --reps 1
for ((i=0;i<W;i++)); do
  wait "${JOB[i]}"
  scp "${HOST[i]}:$EPOCH/worker.log" "$T/r0-$ARM-w$W-grid/worker-$i.log"
done
```

Allow TCP 7400 **only from the coordinator on the private network**. Replace
the example addresses; do not change security groups without owner approval.
Workers publish port files after load/build; the coordinator checks READY on
the same connection used for queries. One epoch consumes the workers, so
start fresh processes for each arm/repetition. For direct and remote-1 use the
same binary with `--workers 0` (omit endpoints) and `--workers 1`,
respectively. Verify every output against the selected multiplicity-aware
oracle. For result inventory, dry run, publish and download verification:

```bash
scripts/benchmark_rust_distributed.sh summary --out "$R/trials/summary.csv" "$R"/trials/*/
S=scripts/upload_rust_artifacts.py
V=ec2-$(date -u +%Y%m%dT%H%M%SZ)-$(git rev-parse --short HEAD)
"$S" package ec2-results --source "$R/trials" --out "$R/shipment"
"$S" publish ec2-results --out "$R/shipment" --version "$V" --profile -
# Only after inventory review and write authorization:
"$S" publish ec2-results --out "$R/shipment" --version "$V" --profile - --apply
```

The script uses successful S3 list responses, conditional PUT, SHA-256
checksums, GET/readback and a completion marker written last. A failed or
partial version must be retained/diagnosed; choose a new version, never
overwrite a shared prefix. The local archive uses `results` instead of
`ec2-results`. Collect failure logs, exits, effective limits, billing/TTL
and teardown records separately; never upload secrets or raw flow data.

**Still required on AWS:** get owner approval for exact hosts, private
ingress, role, spend and TTL. The stock Spark autorun and 7077 watchdog are
not a native bootstrap. Arrange approved per-host staging, external worker
supervision/heartbeat and independent shutdown timers without disrupting
Spark PSI. Keep ≥4.5 GiB available and the 4 GiB reserve on *each* host.
On failure reject the entire epoch, capture logs including workers still
waiting for a connection, and stop its supervised processes. At completion
verify uploaded artifacts, terminate only the exact approved tagged instances,
and check volumes and addresses against the owner's teardown ledger.

Use the [revised plan](aws-rust-integration-revised.md) for the six open
measurements: Linux single-node anchor; calibrated cgroup v2 memory frontier
including load/build/service and swap readback; physical 1/2/4-worker
strong scaling; actual TOP1/HST1 communication; packed vs bitmap/color
computation; and matched offered load, tail bounds, verified throughput and
full infrastructure cost. No local timing substitutes for those gates.

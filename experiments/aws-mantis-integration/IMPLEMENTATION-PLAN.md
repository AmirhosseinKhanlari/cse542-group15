# Implementation status and deployment runbook

Mt, direct and TCP modes, `--mantis-mode heap|mmap`, and HST1 `coordinate --cells-out` are implemented.
No wire or manifest change. See [verification](VERIFICATION.md) for local gates. This runbook is for the
owner **after** approval. It uses two otherwise equivalent standalone hosts, not the Spark master/worker jobs.

### 1. Owner sign-off and allocation

Record approval for the new similarity workload, account/region, exact two instance IDs or new allocation,
instance role and existing private access, AMI ID, allowed input/output locations, retention, maximum spend,
expiry and teardown owner. Verify the dataset licence/transfer permission. Do not use the existing
`aws_spark_cluster.sh up` for this pair: it can create/authorize a security group, runs different master
and worker bootstraps, and selects the native bootstrap only for `aws_rust_bench.sh`. Its `down` targets
by cluster tag rather than the two allocated IDs. No additional IAM or ingress is needed for loopback.

Owner provisions/assigns two `m7i-flex.large` hosts in one us-east-2 AZ, same pinned Ubuntu 24.04 amd64 AMI,
30 GiB gp3 each, 3,000 IOPS / 125 MiB/s, same encryption, filesystem and mount; no extra provisioned IOPS.
Save `describe-instances` for the two IDs and `describe-volumes` for their volume IDs in the private run
ledger. Check types, AMI, AZ, disk settings, CPU credits/baseline conditions where relevant, and
delete-on-termination. Arm an independent owner-managed two-hour termination timer on **these new IDs**
before running. If no such control or private access exists, stop at preparation.

| Actor | Permissions / authorization needed |
| --- | --- |
| Verification operator | `sts:GetCallerIdentity`; read-only EC2 inventory (`DescribeInstances`, `DescribeInstanceTypes`, `DescribeImages`, `DescribeVolumes`, `DescribeSubnets`, `DescribeSecurityGroups`) to confirm the assigned resources. No IAM changes |
| Provisioning/teardown owner only | Separate permission to `RunInstances` using the specified AMI, subnet, existing SG and volume settings; scoped `CreateTags` and `TerminateInstances` for this run. `iam:PassRole` **only** if attaching an already approved instance profile. Use existing expiry automation; do not create IAM roles, keys or ingress rules |
| Host operator | Existing private SSH or approved SSM session access, package read, result write, build/execute permission, IMDSv2 identity-document read. After staging the benchmark needs no AWS credentials |
| Data/results custodian | Explicit approval for both transfers and retention. If using S3 instead of private copy: `ListBucket` scoped by prefix, `GetObject` on the exact inputs, `PutObject` on a new authorized output prefix, applicable existing KMS access only for encrypted objects. No delete or public ACL needed to run |

### 2. Stage the workload once at its source

Use the integration checkout and the project's Python environment (Python 3.12, NumPy 1.26.4, psutil 7.2.2).
`FOLD` is the original preparation directory, not the PSI worktree. Read source files in place; choose new
package directories on private storage. Set `PARENT` to an existing scratch directory with sufficient space.

```bash
set -eu
export PYTHONPATH=$PWD
D=experiments/aws-mantis-integration
cargo +1.100.0 build --release --locked --manifest-path rust/flow_index/Cargo.toml --bin flow_distributed
for fs in B A; do
    python3 "$D/freeze.py" "$FOLD" "$PARENT/pkg-$fs" --features "$fs" --queries 1024
done
```

Save each printed package SHA-256 in the separate trusted ledger. `stage/manifest.txt` is the input
inventory for each host; the independent full-distance oracle is `oracle.npy`. Package generation must
finish successfully (`package.json` is written last). Only these derived packages, not the prepared source
archive or local evaluator, need be delivered. Do not substitute an unverified S3 package.

### 3. Deploy identical code, binary and packages

After explicit transfer approval, use the owner's private transport for the same reviewed Git commit (e.g.
a local `git bundle create` of this branch, clone to **new** checkouts on the allocated machines). No push or
merge is required. On a matching x86 Linux builder, from that clean checkout:

```bash
export RUSTFLAGS="-C target-cpu=x86-64-v3"
cargo +1.100.0 build --release --locked --manifest-path rust/flow_index/Cargo.toml --bin flow_distributed
BIN=rust/flow_index/target/release/flow_distributed
{ git rev-parse HEAD; rustc +1.100.0 -vV; echo "$RUSTFLAGS"; sha256sum "$BIN"; } > "$PARENT/build.txt"
```

Deliver **that one executable** and build record to both hosts. Both use a clean checkout, Linux GNU
`/usr/bin/time`, `taskset`, `curl`, Python 3.12 and the pinned NumPy/psutil above. For example, given
authorized SSH aliases `machine-a`, `machine-b`, and an owner-created **new private** `$REMOTE` on each,
`scp -r "$PARENT/pkg-A" "$PARENT/pkg-B" "$BIN" "$PARENT/build.txt" "$host:$REMOTE/"` stages the two
packages and executable from the transfer host (which must hold the Linux binary). Mt needs write access
in its shard directory for temporary index construction. Keep all staged arrays immutable during an epoch.
Do not copy macOS binaries. Verify the executable SHA on both against the ledger. On each host ensure
at least 4.5 GiB available and ample disk; the runner checks memory admission on each epoch.

For a Linux **local rehearsal** only, use a matching local binary, a frozen package, and two new empty
directories. From the repository root, `bash "$D/matrix.sh" A "$PKG" "$LOCK" "$EXE_SHA" "$OUT_A"` and
the same command with `B ... "$OUT_B"` exercise both measurement roles without IMDS. Run
`python3 "$D/compare.py" --local-rehearsal "$OUT_A" "$OUT_B"`. Never pass that switch when admitting EC2 results.

### 4. Native Docker build, two-host gate and run

Scripts are separated by execution environment:

- `scripts/local/mantis-aws-orchestrate.sh` provides AWS preflight, dry-run and exact-ID cleanup. Its `--launch` intentionally fails closed until an external watchdog and the complete concurrent build/transfer/benchmark/S3 collection workflow are wired and validated.
- `scripts/ec2/common/run-mantis-ab.sh --single C|Ck|Mt ...` selects one currently implemented backend; `--ab-role A|B ...` selects the two-host C/Ck versus Mt arm lists from configuration. `Mr` is explicitly reserved and rejected (RRR is not implemented).
- `configs/mantis-aws-ab.yaml` holds supported selectors and reserved future worker counts; the current `epoch.py` benchmark harness only admits one worker. Multi-worker execution needs a separate harness extension before it is runnable.
- `scripts/ec2/common/prepare-host.sh` is identical on both hosts: Ubuntu/Docker architecture and expiry checks.
- `scripts/ec2/build/build-and-verify.sh` runs once on the native EC2 build host (B); it builds, saves and prints `linux/amd64` plus executable SHA-256 evidence.
- `scripts/ec2/common/run-mantis-ab.sh --single C|Ck|Mt ...` selects one implemented backend; `--ab-role A|B ...` selects the two-host backend lists through `configs/mantis-aws-ab.yaml`. It verifies the frozen FS-A/FS-B package pins before launching a worker and does not duplicate source trees.
- `configs/mantis-aws-ab.yaml` is the backend and measurement inventory. `Mr` is listed as future-only; it is not accepted by the CLI and no RRR implementation is present.

Before benchmark startup all of these must pass:

1. Both EC2 shells report Linux and `uname -m == x86_64`; Docker reports `Architecture == x86_64`.
2. The Docker image reports `linux/amd64`; `file` and `readelf` report ELF 64-bit x86-64 for `flow_distributed`.
3. The Docker tar, executable and source commit hashes match the manifest.
4. Host A loads the same image ID and executable SHA-256 as host B.
5. The private S3 checksum readback matches the image archive SHA-256.
6. Both guest timers are active and `DisableApiTermination=false`; exact instance IDs are tagged and no extra host was launched.

Any failure exits before a worker or coordinator starts. Build once on B, transfer the saved image only by private S3, load it on A, and verify both host and image metadata. Ck-vs-Mt is the primary comparison; C-vs-Mt is reported separately. **Current status:** the per-host selector and build gates exist, but no end-to-end command yet starts the two role scripts concurrently, transfers the image through S3, collects/uploads the complete run, or starts an independent external termination watchdog. The local `--launch` therefore refuses to create resources. Do not manually launch until those gates are implemented and tested.

Backend selection examples after transfer/setup:

```bash
# One retrieval arm on one host (feature set A, default k/batch matrix):
scripts/ec2/common/run-mantis-ab.sh --single Ck "$IMAGE_ID" "$PAYLOAD" "$OUT"
scripts/ec2/common/run-mantis-ab.sh --single Mt "$IMAGE_ID" "$PAYLOAD" "$OUT"
# Initial two-host roles; launch both SSH commands concurrently from the local orchestrator:
scripts/ec2/common/run-mantis-ab.sh --ab-role A "$IMAGE_ID" "$PAYLOAD" "$OUT_A"
scripts/ec2/common/run-mantis-ab.sh --ab-role B "$IMAGE_ID" "$PAYLOAD" "$OUT_B"
```

The `future_worker_counts` field records the proposed 2/4-worker follow-up; the existing `epoch.py` runner is
single-worker only. Do not select W>1 until a coordinator/worker multi-host runner is implemented and separately
verified. `Mr` is documented only, not a selectable backend.

### 5. Run and collect

From the checkout on **each** assigned host, activate the environment, set `ROLE=A` or `ROLE=B` according to
assignment, `REMOTE` to its local absolute staging path, `EXE_SHA` to the pinned Linux executable digest,
`LOCK_A` / `LOCK_B` to the trusted package hashes. Use new result paths per attempt:

```bash
export FLOW_DISTRIBUTED_BIN="$REMOTE/flow_distributed"
D=experiments/aws-mantis-integration
bash "$D/host.sh" "$ROLE" "$REMOTE/pkg-B" "$LOCK_B" "$EXE_SHA" "$REMOTE/results-B"
bash "$D/host.sh" "$ROLE" "$REMOTE/pkg-A" "$LOCK_A" "$EXE_SHA" "$REMOTE/results-A"
```

`host.sh` records instance identity via IMDSv2 (no instance credentials requested), CPU, storage, kernel and
affinity. It starts `epoch.py` per repetition. Each epoch hashes its inputs, launches a fresh worker, waits
for its port **file** (do not probe TCP), launches the coordinator, checks orderly shutdown, then verifies
the complete query result outside timing. Individual build/serve deadlines bound processes, not EC2 billing.
The collector keeps timing/usage files, logs and successful hashes; temporary votes/cells are removed.
Retain stderr and the whole failed epoch on an error; never treat a directory without `verified.json` as
an observation. A single-host mmap diagnostic uses `epoch.py ... --arm Mt --mode mmap --k 1 --batch 200`
with the four positional arguments shown by `--help`.

After approved collection, on the review machine:

```bash
mkdir "$COLLECTION" "$COLLECTION/a" "$COLLECTION/b"
scp -r "machine-a:$REMOTE/results-*" "$COLLECTION/a/"
scp -r "machine-b:$REMOTE/results-*" "$COLLECTION/b/"
for fs in A B; do
    python3 experiments/aws-mantis-integration/compare.py \
        "$COLLECTION/a/results-$fs" "$COLLECTION/b/results-$fs"
done
```

Retain the pin/build records, both machines' raw records and storage ledger. Verify checksums of collected
files before removing private staging. Keep result collection private (instance identity documents contain
account metadata). Publish only reviewed aggregates if separately authorized.

### 5. Shutdown and cleanup

Normal protocol shutdown reaps workers; interruption terminates the epoch's process groups. A hard kill
can leave a scratch directory. On failure preserve logs and inspect only the known epoch/shard paths;
use new paths for retries. After collection, the owner checks the two **approved IDs** and their tags,
terminates only those IDs under the signed teardown plan, waits for terminated state and checks attached
volumes, public addresses, retained S3 objects, timers and actual cost. Stopping compute alone leaves
storage billed. No local script calls EC2, removes S3 objects or powers off an instance.

### Later scaling

With separate approval, build once as above; freeze W=1/2/4 packages. For each epoch place its manifest
and only `worker-NNNN/` on each assigned worker. Use the existing
[`aws_rust_distributed_worker.sh`](../../scripts/aws_rust_distributed_worker.sh) with `Mt`, a private address
and fresh port file (default heap); the required binary path is `rust/flow_index/target/release/flow_distributed`.
Follow the [SSH launch and cleanup procedure](../../docs/developer/rust-distributed.md#physical-aws-handoff-commands-prepared-not-deployed)
for the process lifecycle, **not** its different 30K workload/benchmark driver. The one coordinator command is:

```bash
"$BIN" coordinate --manifest "$PKG/stage/manifest.txt" --queries "$PKG/stage/queries.npy" \
  --endpoints "$ENDPOINTS" --backend Mt --configs "$K:$F" --batch-size "$BATCH" \
  --out "$EPOCH/votes.npy" --cells-out "$EPOCH/cells.npy" --metrics-out "$EPOCH/metrics.txt"
PYTHONPATH="$PWD:experiments/aws-mantis-integration" python3 - "$PKG" "$EPOCH" "$K" <<'PY'
from pathlib import Path
import sys, numpy as np
from epoch import verify
pkg, epoch, k = sys.argv[1:]
verify(Path(epoch), np.load(Path(pkg)/'oracle.npy'), int(k), full=False)
PY
```

Set `ENDPOINTS` in shard-ID order, `F` from that manifest, and use the same k and batch matrix. Wrap each
worker and coordinator with GNU time; record metrics and individual usage logs after successful shutdown.
This remote placement has not been executed for Mt.

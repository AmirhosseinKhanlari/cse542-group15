# Final verification — 2026-11-28

**Decision: exact on the local acceptance workloads; ready for a teammate-reviewed two-host run.**
No instance was launched, existing resource terminated, dataset uploaded, IAM or security group modified.
The EC2 comparison and the later multi-host scaling run have no measurements yet.

## Tests executed

| Check | Result |
| --- | --- |
| Pending `tests.test_rust_distributed_mantis.MantisDistributedTest`, before further changes | All 4 passed. System Python lacked NumPy; executed with the project Python 3.12 environment |
| `cargo build --release --locked` and `cargo test --release --locked --manifest-path rust/flow_index/Cargo.toml` | macOS arm64, rustc 1.100.0: **63 passed**, including all four `mantis_distributed` tests. Release binary also built on arm64 Linux |
| `python3 -m unittest discover -s tests -p 'test_rust_distributed*.py'` after extending top-10 verification | **11 passed** on both macOS and Linux: Mt and earlier distributed/socket/benchmark regressions. Includes startup hashes, malformed messages, timeouts, interrupted batches, and shutdown |
| `python3 -m unittest discover -s tests` | Final Linux run: **364 run, 21 skipped, 0 failures/errors**. On macOS, two unrelated retrieval-scaling tests were refused by the 4.5 GiB admission guard. Both passed on Linux with the guard unchanged. The Linux rerun included the project dependencies and Git for the repository-lock tests |
| `python3 drift_detection/test_drift_psi.py` | **20/20 passed** |

Rust checks include 1/2/3/4/8 disjoint shards, a wholly empty population, shards crossing the 64,512-row
chunk boundary, multiple classes, missing/OOV queries, duplicate rows and ties. Loopback checks use real
processes, 1/2/4/8 workers, partial final batches, heap and mmap. The four-worker heap and mmap tensors
both equal Ck; direct feature comparisons verify d1, its tie count, **all ten sorted distances** and each
class count through the entire tied tenth-distance level. Direct Mt heap/mmap votes match the Python
oracle. No normal-exit Mt scratch remains in the checked paths. The change also reserves scratch directories
exclusively before construction.

## Linux A/B rehearsal with real history

Used a network-isolated arm64 Linux container, not two EC2 instances. Source: `prep_447k/fold0`, **447,000
distinct historical positions**, preserving duplicate values, FS-A (22 features) and FS-B (110). Source
`prepared.npz` SHA-256 `aa8d0941d99bfe2b9e548d29f87dbe75d961fc1643e76f199c2abaf2a68af485`.
No model fitting or recalibration. The independent NumPy oracle enumerated all distances for every checked query.

- First smoke: **12/12** C/Ck/Mt single-worker epochs passed (two feature sets, two k values, 64 ordered E queries).
- Full runner rehearsal: both measurement roles, 64 queries, k=1 and 10, batch=1 and 200, warm-up plus three
  repetitions. **96/96** verified (48 per feature set, including warm-ups). `compare.py --local-rehearsal`
  checked equal executable/package digests, all votes across C/Ck/Mt, and byte-identical Ck/Mt cell files.
  CPU/RSS, build/index, network, latency and throughput records were produced. This is instrumentation and
  correctness evidence; these short, shared-VM timings are not a performance comparison.
- **Deployment-size check:** froze the proposed **1,024 queries per feature set** and ran the full top-10 TCP
  workload (batch 200) with C, Ck and **mmap Mt**. **6/6 epochs passed**, including all counts at the kth
  boundary. Across those queries, derived d1 also matched the original saved fold scores **2,048/2,048**,
  and strict mean top-10 matched the saved FS-B score **1,024/1,024**. FS-A did not have archived top-10
  scores; its top-10 was checked against the independent histogram. No AWS AUROC or throughput is inferred.

| Fold-0 1,024-query package | `package.json` SHA-256 (trusted input pin) | Ck = Mt exported top-10 cells `.npy` SHA-256 |
| --- | --- | --- |
| FS-A | `09370bf398a4c1183d03cdaee0db7797752abfe29b5cb884c2c91415f5eeb6f3` | `5b1dc01c77dacd2f7edef6b875121a7e280bfaf1aa5e586d69cb2d4b13960918` |
| FS-B | `41e36bfcbb7aa782d281fcc2c38d2b3ee49484a78f4f1c44b54338e50760ea3d` | `6be7b6a7b0b61caad75c81267ca1b75b84e856deba6378d70336343a34aa0774` |

Local private artifacts: `results/aws-mantis-local-TY1vEwgM/` (Git-ignored). `aws-pkg-A/` and `aws-pkg-B/`
are the deployment-size packages; `full-*` holds their verified run records, and `rehearsal-<feature>-<machine>`
holds the measurement matrices. Regenerate in new directories with the [runbook](IMPLEMENTATION-PLAN.md).
Build a **new x86-64-v3 Linux executable** for both EC2 machines; the local arm64 binary is not deployable there.

## Authorization and remaining gates

Default STS identity lookup returned `NoCredentials`; `aws --profile cse542 sts get-caller-identity` succeeded.
Identity does not establish launch, data-transfer or teardown authority. No approval for this Mantis run was
identified under the teammate-owned WA workstream. The owner must approve the workload and transfers, both
hosts and their private access, budget and expiry; then verify matching EBS and CPU configuration. The [cost
estimate](COST-ESTIMATE.md) and [permission/cleanup runbook](IMPLEMENTATION-PLAN.md) apply. Validate on the
actual EC2 pair before drawing performance conclusions or authorizing remote 2/4-worker scaling.

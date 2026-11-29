# Verification record — 2026-11-28 to 2026-11-29

**Status:** local acceptance, native single-instance smoke and full AWS comparison passed. The first sections record the local acceptance work before AWS launch. The [full findings](FINDINGS.md) supersede that stage for single-instance performance; multi-host scaling remains unmeasured.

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

## Single-instance verification

The smoke profile uses the first 16 FS-A archived queries and oracle rows. A local x86-64-v3 Docker build passed ELF/toolchain/digest checks; all six epochs ran through the Linux AMD64 runner under emulation. Both historical 48-epoch pairs passed the legacy audit. See `tests/test_mantis_orchestration.py` for offline controller lifecycle and failure checks.

### AWS admission check (2026-11-29 UTC, `cse542`, `us-east-2`)

- Live: STS identity, bucket listing, byte-for-byte S3 round trip, and the guest publication function followed by checksum-verified collection of a **synthetic failed** run using controller credentials. Probe objects were removed. EC2 accepted the exact smoke `RunInstances --dry-run`; AMI architecture is `x86_64`, subnet AZ and type offering match, and the key, security group and EC2-trusted instance profile exist.
- IAM simulation with `aws:RequestedRegion=us-east-2`: guest role allowed S3 list/get/put on the benchmark bucket/object; controller allowed Scheduler create/get, Lambda get-configuration, pass-role and EC2 terminate. Simulation is not a live guest credential or end-to-end authorization test.
- Blocked: default Scheduler group exists, but there were no regional Lambda functions and no roles listing `scheduler.amazonaws.com` or `lambda.amazonaws.com` as trusted principals. Owner approval is required to install the reviewed versioned expiry function, its scoped execution role and a Scheduler invocation role. No IAM or compute changes made. Native bootstrap, expiry delivery, termination and EBS deletion await a live smoke. Docker builds the approved AMD64 executable ahead of launch; the guest executes it directly.

### Compatibility with the redesigned retrieval workload

For the subsequent authorized AWS smoke, see the [live result](#live-smoke-2026-11-29-utc) below.

The `refactor/pipeline-ablation` design at `f72cc59`, `docs/plans/pipeline-ablation-architecture.md` §11, requires exact query-valid categorical mismatch counts, uncensored nearest distance `(1,F)`, tie-inclusive cutoffs, a neutral class and an immutable reference. The 447K fold and HST1 runner exercise these semantics; nearest distance is the first occupied distance cell. FS-A/B use 22/110 features. `freeze.py` stages `H_bins`, zero labels and the `E_bins` prefix; the independent oracle verifies the cells. This makes the package suitable for **backend conformance and load testing**.

It is not a replay of a redesigned pipeline run. The redesigned S0/S1 100K manifests contain separate TRAIN/CAL/HOLD/STREAM roles, row identities, feature schema and label-release constraints. Their committed `crosscheck_m2_*.json` verifies 40K train rows against staged values with M2 bin edges and the S1 holdout-fold rule. It does not bind this 447K package's train/query identities, bin schema or stream order to those manifests. The package also lacks the proposed adapter's `contract_version` and `schema_id`. End-to-end selection requires freezing the intended TRAIN reference and timed STREAM query batches against the redesigned manifest, then checking its oracle subset and trace digest. No classification or adapter changes were made.

### Live smoke (2026-11-29 UTC)

`mantis-smoke-20261129T044213Z` ran detached in `us-east-2` from `f110f64b5c4553533f924c1fa3341a7b7f35b712` with executable SHA-256 `7f8b0b96ea282dbfd40bc83506d22496bdcc01f7a7745296be03f7e23859ef30`. Collection verified the terminal marker, manifest, launch pins and all six epochs (three warm-ups, three measured). The benchmark took 22.12 s; the benchmark cgroup peaked at 83,689,472 bytes. One measured rotation is insufficient for backend selection.

The reviewed Lambda version `mantis-smoke-20261129T044213Z-expiry:1` passed a non-destructive invocation before launch. Its execution role can terminate only instances matching the project, exact run ID and role tags. Scheduler confirmed an enabled one-shot `mantis-2f341f1dc98cfba1581259b21943d56a` with automatic deletion, targeting that version at 05:26 UTC. The guest enabled its own deadline timer, uploaded results and shut down before expiry. No forced termination was needed. At 04:45 UTC instance `i-0bb4fe252c9b3d186` was terminated, and volume `vol-08f642a73eaecaca8` was absent.

Evidence: `s3://cse542-g15/results/rust_aws/mantis-single/mantis-smoke-20261129T044213Z/` (`output/`, `logs/guest.log`, `controller/`). The run-specific roles are not authority for a second run. No full run was authorized.

### Subsequent full run

The separately authorized `mantis-full-20261129T045124Z` completed 96/96 verified epochs on native AMD64. The independent review reproduced both oracles from the frozen reference and all vote/cell digests. See [FINDINGS.md](FINDINGS.md) for the evidence, teardown, cost and conditional backend recommendations.

# Retrieval backend adapter (integration branch)

**Status (2026-11-29):**
- **Implemented:** `pipeline/kernel/retrieval_backends.py` implements the M2 `RetrievalBackend` contract for the five exact backends of `experiment/aws-mantis-bitmap-integration`.
- **Unchanged:** the coordinator, the registry and `pipeline/kernel/retrieval.py`.
- **Still refused:** every retrieval arm (B1k, B5, R0–R4). The kNN familiarity monitor (M6) does not exist, and `retrieval_calibration` has not run. Retrieval-triggered retraining is **not** enabled.

## Backends and transport

| Config name (`configs/retrieval/backends.yaml`) | Pipeline arm | Rust | Work per query |
|---|---|---|---|
| `none` | R0, and every non-retrieval arm | — | — |
| `packed` | R1p | E-A1 streamed 4-bit packed file (`packed-build` / `packed-query`) | **full** histogram: every row, every distance level |
| `bitmap_kstop` | R2 / R2o | Ck streamed construction (`ck-stream`), **rebuilt on every call** (Ck has no index file) | k-stop: levels through the tie-inclusive cutoff |
| `mantis_plain` | R3 | Mantis Plain/Tokens index file (`build` / `query --mode heap`) | k-stop |
| `mantis_rrr` | — | Mantis RRR/Tokens index file | k-stop, compressed decode |
| `rrr_classes` | R4 | Mantis RRR/class-grouped (one neutral class) | k-stop, compressed decode |
| `faiss_exact` | — | owned by the FAISS integration workstream; not provided here | — |

**Transport.**
- The transport is `cli`: one `mantis_bench` process per `query` call over `.npy` files, with the executable SHA-256 checked at `open`.
- Index files are built once at `open` (or adopted with `prebuilt_index`) and loaded by every call.
- The HST1 TCP worker is **not** a transport. It accepts one coordinator connection and exits after Shutdown, so a persistent multi-batch session would need a Python HST1 client or a multi-session worker. Neither exists. This also means Ck has no persistent online form here.
- R1 (exact unindexed scan in the same transport) has no CLI arm and stays unavailable.

## Semantics (checked, fail closed)

- Distance counts query-valid mismatching bins. A query bin of `-1` is skipped, and an unseen bin is a mismatch. Answers are tie-inclusive with one neutral class.
- `d1` is the first occupied level. The adapter adds a `(1, F)` configuration when only `d1` is requested.
- **All-missing queries are rejected by default.** Rust returns empty cells (`d1 = -1`), whereas the pipeline oracle `distance_histogram` puts every row at distance 0 (`d1 = 0`). `all_missing: empty` opts into the Rust convention explicitly.
- References must be complete and inside 1–15 bins per feature.
- An optional oracle check runs `verify_against_oracle` at `open`. Any mismatch closes the backend and raises.
- `stage_reference` bins the workload's REF rows with the workload schema edges (`drift_psi.bin_indices`), as the M3 monitor does.

## Two workloads; do not conflate

| | Familiarity fold-0 (`w40full-r1`, [shared repository](cesnet-shared.md)) | Pipeline workloads (`pipeline/workload`) |
|---|---|---|
| Reference | 447K–5M H-day flows, frozen fold-0 edges (22/110 features) | TRAIN ranks < REF rows of one manifest, that workload's edges |
| Labels | one neutral class; APP/CATEGORY in separate sidecars | released by the coordinator with delay |
| What exactness at 447K/5M shows | backend correctness and cost | **not** end-to-end pipeline effectiveness |

## Verified (`tests/test_retrieval_backends.py`; set `MANTIS_BENCH`)

| Test | What it checks |
|---|---|
| Configuration (no binary) | Disabled or `none` gives no backend. Unknown backend, transport (`hst1`) or contract version fails closed. `stage_reference` binning; missing REF values are rejected |
| Exactness, every backend | 70,000 duplicate-heavy rows spanning two 64,512-row chunks, 12 features with 2–10 bins, missing and out-of-vocabulary query values, configs (1,F), (10,F), (5,3). Passes `verify_against_oracle` with `distance_histogram`; repeated calls are identical; the internal (1,F) is added for d1 |
| Fail-closed behavior | Wrong binary digest, incomplete reference, a failed oracle check (backend closed, query refused), all-missing rejection and opt-in |
| Coordinator | A test-only d1 probe monitor queries `context.retrieval` on four batches. The unchanged `Coordinator` opens and closes each backend and records `describe()`. All five backends give the **same signal trace**, equal to the oracle d1 and k=10 votes |

Run: `MANTIS_BENCH=<path>/mantis_bench python -m unittest tests.test_retrieval_backends tests.test_retrieval_boundary` (16 tests, ~5 s).

Build `mantis_bench` from `experiment/aws-mantis-bitmap-integration`:
- **Native, local:** `cargo build --release --locked --manifest-path rust/flow_index/Cargo.toml --bin mantis_bench`.
- **Pinned linux/amd64:** `MANTIS_CONFIG=configs/mantis-aws-scalability.yaml bash scripts/ec2/build/build-and-verify.sh "$PWD" OUT`, which writes `OUT/build.json` with `executable_sha256`.

`python -m pipeline.bench matrix configs/bench/matrices/r-retrieval-backend-100k.yaml --dry-run` resolves R0, R1p, R2, R3 and R4 and records their refusals.

## To enable an R arm later (not done here)

1. Implement the M6 familiarity monitor. It should call `context.retrieval.query` and own its decisions.
2. Pass and record `retrieval_calibration` on HOLD-null.
3. Mark the arms implemented in `families.yaml`.
4. Construct the backend in the runner with `from_config(backends.yaml[arm_backends[arm]], ...)` and an oracle check on pre-registered queries.

The coordinator needs no change.

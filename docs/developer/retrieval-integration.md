# Retrieval backend integration boundary (for the backend workstream)

> **Integration branch update (2026-11-29):** adapters for packed, Ck, Mantis Plain and Mantis RRR now exist on `integration/retrieval-backends`; see [retrieval backend adapter](retrieval-backends.md). The arms below remain refused.

**Status (M2, 2026-11-28):**
- **Implemented:** the boundary only. That is the `retrieval` slot of the coordinator, the `RetrievalBackend` interface in `pipeline/kernel/retrieval.py`, and an exactness check.
- **Not implemented:** any backend. No retrieval algorithm was added or changed.
- **Refused:** arms that use retrieval (B1k, B5, R0–R4) stay registered but refused. B1k and B5 also depend on the pre-registered `retrieval_calibration` condition (status `not_run`).
- **Owner of backends:** the AWS / backend workstream (`experiment/aws-mantis-bitmap-integration`). This page states what the pipeline needs from a backend, without assuming that workstream's branches are merged.

## Where retrieval sits in the pipeline

```text
offline:  workload TRAIN ranks < REF rows ── bin with schema edges ──► backend.build(...) ──► index artifact (O5)
online:   coordinator.open(retrieval) ─► per batch: monitor bins the batch, calls retrieval.query(...) ─► signal
          coordinator.close(retrieval)
```

The **coordinator** owns only the lifecycle: open before the first batch, close after the last, and record `describe()` in the run record. A **monitor** (M3/M6: the kNN-familiarity signal) owns the query and decides what to do with the answer. The reference is **fixed** during a run (decision 6); refreshing it is a later sensitivity study.

## Interface the pipeline calls (Python side)

```python
class RetrievalBackend(Protocol):
    def describe(self) -> dict: ...                    # identity + build/load metadata (below)
    def open(self) -> None: ...                        # load the index (heap or mmap); start workers if any
    def query(self, request: RetrievalRequest) -> RetrievalResult: ...
    def close(self) -> None: ...                       # stop workers; release memory and file handles
```

A backend reached through a subprocess (CLI with `.npy` files) or TCP (the HST1 coordinator) gets a thin Python adapter. The pipeline treats every transport alike and reports the transport's time separately.

**`RetrievalRequest`:**

| Field | Type | Meaning |
| --- | --- | --- |
| `queries` | int8 `[n, F]`, C order | Bins from `drift_psi.bin_indices` with the workload's `schema.json` edges; `-1` = missing (skipped) |
| `configs` | list of `(k, r)` | `(1, F)` gives the uncensored nearest distance d1 |
| `want` | subset of `{'d1', 'cells', 'votes'}` | Requested outputs |

**`RetrievalResult`:**

| Field | Type | Meaning |
| --- | --- | --- |
| `d1` | int32 `[n]` | `-1` when no row is eligible |
| `cells` | int64 `[n, classes, F+1]` | Exact through each query's cutoff; optional |
| `votes` | int64 `[configs, n, classes]` | Tie-inclusive; optional |
| `meta` | dict | Per-call wall and CPU time, transport time, worker count |

## Semantics (must match; taken from the A/B architecture)

- Distance is the number of query-valid features whose categorical bins differ. A query bin of `-1` is skipped; an unseen bin is a mismatch.
- References are complete, with 1–15 bins per feature. CESNET FS-A and FS-B have 2–10.
- Results are tie-inclusive, with no neighbour IDs and no approximation.
- **One neutral class** (counts only) is the minimum the pipeline needs. Per-class columns are optional.
- Reference rows are the workload's TRAIN hash ranks `< REF rows` (`manifest.roles.TRAIN.subroles.REF`), in rank order, read through `HistoricalReference.reference()`. They are the same rows for every backend and every arm.

## Exactness gate (fail closed)

Before a run's online phase, the kernel checks a pre-registered subset of queries against the independent oracle `experiments.cesnet_tls22_knn_bench.distance_histogram`, using `pipeline.kernel.retrieval.verify_against_oracle`:
- cells through each query's cutoff must be equal;
- votes must be equal;
- d1 must equal the first occupied level.

Any mismatch aborts the run. A missing shard is an error, never a zero contribution. Because backends are exact, a backend swap must reproduce the run's prediction and signal trace digests. That equality is what the `retrieval_backend` family checks; quality metrics cannot differ between backends by construction.

## Metadata the backend must report (`describe()` and per call)

| Field | Content |
| --- | --- |
| Identity | backend name and letter (for example `Ck`, `Mt`, `Mr`), `contract_version` |
| Build | binary SHA-256, `RUSTFLAGS` / target CPU, compiler version |
| Index | file SHA-256 (deterministic), bytes (file and payload), mode (`heap` / `mmap`), worker count |
| Timings | build, load and query wall and CPU seconds |
| Memory | VmHWM, RssAnon / RssFile, cgroup peak and anon/file, major faults. A worker in another process must report its own: the coordinator's process measurements do not include it |

## Candidates and their status, as seen from this branch

| Candidate | Where it lives now | Usable by the pipeline today? |
| --- | --- | --- |
| Exact scan (oracle) | `experiments/cesnet_tls22_knn_bench.distance_histogram` (NumPy) | As the exactness oracle only; too slow online at 1M rows |
| Packed brute force (B) | `rust/flow_index` (main); streaming loader `packed_stream.rs` on `experiment/e-a1-fixed-memory` (`b2bdc4a`, **unmerged**) | Needs an adapter; the streaming packed loader is not on this branch |
| Conventional bitmap (C, Ck) | `rust/flow_index` `BitmapKnnIndex`, `flow_distributed` backends C/Ck (main) | Needs an adapter (subprocess or TCP) |
| Mantis plain bitmap (Mt) | `flow_distributed` backend Mt on `experiment/aws-mantis-bitmap-integration` (**unmerged**) | Waits for that branch |
| Mantis RRR (class-grouped, `rrr_classes`) | `mantis_bench` (main); local only, not in TCP workers | Needs an adapter; 30–140× slower queries than plain bitmaps (M4-M1, E-A1), so likely offline-analysis only |
| FAISS exact | `pipeline/faiss_knn.py` (optional dependency) | Not planned as an arm |

## Unresolved integration dependencies

1. **Transport:** a CLI over `.npy` files, the HST1 TCP coordinator, or both. The pipeline supports any; one must be chosen per comparison, because transport is a confound.
2. **d1 output:**
   - `mantis_bench` has an `appmax` d1 path.
   - HST1 returns cells, from which d1 follows with config `(1, F)`.
   - Agree which one the adapter uses and test both against the oracle.
3. **Index build ownership:** who builds the index from the workload's REF rows (offline phase O5), and where the artifact is stored (`<artifacts>/indexes/<backend>/<schema_id>/<ref digest>` is proposed).
4. **Merges:** E-A1 (packed streaming loader) and the Mt branch must be merged before their adapters can exist here.
5. **Process memory:** a backend in a separate process must report its own peak; the pipeline will add it to `memory.retrieval` and never sum per-process peaks into a host peak.
6. **Contract version:** a string both sides check; a mismatch is an error, never a fallback.
7. **Calibration first:** the familiarity batch rule must pass the pre-registered calibration on HOLD-null before any online retrieval arm runs (decision 3). Backend benchmarking itself (`retrieval_backend` family) can proceed independently once an adapter exists.

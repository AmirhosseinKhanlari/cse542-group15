# Workload generator (CESNET-TLS22)

**Status: implemented (milestone M1, 2026-11-28).** Design: [pipeline ablation architecture](../plans/pipeline-ablation-architecture.md), section 3. Code: `pipeline/workload/`. Tests: `tests/test_workload_generator.py`, `test_workload_reader.py`, `test_workload_ingest.py`.

A **workload** is one immutable directory that every experimental configuration consumes, so arms differ only in the components they enable. It holds:
- per-role, per-day feature shards with **no labels**;
- a separate label sidecar;
- a versioned feature schema;
- a deterministic batch schedule;
- a label-release plan;
- replay keys;
- a manifest with integrity hashes.

## Usage

```sh
# Build (bounded memory; the raw file is checked against the spec's SHA-256)
python -m pipeline.workload build configs/workloads/cesnet-s0-100k.yaml \
    --source h5:~/data/cesnet-tls22/raw/CESNET-TLS22-XS.h5 --out <new directory>
python -m pipeline.workload verify <workload> [--content]     # file hashes (+ decoded content digests)
python -m pipeline.workload id configs/workloads/cesnet-s0-100k.yaml --source h5:...   # planned id, no build
python -m pipeline.workload compare <workload A> <workload B> # same content? exit 1 otherwise
```

The experiment runner (`python -m pipeline.bench`, [guide](experiment-framework.md)) builds workloads on demand under `<artifacts>/workloads/<workload_id>` and reuses them.

**Source kinds.** Sources are `KIND:PATH`, and `h5` (PyTables, the datazoo HDF5 file) is the only kind registered. A source implements `days()`, `read(day, start, stop, field)` and `read_rows(day, positions)` (`pipeline/workload/source.py`). A future Android Parquet source would register a new kind whose "days" are its chronological partitions. It is not implemented.

## Layout

| Path | Content |
| --- | --- |
| `manifest.json` | workload_id, content_id, resolved spec, source SHA-256 and day sizes, generator code hashes, roles (rows, population, cap, holdout exclusions, sorted-`row_uid` SHA-256, label counts), scenario, semantics, stream and label summaries, leakage checks, disclosure, every file's SHA-256, bytes and content digest |
| `schema.json` | `schema_id`: raw columns (116, with dtype and PPI channel/position), feature sets A (22) and B (111) after constant dropping, decile edges from EDGE, missing rule, fixed label space (APP 191, CATEGORY 21) |
| `features/<ROLE>/<DAY>.parquet` | `row_uid` (dataset `ID`) + 116 raw projected columns, in replay order. **No label, key or metadata column**: checked at build and at read time |
| `labels/<ROLE>/<DAY>.parquet` | `row_uid`, `rank` (hash rank within the role), `APP`, `CATEGORY`, `source_position`; HOLD adds `is_null`, STREAM adds `eligible`. Same row-group cuts as the features |
| `stream/schedule.npy` | per batch: `[batch, stream_day_index, row_group, rows, stream_offset]`. A batch is one Parquet row group and never spans a day |
| `stream/label_plan_{batch,position,row_uid}.npy` | the rows whose labels exist, by origin batch. Released after batch *t* + delay |
| `stream/{row_uid,source_position}.npy` | replay keys (no labels) for the raw-source ingestion strategies |
| `build_record.json` | build time and memory (volatile; not part of the manifest) |

**Identity.**
- `workload_id` = SHA-256 of (spec, source SHA-256, generator code SHA-256): what was *requested*.
- `content_id` = SHA-256 of the per-file content digests: what was *produced*.

Two builds with the same `content_id` contain the same rows, values, labels, order, schedule and label plan.

## Semantics: observed, simulated and injected

| Property | Category |
| --- | --- |
| Day of each flow, day order, features, labels, label-prior shift across days | **Observed** |
| Within-day order | **Not observed.** The HDF5 file has no time column, no attributes and no index (`evidence/m1_20261128/hdf5_metadata_probe.json`). Rows are stored in `ID` order, and that order is anti-clustered (adjacent same-APP 0.55–0.82% vs 1.62–1.93% under random order), so it is not arrival order. The default `order: keyed_permutation` is a **synthetic** seeded permutation (ascending M2-compatible row key); `source_order` is a sensitivity analysis only |
| Batch size, arrival rate, replay intensity | **Simulated** (the consumer chooses them; the workload defines no arrival times) |
| Label availability, budget, delay, eligible share | **Simulated** (the source labels every flow) |
| `scenario: app_holdout` (S1) | **Injected**, artificial |

**Roles** (defaults follow the familiarity protocol v2):

| Role | Days | Notes |
| --- | --- | --- |
| TRAIN | Mon 4, Tue 5, Wed 6, Sat 9 Oct | Includes EDGE (edge-fit ranks) and REF (reference ranks) |
| CAL | Thu 7, Sun 10 | Detector calibration |
| HOLD | Fri 8 | Split by row hash into `sel` (model selection, in-week reference) and `null` (independent false-alarm check) |
| STREAM | Mon 11 – Sun 17 Oct | Split by row hash into label-eligible rows and **evaluation-only** rows |

Caps select the smallest keyed hashes, so a smaller cap is a prefix of a larger one. Roles are day-disjoint, and every STREAM day is later than every other role's days.

**Scenario S1** (`app_holdout`):
- The fold's apps are removed from every role except STREAM.
- In STREAM they are dropped before `onset_day` and kept from it on.
- Folds use the familiarity pilot's rule, copied verbatim to `pipeline/workload/folds.py`: category-stratified, `mix64(20261128 ^ APP)`.

CATEGORY is a function of APP in XS (checked). Folds are computed from the unique (APP, CATEGORY) pairs, which gives identical folds to the per-row rule (unit test) without sorting 10M rows.

**Label plan.**
- Each batch's planned rows are its `per_batch` label-eligible rows with the smallest `mix64(row_uid ^ salt)`. They are released after batch *t* + `delay_batches`, through `pipeline.update_strategies.ReplayPlan`.
- The plan is a workload property, so every arm sees the same label opportunities, whether or not it uses them.
- Evaluation-only rows are never planned.

**Leakage checks** (build fails if any is false; recorded in the manifest):
- roles are pairwise disjoint and ranks contiguous;
- STREAM is strictly later than every other role;
- holdout apps are absent outside STREAM and before onset;
- feature shards have no label or key columns;
- features and labels are row-aligned;
- batches are row groups within one day;
- the plan holds only eligible rows within their batch and budget;
- replay keys match the sidecar;
- `schema_id` is consistent.

The build also discloses, without removing them, the STREAM rows whose exact raw vector also occurs in TRAIN.

## Consumers (`pipeline/workload/reader.py`, `ingest.py`)

- **`Workload(path)`:** verifies every file hash by default. `offline_role(role, columns, task, max_rank=, where=)` gives labeled offline access (training, calibration).
- **`StreamReader`:** online replay, one row group per batch, **features only**. It never opens `labels/`; a test runs it with the label directory deleted.
- **`LabelOracle(workload, task).release(t)`:** coordinator-only. Same semantics as `ReplayPlan.released_after`, checked by a test.
- **`EvaluationLabels`:** post-hoc evaluation access.
- **`open_stream(workload, columns, strategy)`:** four interchangeable ingestion strategies yielding identical batches (bitwise-equal features, IDs and order; `tests/test_workload_ingest.py`, and identical prediction traces on real data):

| Strategy | Features from | Loading |
| --- | --- | --- |
| `materialized_stream` (default) | workload Parquet shards | one row group per batch |
| `materialized_memory` | workload Parquet shards | whole STREAM preloaded in the load phase |
| `raw_stream` | raw HDF5, projected online with `project` | point reads (`read_coordinates`) per batch |
| `raw_memory` | raw HDF5, projected online | whole STREAM read and projected in the load phase |

Raw strategies still depend on the workload for selection, order, schedule and keys. What they skip is feature materialization, the `pass_b_write_shards` part of the build.

## Differential checks (reuse of existing code as the oracle)

| Check | Result |
| --- | --- |
| Synthetic HDF5 fixture of `tests/test_cesnet_tls22.py`, M2 `sample` / `edges` / `stage` as the oracle | TRAIN and STREAM rows, ranks, IDs, positions, labels and every raw value equal M2's. Decile edges over the same rank range equal M2's `edges.json`. Binning with M2 edges equals M2's staged int8 matrices |
| Real XS, S0 100K (`experiments/workload_m2_crosscheck.py`) | 40,000 TRAIN rows equal the M2 reference sample restricted to the TRAIN days (last one at M2 rank 63,148), with values, labels and staged bins. The first 2,000 STREAM ranks equal the 2,000 M2 queries, bins included. `evidence/m1_20261128/crosscheck_m2_s0.json` |
| Real XS, S1 fold 0 | TRAIN equals M2 after excluding the holdout apps. Holdout apps equal the familiarity fold 0 (47 apps; fold sizes 47/41/36/35/32); the ported function's source is identical (`crosscheck_m2_s1f0.json`) |
| Determinism | Two Linux builds: byte-identical manifests. macOS-native vs Linux-container build of the same code: same `workload_id`, `content_id` and file bytes (`determinism_linux_vs_macos_s0.json`) |
| Bucketing, in-memory source | Small vs large on-disk buckets and HDF5 vs in-memory source give identical content (unit tests) |

## Measured cost (real XS, 100K-row workloads)

Linux numbers come from a fresh `python:3.12-slim-bookworm` container in the Colima VM (aarch64), 1 GiB hard cap, no swap, one thread. They are measured by `pipeline.bench.measure.PhaseMeter`.

| Workload | Host | Wall s | Peak RSS (VmHWM) | Steady (median RSS) | Label scan s | Shard writing s | Artifact |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S0 100K | Linux container | 61.1 | 444 MiB | 280 MiB | 23.8 | 34.5 | 11.6 MiB |
| S1 fold 0 100K | Linux container | 58.3 | 421 MiB | 272 MiB | — | — | 11.5 MiB |
| S0 100K | macOS ARM64 | 58.0 | 704 MiB (sampled; no VmHWM) | 251 MiB | — | — | 11.6 MiB |

**Memory notes:**
- Interpreter and imports are about 166 MiB of the baseline.
- The cgroup peak reaches the cap, because it includes the page cache of the 1.29 GB HDF5 file.
- Two bounded-memory fixes were measured during M1. Neither changed content: the content digests are identical.
  - The first build held one PyTables handle for all 14 day tables: 838 MiB VmHWM. Per-day handles now release the per-table caches.
  - Fold computation sorted all 10M label rows: 679 MiB. It now works on unique (APP, CATEGORY) pairs.

**Scaling (an assumption):** the label scan (2 bytes per row) and selection keys (8 bytes per role-day row) grow with the source size, not the workload size. Larger workloads add only shard-writing time. Larger caps were not measured in M1.

## Limits

- The XS sampling method is undocumented (see [DATASET.md](../../experiments/cesnet-tls22/DATASET.md)). Every rate describes XS.
- There is no client or session identity, so flows of one session may fall on both sides of the eligible / evaluation-only split.
- Sizes beyond XS (5.18M W-40 rows, 4.82M W-41 rows) need another datazoo variant, which was not checked.
- The generator reads the label columns of every day table even when roles use fewer. The fixed label space and folds need them.

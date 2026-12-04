# Systems families: ingestion, memory, scalability, instrumentation

All rows: S0 workload, m7i-flex.large, one pinned worker per comparison, B0 model 20 × 2,048. Throughput is closed-loop
steady-state flows/s; memory is the job-slice cgroup `memory.peak` unless stated.

## E1 ingestion

Table: [`tables/e1_ingestion.csv`](tables/e1_ingestion.csv), [`tables/e1_break_even.csv`](tables/e1_break_even.csv);
figure: [`figures/e1_ingestion.png`](figures/e1_ingestion.png). 5 repeats per strategy; every strategy reproduces the
identical prediction trace (audit identity check).

| Strategy | Throughput (flows/s, mean [t-CI95]) | STREAM read time per replay (s) |
|---|---|---|
| materialized_memory | 154,440 [148,374, 160,507] | 0.018 |
| raw_memory | 149,125 [132,713, 165,537] | 0.019 |
| materialized_stream | 66,485 [65,581, 67,389] | 6.7 |
| raw_stream | 18,761 [17,988, 19,534] | 44.0 |

- **Measured:** streaming from the materialized (columnar, pre-binned) workload is 3.5× faster than streaming the raw
  HDF5; the one-time E1 build is recovered after approximately **1.4–1.7 replays across three campaigns**
  using matched streaming repeats and each campaign's own build time. The earlier `e1_break_even.csv`
  mixes strategy pairs and uses another cell's build time; do not use it for this range.
  Preloading into memory removes the difference
  (no break-even: the saved read time is ≈ 0).
- **Why:** raw streaming re-decodes and re-selects HDF5 rows each batch; materialization moves that to one offline pass.
- **Limitation:** raw reads are likely page-cache warm on these hosts (the handoff's measurement boundary), so the raw
  penalty is a lower bound for cold storage.

## E2a label store

Table: [`tables/e2_label_store.csv`](tables/e2_label_store.csv). Disk-backed labels: 73,790 [70,494, 77,085] flows/s,
peak 590 MiB; memory-backed: 68,082 [64,307, 71,856] flows/s, peak 625 MiB (5 repeats). **No measurable penalty for
the disk store** at this label rate (CIs overlap); the memory peak intervals are wide (±85–130 MiB) and overlap.

## E2b memory frontier

Tables: [`tables/memory_frontier_summary.csv`](tables/memory_frontier_summary.csv) (per arm) and
[`tables/memory_frontier_cells.csv`](tables/memory_frontier_cells.csv) (every cell, every outcome); figure:
[`figures/e2b_memory_frontier.png`](figures/e2b_memory_frontier.png). Caps 192–1,024 MiB (plus the 128 MiB EC2 OOM
probe), one cell per cap, cgroup `memory.max` = cap, no swap.

| Arm | Lowest completing cap | Peak when completing | Highest failing cap |
|---|---|---|---|
| B0 (frozen) | 512 MiB | 456 MiB | 384 MiB (and the 128 MiB probe) |
| B1 (+ PSI monitor) | 512 MiB | 461 MiB | 384 MiB |
| B4 (gated retraining) | 1,024 MiB | 988 MiB | 768 MiB |
| B3 (drift-triggered retraining) | **none ≤ 1,024 MiB** | — | 1,024 MiB |
| B3, TRAIN 400K (E4b retraining) | none at 1,024 MiB | — | 1,024 MiB (3 seeds) |

- **Measured on this 1M-flow workload:** inference and monitoring fit in 512 MiB. B3 was OOM-killed at
  every cap including 1,024 MiB.
- **Diagnosis (measured, from the B3 1,024 MiB per-batch trace):** steady resident memory is flat (RssAnon ≈ 505–530 MiB
  from model v2 to v13), so deployed models are not retained; the **refit transient** grows with the accumulated
  released labels (VmHWM 839 MiB at v1 → 1,001 MiB at v13) and the 14th refit (batch ≈ 1,963 of 2,003) crossed the cap.
  B4 survives at 1,024 MiB because its gate deployed one version (peak 960–988 MiB).
- **Why it differs from the plan:** the pilot expected B3/B4 OOMs only below ≈ 640 MiB (initial-refit peak 618 MiB);
  the pilot did not accumulate a full week of labels. Not an implementation bug; not re-run.
- **Reporting:** OOM is the result here (killed at the cap); the 16 completed budget cells were verified from the job
  envelope because an in-process check misreported (see [07](07-execution-cost-audit.md#failures-and-recoveries)).

## E6 scalability

Table: [`tables/e6_scalability.csv`](tables/e6_scalability.csv). 3 repeats.

| Arm | STREAM 250K | 1M | 4M |
|---|---|---|---|
| B0 throughput (flows/s) | 72,043 | 78,816 | 80,261 |
| B0 peak (MiB) | 394 (wide CI) | 479 | 1,144 |
| B1 throughput | 31,690 | 33,631 | 32,403 |
| B3 throughput | 1,871 | 5,137 | 9,974 |
| B3 peak (MiB) | 1,039 | 1,410 | 2,535 |

- **Measured:** serving throughput is roughly constant but process memory is not bounded in stream length.
  B0 process peak RSS was 281.8 → 445.5 → 1,101.8 MiB even with streaming reads (250K → 1M → 4M flows).
  These are process peaks, distinct from the whole-job cgroup peaks above. The table does not isolate allocations.
- **B3 throughput rises with stream size** because refits are tied to stream *days* (cooldown 0.5 day), not flows:
  the same number of synchronous refits is amortized over more flows. TRAIN 400K retraining (E6 retraining-scale):
  2,477 flows/s, peak 1,874 MiB.
- The PSI + uncertainty monitor (B1) costs 56–60% of B0's throughput at every size (B1/B0 = 0.40–0.44).

## E7 instrumentation overhead

Table: [`tables/e7_instrumentation_overhead.csv`](tables/e7_instrumentation_overhead.csv). L1 (per-batch memory
sampling) vs L0: B0 78,343 vs 83,967 flows/s (−6.7%), B1 31,486 vs 37,582 (−16.2%), 5 repeats; B4 L2 vs L1 −2.2%
(n = 1). Prediction traces are identical across levels (audit). **Comparisons across families use the same level
(L1), so the overhead cancels within each comparison.**

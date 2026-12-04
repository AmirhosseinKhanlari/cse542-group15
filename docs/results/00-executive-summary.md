# Executive summary

**Project.** An adaptive network-traffic classification pipeline on CESNET-TLS22 (XS): a Random Forest serves a replayed
flow stream in batches, a PSI and model-uncertainty monitor raises alarms, delayed labels drive retraining (optionally behind a
validation gate), and an exact kNN "familiarity" retrieval over historical flows was studied as an extra drift signal
and as a memory-efficient index (Mantis-inspired bitmap/RRR backends). The final campaign ran the frozen,
pre-registered matrix on AWS (m7i-flex.large, Free plan) on 2026-11-30.

**Scale and integrity.** 7 deployments, 26 instances, **29.4 node-hours, ≈ $2.42** (estimate; $35 authorized), 02:48–05:42
UTC. Final audit: **218 jobs ok, 32 observed negative outcomes (OOM / refusals /
blocked), 108 deferred (E3), 36 not run by design, 0 missing or invalid; 15/15 cross-cell identity
checks pass** ([07](07-execution-cost-audit.md), [`tables/audit_status_counts.csv`](tables/audit_status_counts.csv)).

## Main findings

**Positive (measured)**

1. **Exact historical retrieval was measured up to 5M flows; representation choice matters.** Peak memory grows with
   reference size. Every arm that completed was exact on its tested queries. At 5M rows the k-stop bitmap arms are fastest (feature set A: ck 659 q/s, ck-stream 677
   q/s vs packed 116 q/s); **streaming construction reduces ck's 5M build peak by a factor of 3.2–3.5** (A: 67 vs 212 MiB; B: 300 vs
   1,052 MiB). The built indexes occupy equal space. RRR alone completes at a 256 MiB cap at 5M FS-B;
   in Run 1 the fastest arm delivered 44–77× its throughput across R1/R2 cells (48–84× on R4 matched queries). ([03](03-retrieval-and-mantis.md))
2. **Six scheduled refits improved macro-F1 on every injected-drift fold.** On S1 (unseen-app
   arrival), scheduled retraining B2 beats the frozen model on all 5 folds (Δ macro-F1 +0.026 to +0.048, all CIs > 0);
   drift-triggered B3 beats it on 3 of 4 admitted folds and is worse on fold 4 (−0.012). On S0 (no injected drift)
   gains are small (ungated B4u +0.007; gated B4 non-inferior). Post-update HOLD checks suspended B3 on three
   of four admitted S1 folds, twice before onset. The single oracle refit used labels through the onset batch only
   (+0.005–0.008). Neither contrast isolates the value of timing. ([04](04-retraining.md))
3. **Model capacity under a fixed 1,024 MiB budget:** 20 trees × 4,096 leaves raises macro-F1 from 0.755 to **0.807**
   [0.790, 0.825] (3 seeds); doubling trees instead gives 0.759; 40 × 4,096 is refused by the 64 MiB model budget.
   ([03](03-retrieval-and-mantis.md#e4b-fixed-memory-capacity))
4. **Systems:** materializing the stream gives 3.5× the throughput of raw HDF5 streaming (66.5K vs 18.8K flows/s) and
   pays for itself after about 1.4–1.7 replays across three campaigns; B0 throughput is flat from 250K to 4M stream flows (72–80K flows/s)
   while process peak RSS grows from 281.8 to 1,101.8 MiB;
   L1 instrumentation costs 7% (B0) / 16% (B1) throughput in this campaign (B0: 2–8% across three campaigns,
   host-dependent; [10](10-reproducibility.md)). ([02](02-systems.md))
5. **Multi-host Spark aggregation works after a fix:** the 1+3 gang reaches 8,142 flows/s vs 3,765 for 1+1 (×2.16 with
   3× the workers), with byte-identical PSI and alarms across gang sizes. ([06](06-distributed-spark.md))

**Negative or null (measured)**

6. **kNN familiarity adds little beyond PSI + uncertainty.** Pre-registered contrast (PSI+kNN vs PSI, both with the
   uncertainty share): S0 Δ AUROC +0.023 [0.008, 0.042] (small); S1 +0.007 [−0.0002, 0.015] (fold bootstrap; not demonstrated). At
   flow level d1 (AUROC 0.69–0.73) is dominated by 1 − max-probability (0.89–0.91); combining adds nothing. Online use
   stays unadmitted (calibration not run): outcome categories **(a)** and, for S1/flow level, **(b)**. ([05](05-psi-knn.md))
7. **The gate judged 13 fitted candidates per run and deployed 1–2.** Early checks lacked validation rows;
   later the class-recall and minimum-gain criteria accounted for most nondeployments. B4u beat B4 on three
   of four S1 folds. No matched version lost more than 0.01 tenure accuracy vs frozen; fold-4 B3 nevertheless
   lost 0.0123 whole-stream macro-F1 [−0.0172, −0.0077]. ([04](04-retraining.md))
8. **Alarm timing was weakly tested:** B3 alarmed on 37–40% of S0 batches and 29–45% before S1 onset.
   On S0 the cooldown effectively imposed a half-day schedule; 14 refits with the same minimum spacing left
   B2r little timing freedom. B3 was non-inferior, never superior, to this constrained random control.
9. **Refits set the tested 1M-stream memory frontier.** Lowest workable cap: B0/B1 512 MiB, gated B4 1,024 MiB, **B3 > 1,024 MiB**
   (synchronous refits on a growing label base; refit peak 839 → 1,001 MiB over 13 versions; no leak), TRAIN 400K
   retraining > 1,024 MiB. ([02](02-systems.md#e2b-memory-frontier))
10. **In-pipeline exact retrieval is expensive:** recording FAISS familiarity per batch cuts throughput 30× (29.9K → 993
    flows/s at REF 160K) with identical predictions. ([03](03-retrieval-and-mantis.md#e4-retrieval-inside-the-pipeline))

**Implementation failures found and fixed during the run** (no methodology change): a missing `readelf` broke
retrieval staging (fixed, relaunched); multi-host Spark executors could not read the primary's local PSI store (fixed via
S3 staging, regression-tested, rerun); an in-process memory-budget check read the host cgroup (cap enforcement was
real; 16 cells recovered offline from the job envelope). ([07](07-execution-cost-audit.md#failures-and-recoveries))

**Not evaluated:** E3 single-machine aggregation (deferred: Free-plan instance limits; local multicore measurements are
reported separately); B1k/B5 (kNN in the alarm rule / retrieval-triggered retraining: calibration not run).

## Reproducibility

The executed matrix (250 jobs) was run **three times** on fresh AWS instances (Runs 2 and 3 from one tagged commit
and `uv.lock`; ≈ $7.25 for all three, excluding an unverified ~$0.03 preflight). Results: predictions byte-identical in 175/175 cells, job outcome
classes identical in 250/250, 1,255/1,256 identity comparisons equal, and **all 96 paired claims unchanged**. One retrieval arm
nested in a memory-capped job (packed, 2M rows, 128 MiB) was killed at the cap in two runs and completed in the third:
a boundary flip (214/215 nested arm statuses identical). Extending the job-level frontier exception to nested arms was post hoc. Peak memory reproduces to 0.1% (median). Timing varies with the host (median 5–10% from Run 1, 13–15%
between Runs 2 and 3). Within-deployment ratios are stable; absolute throughput (±15%) and the E7 overhead (2–8%) are
not robust and are reported as ranges. ([10](10-reproducibility.md))

## Contributions, in one paragraph

A reproducible, audited evaluation of an adaptive traffic-classification pipeline: (i) exact categorical kNN retrieval
backends characterized from 447K to 5M rows, with a streaming k-stop bitmap that keeps ck's speed at about a
third of ck's construction peak at 5M and a compressed RRR index with the smallest footprint; (ii) scheduled
refits improved macro-F1 on all five injected-drift folds, while frequent alarms, cooldown and post-update
suspension constrained the trigger comparison; synchronous refits set the memory frontier on the 1M-flow workload;
(iii) a pre-registered negative result that kNN familiarity adds little predictive information beyond PSI and model
uncertainty. Predictions, job outcomes and paired claim categories reproduced across three AWS campaigns;
one nested retrieval-arm outcome differed.

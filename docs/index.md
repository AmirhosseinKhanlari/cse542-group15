# CSE 542 Group 15 documentation

This is the starting point for teammates. The current project studies **scalable, memory-efficient adaptive network traffic classification with distributed drift detection**, preserving binary Random Forest and PSI behavior while measuring replay, monitoring and selective-retraining costs. The [AWS pipeline](developer/aws.md) runs existing experiments on EC2; a PSI-only distributed monitoring benchmark ran on EC2 (2026-11-26), while distributed inference and integrated monitoring remain planned. **Current research organization and priorities: [research roadmap](plans/research-roadmap.md)** (primary contribution: memory-efficient exact historical categorical kNN retrieval for offline analysis; adaptive retraining as a separate track; Android historical similarity as an exploratory application).

## Start here

| Guide | What it covers |
| --- | --- |
| [**Final results (2026-11-30)**](results/README.md) | **Start here for the report and presentation:** executive summary, per-family findings (positive and negative), report-writing guide, curated CSVs and draft figures, AWS cost and audit, artifact index with S3 paths; data reference in the [final results handoff](plans/final-results-handoff.md) |
| [Retrieval final milestone report](developer/retrieval-final-report.md) | **Start here for retrieval (2026-11-29):** commits, backend availability, published 447K-5M recipes and hashes, correctness, local memory evidence, EC2 configuration and budget, open items |
| [Shared CESNET-TLS22 repository](developer/cesnet-shared.md) | Versioned private S3 datasets, retrieval subsets and native classification workload manifests |
| [Retrieval scalability](developer/retrieval-scalability.md) | Five exact backends over nested 447K-5M references: methodology, artifact schema, local verification, detached EC2 plan with runtime/cost estimate |
| [Retrieval scalability handoff](../experiments/cesnet-tls22/shared/HANDOFF.md) | Local checkpoint, dataset/S3 status, packed/Ck commands, test evidence and prioritized next steps |
| [Research roadmap and evidence status](plans/research-roadmap.md) | **Authoritative project roadmap (2026-11-28):** research organization (A retrieval, B adaptive, C Android exploratory, D AWS), decisions with rationale, evidence status, priorities and claims to avoid |
| [Consolidated research review handoff](research/REVIEW-START-HERE.md) | **Fable/groupmate review snapshot:** project history, actual architecture/status, contributions, evidence provenance, limitations and future experiments; not a production release or main-branch integration |
| [Upstream integration plan](plans/upstream-integration-plan.md) | Proposed (not executed): canonical `upstream` remote, branch ancestry, fast-forward sync of `main`, stacked PR composition, review notes for merge `fdea671` |
| [Workstreams and implementation prompts](plans/workstreams.md) | Proposed workstreams (AWS, adaptive, Android, retrieval), dependencies, owned files, acceptance criteria and implementation prompts |
| [Scalable adaptive replay roadmap](plans/scalable-adaptive-replay.md) | Track-B (adaptive retraining) roadmap: research questions RQ1–RQ3, architecture, MVP, acceptance criteria, benchmarks and risks |
| [Pipeline ablation architecture](plans/pipeline-ablation-architecture.md) | Approved direction with team decisions (section 0.3); audit, workload design, component contracts, B0–B5 and retrieval ablation matrix, benchmark methodology, staged plan, backend integration contract. M1–M4 implemented; M5 (mergeable PSI) next |
| [CESNET workload generator](developer/workload-generator.md) | Implemented (M1): bounded, deterministic, hash-pinned workloads (roles, schedule, label plan, schema); observed vs simulated vs injected semantics; differential checks against M2; measured cost |
| [Experiment framework](developer/experiment-framework.md) | Implemented (M1): `python -m pipeline.bench` registry, matrices, resume and skip-verified, local and container executors, run-record schema with explicit missing values, aggregation; B0 and ingestion-strategy results; M2–M4 measurements (coordinator, B1 monitoring, retraining costs, memory caps) |
| [Shared coordinator and label store](developer/coordinator.md) | Implemented (M2): one ordered replay loop for every arm, differentially equal to `run_strategy`; component contracts; label populations, leakage rules, memory and disk label stores; B0 equal to M1; how M3 plugs in |
| [Retrieval integration boundary](developer/retrieval-integration.md) | M2 contract for the backend workstream: interface, semantics, exactness gate, metadata, candidate status and unresolved dependencies; no backend integrated |
| [Retrieval backend adapter](developer/retrieval-backends.md) | Native `mantis_bench` backends (packed, Ck, Mantis Plain/RRR) in `pipeline/kernel/retrieval_native.py`; semantics, verified interchangeability with FAISS/oracle, why end-to-end native-vs-FAISS cost comparisons stay blocked |
| [B1 PSI drift monitor](developer/drift-monitor.md) | Implemented (M3): passive PSI monitor from the unchanged `drift_psi`, calibrate phase, label isolation, differential checks against the standalone detector, B0 vs B1 cost, memory caps, alarm statistics and limits, how M4 consumes drift events |
| [Retraining and the validation gate](developer/retraining.md) | Implemented (M4, engineering runs): full refit on base + released labels, B2 / B2r / B3 / B4u / B4 / B-orc, multi-class gate, safe model replacement, uncertainty recalibration with a fixed PSI reference, calibration admission, retraining costs and memory |
| [M4 experimental settings (proposal)](plans/m4-experimental-settings.md) | Proposed label budget and delay, cooldown, gate margins, bootstrap clustering, calibration windows and memory budget for team review; engineering versus final configurations |
| [M5 settings review (proposal)](plans/m5-settings-review.md) | Proposed final settings reviewed for feasibility, fairness and statistical validity: CATEGORY task, 5% labels, 0.25-day delay, 0.5-day cooldown after every attempt, gate evidence minimum 1,000 (gate null probe), suspension rule, memory caps by training scale (retraining pilot) |
| [Final experiment matrix (proposal)](plans/final-experiment-matrix.md) | E1–E7 families with hypotheses, controlled comparisons, admission rules, repetitions, readiness, resource and runtime estimates; fixed-memory (E4b) coverage and gaps; exact commands. Configurations in `configs/bench/final/`, machine-readable inventory `configs/bench/final/inventory.json` |
| [Final evaluation handoff](plans/final-evaluation-handoff.md) | **Start here to monitor the AWS evaluation:** branch, commit, tag, frozen register, budget ($35 authorization), deployments with run ids, launch / status / resume / cancel / collect / cleanup commands, retry and approval rules, offline analysis tasks |
| [Final results handoff](plans/final-results-handoff.md) | **Start here for figures and the report:** verified final data and analysis-ready tables at `s3://cse542-g15/results/final-evaluation/v2/`, table schemas, research question → table map, metric definitions and statistics, PSI + kNN analysis, invalid comparisons, reproduction commands, uv analysis environment (root `pyproject.toml`, groups `aws`, `faiss`, `analysis`) |
| [Reproducibility](results/10-reproducibility.md) | Three independent AWS campaigns of the executed matrix: tier A–E results (identity, model behaviour, outcomes, performance variability, conclusions), failures and recoveries, limitations, how to cite; [protocol](plans/reproducibility-protocol.md) fixed before the runs, [progress log](plans/reproducibility-progress.md) |
| [Final experiment review](plans/final-experiment-review.md) | Independent pre-launch review of the matrix at `fdb0c6a`: Gemini audit, revised matrix, measurement gaps, pre-registration recommendation, report evidence |
| [Integration handoff](developer/integration-handoff.md) | For the retrieval and AWS scheduler agents: job contract, resource-limit semantics, hash-pinned inputs, guest environment additions (FAISS, PySpark + JVM), Spark gang topology and the three minimal scheduler changes, retrieval adapter requirements, output artifacts, readiness |
| [Mergeable and parallel PSI aggregation](plans/psi-aggregation-integration.md) | Audit of merged_psi, parallel_replay and Spark PSI (Python / PySpark; no Rust PSI); where B1's per-batch cost goes; coordinator integration plan and the planned `psi_aggregation` benchmark (M5) |
| [Local parallel replay implementation](plans/local-parallel-replay.md) | Approved worker/coordinator contract, resource limits, milestones and implementation checklist |
| [Feature-overlap novelty and indexing design](plans/feature-overlap-novelty.md) | Separate signal-feasibility and exact similarity-search efficiency objectives |
| [Project evolution](plans/project-evolution.md) | Evidence behind the transition from classifier accuracy to replay and exact retrieval efficiency |
| [AWS PSI and flow retrieval handoff](plans/flow-retrieval-agent-handoff.md) | EC2 PSI-first benchmark plan, retrieval subset, fixed-memory tests, and artifact transfer |
| [Rust kNN AWS handoff](plans/rust-knn-aws-handoff.md) | Proposed native kNN integration, correctness and memory gates, and future distributed interfaces; not deployed |
| [AWS follow-ups handoff](plans/aws-followups-handoff.md) | What is ready for EC2 from the local follow-ups (new arms, sweep points, per-shard compute, the real 60K reference), the build-flag ablation, a costed run matrix and how to collect comparable results |
| [Revised AWS Rust integration plan](developer/aws-rust-integration-revised.md) | Current proposed architecture, local correctness gates and prioritized AWS evaluation; no launch authorization |
| [Distributed Rust retrieval](developer/rust-distributed.md) | Physical shard format, local socket verification and native worker handoff |
| [AWS bitmap / Mantis A/B handoff](../experiments/aws-mantis-integration/README.md) | Sharded Plain/Tokens worker, exact cutoff proof, local TCP and real-data checks, and the approval-gated single-instance C/Ck/Mt benchmark |
| [AWS backend selection findings](../experiments/aws-mantis-integration/FINDINGS.md) | Verified 96-epoch comparison: singleton vs batch choices, peak vs ready memory, evidence limits and next pipeline tests |
| [Original AWS Rust integration plan](developer/aws-rust-integration-plan.md) | Astra's historical complete plan; superseded where the revised plan differs |
| [Status and next steps](plans/next-steps.md) | Status and evidence, dataset v2 status, with earlier proposals retained as history |
| [Earlier project goal and roadmap](project-roadmap.md) | Historical validation-gated retraining framing and experiments informing the new roadmap |
| [Architecture](architecture/overview.md) | Current pipeline, the proposed validation-gated pipeline, implementation status |
| [Getting started](getting-started/local-demo.md) | Install dependencies, run the synthetic demo and tests |
| [Scripts](../scripts/index.md) | One-line shortcuts to rerun demos, experiments, tests and comparisons |
| [Developer interfaces](developer/interfaces.md) | Batch and component contracts (also the interface for the AWS work) |

## Data

| Guide | What it covers |
| --- | --- |
| [Data cleaning README](../data-cleaning/README.md) | Cleaning process and the original dataset |
| [Data and partitioning](data/partitioning.md) | Cleaned dataset, chronological split, evaluation limitations |
| [App groups](data/app-groups.md) | Shared app groups (v1–v3), package identity, the reserved final test |

## Components and experiments

| Guide | What it covers |
| --- | --- |
| [Random Forest baseline](developer/classifier.md) | Training, model persistence, evaluation, memory |
| [Model comparison](developer/model-comparison.md) | Matched Random Forest and LightGBM evaluation |
| [Classifier search](developer/model-search.md) | Validation-based model and threshold comparison |
| [App coverage experiment](developer/app-coverage.md) | Nested training-app coverage with fixed replay |
| [Drift detector](developer/drift-detection.md) | Calibration, signals, adapter, integration demo |
| [Mixed-batch replay](developer/mixed-replay.md) | YAML config, false-alarm check, scheduled replay with mixed batches |
| [Update-strategy comparison](developer/update-comparison.md) | Keep / incremental / full retrain on one shared replay with delayed labels |
| [Update-policy comparison (step 2)](developer/alarm-policy.md) | Scheduled vs alarm-triggered updates |
| [E2 Stage 0](developer/retraining-stage0.md) | Reproduce the retraining runs exactly; compare frozen vs retrained at matched benign FPR |
| [E2 Part A (preregistration)](developer/retraining-part-a.md) | Why retraining barely helped Selfmite: populations, arms, decision rules fixed before fitting |
| [E2 Part C (preregistration addendum)](developer/retraining-part-c.md) | Does labeled Benign2017 traffic reduce false positives on held-out Benign2017 packages at matched known-family recall? |
| [Temporal feasibility (preregistration)](developer/temporal-feasibility.md) | Exploratory: does the order of time windows add capture-level information beyond aggregation? Data-quality limits of timestamps |
| [Capture novelty feasibility](developer/capture-novelty-feasibility.md) | Frozen family-holdout development protocol and capture-level novelty results |
| [Feature-overlap novelty feasibility](developer/feature-overlap-feasibility.md) | Bounded brute-force flow novelty vs PSI, app-disjoint controls and initial results |
| [Color-class indexing feasibility](developer/color-class-feasibility.md) | Exact posting-list redundancy, layout byte estimates and archived query reuse |
| [Exact flow retrieval benchmark and handoff](developer/flow-retrieval-benchmark.md) | Exact-score verification, measured local trials, input transfer and interruption recovery |
| [Memory-bounded brute-force evaluation](developer/bounded-brute-force.md) | Build-allocation diagnosis, bounded scorer, matched memory/throughput benchmarks and AWS baseline choice |
| [Bounded inverted and color-class construction](developer/bounded-color-construction.md) | Chunked CSR construction, direct and word-parallel partition refinement, distributed merge and the completed 204-trial index benchmark campaign with measured build/query/memory trade-offs |
| [Rust port of the retrieval indexes](developer/rust-port.md) | Dependency-free Rust port, Python parity checks, and native seven-arm correctness, timing and memory evaluation |
| [Native packed kNN and bitmap retrieval](developer/rust-knn-bitmap.md) | Rust packed histogram and partition kNN with exact shard merging and the wire codec, the ordinary bitmap index with carry-save bit-sliced counters, byte-for-byte parity with the Python reference, and native benchmarks (synthetic workload) |
| [Native four-arm kNN evaluation](developer/rust-bitmap-knn-evaluation.md) | Exact architecture, certified local throughput and memory results, reproducibility, and remaining limits |
| [Optional FAISS kNN backend](developer/faiss-knn.md) | Exact FAISS (`IndexBinaryFlat`, `IndexFlatIP`) reproduction of the tie-inclusive class votes: semantic analysis, one-hot encoding with per-query offsets, adversarial and certified-workload verification, and a preliminary local comparison with the four Rust arms; optional dependency, not run on AWS |
| [CESNET-TLS22 memory-efficiency evaluation](../experiments/cesnet-tls22/PLAN.md) | Independent-dataset test of the Mantis-inspired bitmap + color hypothesis: plan, [dataset provenance](../experiments/cesnet-tls22/DATASET.md), [M1–M3 results](../experiments/cesnet-tls22/M1-M3-RESULTS.md) (bounded preprocessing of the official 10M-row XS file with separately measured RSS and heap; at 1M rows color classes miss the packed threshold on the packet-sequence features (459 vs 448) and most merges are padding artifacts) and [M4-Q query results](../experiments/cesnet-tls22/M4-Q-RESULTS.md) (exact kNN on 100K/1M real rows: bitmap beats packed for tight radii, crossover near r ≈ 65 of 111 on FS-B, k-aware early termination beats packed everywhere tested, colors give no speedup; 1,685 timed trials, all exact); [M4-M Mantis audit](../experiments/cesnet-tls22/M4-M-MANTIS-RESULTS.md) and [M4-M1 memory results](../experiments/cesnet-tls22/M4-M1-RESULTS.md) (native Rust Mantis-inspired class-grouped RRR bitmap index with streaming construction and heap/mmap loading: RRR saves 41–45% of index bytes, streaming plus compression cut query-time peak RSS by 73–78% against the existing Ck loader, about 1.8× more history per RAM budget than plain bitmaps (a linear extrapolation from 1M rows; 10M not run; most of the RSS reduction comes from streaming, RRR adds 36–38%), all 208 query trials exact; compressed batch queries are about 70–140× slower; CQF and MST not implemented); [account-switch handoff](plans/m4-m-final-handoff.md) |
| [Application-level historical similarity (Android, offline)](../experiments/android-historical-similarity/README.md) | Does exact similarity to *other* apps add information to the RF? [Pilot protocol](plans/offline-historical-similarity.md), [implementation](../experiments/android-historical-similarity/IMPLEMENTATION.md) and [10K pilot results](../experiments/android-historical-similarity/RESULTS.md): small cap-sensitive calibration gain, no significant PR-AUC gain from lift, nine training adware families. [Session-overlap report](../experiments/android-historical-similarity/evidence/freeze_20261128/session_overlap.md): 28/32 held-out adware apps share a recording day with a same-family reference. The [external check](../experiments/android-historical-similarity/EXTERNAL-CHECK-PROTOCOL.md) is deferred; full OOF is not planned. |
| [Retrieval report companion](developer/rust-retrieval-report-guide.md) | Report-ready background, completed evidence, proposed AWS experiments and limitations |
| [Exact bitmap flow indexes](developer/bitmap-indexing.md) | Exact ordinary and color-deduplicated bitmap indexes, bit-sliced scoring, bounded memory, archived-workload smoke results and prepared full-scale plans |
| [Exact tie-inclusive historical-flow kNN](developer/class-distance-knn.md) | Histograms vs labeled heaps and vectorized selection; exact shard reduction, compact reply bytes, memory bounds and isolated benchmark commands |
| [Direct bitmap class-distance histograms](developer/bitmap-histogram-knn.md) | Complete-reference bitmap histogram kNN, correctness contract and comparative benchmark |
| [MST color-posting experiment](developer/mst-color-retrieval.md) | Exact XOR-delta MST feasibility, four-way correctness and measured storage/latency trade-off |
| [Validation gate](developer/validation-gate.md) | Accept a retrained candidate only if it beats the deployed model on held-out labeled packages; criteria, independence rules, limitations |
| [Disk-backed replay proof of concept](developer/bounded-replay.md) | Ordered replay equivalence, preparation and memory measurements, local PSI histogram reduction, remaining blockers |
| [Local parallel replay prototype](developer/local-parallel-replay.md) | Row-group staging, worker/reducer correctness, admission failure and incomplete adaptive benchmarks |
| [Caching, snapshots and test tiers](developer/caching.md) | Fast exact reruns, run snapshots, reproducibility across machines, test tiers |
| [AWS pipeline](developer/aws.md) | Frozen inputs in S3, code bundles, one EC2 instance per job, cost tables, the contract experiments keep for AWS, first cloud run results |
| [Consolidated final AWS matrix](../configs/final-experiments/final/README.md) | **For review before launch:** 361 final pipeline cells + 44 retrieval jobs as P0 / P1 / post-freeze / P2 deployments with node-hours, elapsed time, cost, controls, preparation, E4b review, pre-registration proposals and blocked experiments |
| [Fixed-memory capacity assessment](plans/fixed-memory-capacity-assessment.md) | Fixed-memory RF capacity vs accuracy is feasible (whole-job budgets, capacities within the 64 MiB model budget); the combined retrieval-memory hypothesis needs a persistent native session and a multi-million-row pipeline reference, and is uninformative at REF 160K |
| [Scheduler integration handoff](plans/scheduler-integration-handoff.md) | Contracts the pipeline and retrieval workstreams keep, runtime facilities (pins, system packages, gangs, `{slice}`), the `--only` B2r fix and open items |
| [Unattended experiment scheduler (AWS)](developer/aws-scheduler.md) | Implemented and locally verified (2026-11-29), not yet run on EC2: static coordinator + workers over S3, hash-pinned plans and code bundles, per-job cgroup limits and instrumentation, verified checkpoints, resume, expiry and cleanup; [launch package](../configs/final-experiments/README.md) |
| [Distributed PSI on Spark (AWS)](developer/aws-spark.md) | Multi-node EC2 Spark cluster: the handoff's PSI-first suite on the 130 development windows (exact parity with the sequential reference and the saved trace, 1/2/4 worker hosts; run 2026-11-26: all 52 runs exact) and the completed flows benchmark (variants S, D1-D4, 1/2/4 workers, x1/x10: D4 overtakes sequential between 1 and 2 workers) |
| [Exact flow retrieval on AWS](developer/aws-retrieval.md) | The handoff's 18-trial EC2 subset (1,000 and 30,000 rows) and cgroup memory budgets on verified synthetic copies, plus the bounded brute-force plans; run 2026-11-26 |
| [Local research follow-ups](developer/local-research-followups.md) | Factorial k/radius sweeps with located crossovers, opt-in k-aware bitmap extraction (Ck/Dk), weighted row deduplication over distinct (vector, label) pairs (Bw), guarded staging of an independent real 60K reference, and heap by phase (counting allocator); exact on synthetic fixtures and a 4K smoke run, not yet benchmarked at scale or on AWS |
| [Rust retrieval on AWS](developer/aws-rust.md) | Native A-D backends over TCP on EC2; baseline campaign 874 exact runs and x86-64-v3 headline rerun 1,018 exact runs; build ablation 1.1–1.6×; Spark comparison 28–56× slower than tuned Rust B. Existing AWS arms do not include M4-M RRR |

## Results

| Page | What it covers |
| --- | --- |
| [Curated local experiment archive](experiment-results/kalvin-local-s3-archive.md) | Verified aggregate S3 archive for Rust kNN, bitmap/indexing, memory, certificates and completed retraining evidence |
| [S3 research artifact inventory](results/cse542-s3-artifact-manifest.md) | Indexed local worktree evidence, existing S3 packages, checksums, exclusions and Windows/WSL retrieval |
| [Placeholder sweep results](experiment-results/placeholder-sweep.md) | Detector checks for different batch sizes, adware shares and Selfmite shares |
| [Update-strategy results](experiment-results/update-comparison.md) | Results of the update-strategy and update-policy comparisons |
| [Stage 0 results](experiment-results/retraining-stage0.md) | Reproduction check and matched-FPR results |
| [Temporal feasibility results](experiment-results/temporal-feasibility.md) | No measurable order advantage for the tested HMM; the continuous capture mean ranks higher |
| [Exact Rust retrieval over local TCP](experiment-results/rust-distributed-local.md) | Direct and 1/2/4-worker measurements, communication, memory, and the physical AWS handoff |
| [Part C results](experiment-results/retraining-part-c.md) | Benign2017 adaptation: no improvement at matched known-family recall; the abundant-label arms trade recall for FPR |
| [Part A results](experiment-results/retraining-part-a.md) | Selfmite retraining ladder: weighting did not help on this session; flow-level ambiguity supported, not proven |

## Research plans and history

| Page | What it covers |
| --- | --- |
| [LSH feasibility gate](../experiments/lsh-retrieval/README.md) | Diagnostic gate, design review, conditional Rust pilot and review checklist; LSH is not implemented and is investigated separately, outside the current direction |
| [Selective familiarity (exploratory)](research/selective-familiarity/preregistration.md) | Frozen protocol, [mathematical note](research/selective-familiarity/mathematical-note.md), [artifact audit](research/selective-familiarity/audit.md), [retrospective results](results/selective-familiarity/README.md), and [final review](results/selective-familiarity/final-review.md) |
| [M4-M final handoff](plans/m4-m-final-handoff.md) | Historical record of the M4-M1 account-switch handoff (2026-11-28); numbers live in M4-M1-RESULTS.md, priorities in the research roadmap |
| [Independent capture-AUC audit](plans/capture-auc-audit.md) | Verification of 0.980, recording-date confounding, what the HMM comparison rules out, and evidence limits on retraining |
| [Final research assessment](plans/research-assessment-final.md) | Earlier hypotheses, experiment ranking and the E2 design (decision record) |
| [Interim research assessment](plans/research-assessment-interim.md) | Earlier assessment, kept for the record |
| [Local pipeline reference](local-pipeline.md) | Detailed partitioning instructions and work log |

The synthetic demo uses mocks. A standalone Random Forest baseline is implemented. A calibrated drift detector adapter and synthetic integration demo are available, with mixed-batch detector checks on real data. An offline update comparison is implemented: step 1 (keep / incremental / full retrain / threshold only, scheduled updates) and step 2 (scheduled versus alarm-triggered updates). Their fits and predictions are cached, so reruns take a fraction of the first run's time with identical results; every run directory is a self-describing snapshot. The [AWS pipeline](developer/aws.md) runs these experiments unchanged on EC2 from frozen inputs in S3; its first full run reproduces the local results except where trees are retrained (scikit-learn version, being pinned). Pipeline-integrated retraining and cost-aware decisions remain to be implemented.
| [Architecture](architecture/overview.md) | Pipeline stages, ownership boundaries, and implementation status |
| [Feature-set comparison](developer/feature-set-comparison.md) | Nine published flow features against the 57-feature forest at the same validation false-positive budget |
| [Feature-set comparison results](experiment-results/feature-set-comparison.md) | Results of the feature-set comparison (implemented; not yet run on the real data) |
| [Plans and decisions](plans/next-steps.md) | Integration work and decisions still open |
The synthetic demo uses mocks. A standalone Random Forest baseline is implemented. A calibrated drift detector adapter and synthetic integration demo are available, with mixed-batch detector checks on real data. An offline update comparison is implemented: step 1 (keep / incremental / full retrain / threshold only, scheduled updates) and step 2 (scheduled versus alarm-triggered updates). A feature-set comparison (nine published features against the 57-feature forest, thresholds chosen on validation at the same false-positive budget) is implemented and tested on synthetic data; it has not yet been run on the real data. The update experiments' fits and predictions are cached, so reruns take a fraction of the first run's time with identical results; every run directory is a self-describing snapshot. Pipeline-integrated retraining, cost-aware decisions and AWS integration remain to be implemented.

The final-test captures of `splits/app_groups_v3.json` are reserved for the final evaluation, and the pipeline's row readers refuse to read them. Experiments written before 2026-11-20 read v1 replay, which contains those captures; to reproduce their historical results, run them with `CSE542_ALLOW_FINAL_TEST=1`. See [app groups](data/app-groups.md#final-test-guard).

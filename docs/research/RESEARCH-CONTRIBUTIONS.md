# Research contributions by track

## Track A — Memory-efficient exact historical categorical kNN retrieval

**Role:** primary systems contribution. The question is which exact representation and query strategy best fit offline batch workloads and memory budgets—not whether kNN as an algorithm is new.

### Method and experiments

- **Feature-value tokenization.** Flow fields are quantized into categorical values. Each observed `(feature, value)` is a token with a posting bitmap of rows. The same semantics drive the reference histogram and bitmap paths.
- **Packed histogram baseline (B).** Exact row scan builds a tie-inclusive distance histogram. It is compact and predictable; its scan cost is not tied to the number of distance levels.
- **Bitmap retrieval (C).** Token postings are accumulated into bit-sliced counters; distance-level masks produce exact class counts. It can be much faster when only a small radius is needed, but broad-radius extraction can become expensive.
- **Color bitmap (D).** Exact token classes share postings. M1–M3 showed limited and workload-dependent storage effects; M4-Q's implementation still adds a shared posting once per matching token, so there is no measured query-speed benefit.
- **k-stop (Ck/Dk).** Exact early termination stops only after the requested tie-inclusive cutoff is settled. M4-Q found this removed the broad-radius bitmap crossover on the tested data.
- **M4-M1 RRR.** Native Rust class-grouped RRR-63 stores token/class bitmaps compactly. Two-pass streaming construction avoids retaining the full decoded matrix; heap and mmap modes support different resident-memory behavior. This is Mantis-inspired, not a complete Mantis port.

### Results and interpretation

M4-Q tested FS-A (22 features) and FS-B (111 features), 100K/1M rows, with **1,685 timed and 20 heap-profile trials**, all exact. C beat B at tight radii; for FS-B the C/B crossover bracket was near radius 65 of 111. Ck beat B at every tested point. D/Dk produced no measurable speed gain. See [M4-Q results](../../experiments/cesnet-tls22/M4-Q-RESULTS.md).

M4-M1 achieved **208/208 exact query-vote trials**, 54/54 exact per-distance count checks, 10/10 exact index reconstructions, and 10/10 decode round trips. RRR saved 41–45% of index bytes versus plain streamed token bitmaps; class grouping added up to 7%. Streaming reduced memory by 57–62% versus the prior loader and accounts for about **79%** of the combined 73–78% query-RSS reduction. RRR adds 36–38% over streamed plain. The RRR path was roughly 70–140× slower than plain streamed bitmaps in the measured workload. Estimated 1.75–1.8× fixed-heap capacity is a linear extrapolation from 1M rows; 10M was not run. See [M4-M1 results](../../experiments/cesnet-tls22/M4-M1-RESULTS.md).

M1–M3 is a negative result worth preserving: for FS-B at 1M, 459 color classes miss the 448 threshold; color layout was 2.5% larger than packed, and 24/28 merges were padding-induced. Color classes are not the headline contribution. The CQF and MST are not implemented.

## Track B — Adaptive retraining (complementary, separate)

This track investigates PSI, replay equivalence, delayed labels, update policies and validation gates. Its components share the project’s Random Forest/PSI pipeline but do not import historical retrieval.

Completed evidence includes distributed PSI on a fixed EC2 suite (52/52 exact, with warm/cold timing differences); disk-backed replay that reproduces the tested 130-batch event stream; and an opt-in evidence precheck/validation gate. The replay prototype did **not** lower end-to-end peak RSS: 3,551 MiB disk-backed versus 3,242 MiB in-memory in the measured adaptive run. Full RF fitting and cumulative label materialization remain in memory.

Negative ML findings constrain the story. E2 Part A’s weighted/new Selfmite labels yielded only +0.4/+0.5 recall points against a five-point effect size; Part C found no held-out Benign2017 FPR improvement at matched known-family recall. Fixed-threshold FPR gains traded against recall. The validation gate’s fixed reference-set recall criterion covers known families, not unseen-family recall. These results do not prove all adaptation is useless; they do reject a broad claim that these tested update strategies reliably repair the tested shifts.

## Track C — Android historical similarity (exploratory application)

The unchanged 100-tree RF is paired with exact per-app maximum retrieval over categorical flows. Model 0 is spline recalibration; Model 1 adds global maximum similarity; Model 2 adds application-label lift through the existing logistic combiner. The 10K outer-query pilot also used inner cross-fitting, permutation controls, app-cluster uncertainty, cap sensitivity and a threshold-lowering control.

The exploratory results are small: Model 1 ΔPR-AUC +0.0115 [0.0046, 0.0182] over Model 0; Model 2 lift Δlog-loss −0.0038 [−0.0076, −0.0006] with capped reference, but not significant uncapped; Model 2 ΔPR-AUC +0.0062 [−0.0013, 0.0131] includes zero. Permutation p=0.010 asks whether true reference labels beat shuffled labels; it is not evidence of population generalization. Only 32 adware apps from nine families were available in training.

The pilot is recording-session confounded: 28/32 held-out adware captures shared a calendar recording date with a same-family reference (median nearest start 1.44 h). Time-window masking cannot identify actual sessions or isolate the RF training confound. The proposed detector-calibration external evaluation is **deferred**. Preserve the existing pilot; do not broaden the ML implementation or imply independent replication.

## Track D — AWS distributed execution (supporting; teammate-owned)

The AWS Rust system stages per-host physical shards, checks a common binary hash, runs persistent TCP workers and a coordinator, and records timing, memory, worker logs and outputs to S3. A separate Spark pipeline provides PSI and retrieval baselines. The latest x86-64-v3 Rust campaign reports 1,018 exact runs and 28–56× Rust B vs Spark on the same tuned comparison.

This is infrastructure and systems evaluation, not M4-M1 deployment. Existing AWS workers do not use class-grouped RRR. Raw AWS campaign records are in S3; the repository contains harnesses and summarized results. See [AWS Rust](../developer/aws-rust.md), [AWS Spark](../developer/aws-spark.md), and the [architecture status table](SYSTEM-ARCHITECTURE.md#architecture-status-table).

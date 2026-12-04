# System architecture and implementation status

**Historical research snapshot.** For the subsequently evaluated CESNET system, see the [architecture overview](../architecture/overview.md).

## Architecture at a glance

The repository contains multiple implemented research systems. Their juxtaposition in this snapshot does not mean they are wired into one production or evaluation pipeline.

```text
TRACK A — local exact retrieval (CESNET-TLS22 / Rust)
float flows -> fixed categorical bins -> value tokens
   -> [packed histogram | plain bitmaps + k-stop | M4-M1 class-grouped RRR]
   -> exact tie-inclusive scores / per-app maxima -> independent NumPy oracles
          |                                         |
          | M4-Q and M4-M1 local evaluation          +-- RRR not in TCP workers
          +-- local Rust tests and measurements

TRACK D — distributed execution (AWS; separate baseline arms)
staged shard manifests -> existing Rust A-D worker binary --TCP--> coordinator
                                                           -> exact merged votes
staged fixed PSI windows -> Spark workers -> integer-count reduce -> PSI
          (separate benchmark; not the retrieval coordinator)

TRACK B — adaptive replay / update experiments (separate offline Python path)
ordered replay + fixed RF + PSI/alarm -> delayed labels -> update policy/gate
       -> fit/validate candidate -> keep/accept (some milestones remain incomplete)

TRACK C — Android exploratory application (offline, not retraining)
unchanged saved RF + exact per-app maxima -> global score / app-level lift
       -> existing logistic regression combiner -> 10K pilot metrics
       (recording-session confound unresolved; external evaluation deferred)
```

Arrows indicate only the described within-track data flow. In particular there is **no** implemented edge from retrieval to PSI, from Android similarity to retraining, or from the M4-M1 RRR index to the AWS TCP worker system.

## Architecture status table

| Status | Component | What the repository/evidence supports | What it does not support |
|---|---|---|---|
| **Implemented and tested** | Packed categorical histogram (B), ordinary bitmap (C), color bitmap (D), and k-aware Ck/Dk retrieval | Exact tie/radius-inclusive votes on tested local and AWS workloads; independent oracles and Rust tests | Novel neighbour-search algorithm; colors are a demonstrated speed benefit |
| **Implemented and tested** | Local M4-M1 class-grouped RRR | Rust `rrr.rs`, `mantis.rs`, `stream.rs`, `mantis_bench`; two-pass streaming build, class/token layouts, heap/mmap query; app-max and exactness tests | Full Mantis: no CQF or MST; no production deployment claim |
| **Implemented and tested** | AWS TCP coordinator/workers for existing Rust A-D arms | Physical shard staging, exact wire summaries, coordinator merge, binary SHA checks, host and worker memory collection | M4-M1 RRR support in workers; current backend is not the M4-M1 index |
| **Implemented and tested** | AWS/Spark PSI experiment | PSI-only multi-host aggregation with integer histogram parity on the fixed suite | Distributed RF inference, combined KNN+PSI monitor, or adaptive training |
| **Implemented, with incomplete end-to-end claims** | Local disk-backed replay and adaptive gate components | Bounded staging prototype, ordered replay event equality on the tested trace, evidence precheck and update policies | Out-of-core plan creation and model fit; lower end-to-end memory; full alarm/cooldown/recalibration equivalence |
| **Implemented and evaluated independently** | Android exact per-app retrieval and fixed logistic combiner | 10K sampled nested pilot, permutation and threshold controls; capture metadata overlap analysis | External replication; robust predictive improvement; session-independent generalization |
| **Partially integrated** | AWS benchmark/deployment orchestration | One pinned binary copied and SHA-checked across hosts; manifest-based shards; S3 result prefixes and collection; worker liveness/memory monitoring | Fault-tolerant service, general cloud deployment product, M4-M RRR on TCP |
| **Partially integrated** | Validation-gated retraining | Evidence precheck, package constraints and held-out reference-set recall guard are implemented as opt-in research components | Proven quality-preserving selective update policy or statistical non-inferiority guarantee |
| **Proposed future integration** | Distributed RRR | Add RRR index build/load/query into per-shard TCP worker contract, with wire/oracle parity | Not currently implemented or measured on AWS |
| **Proposed future integration** | PSI + historical KNN for pre-validation | A possible offline screening signal to prioritize candidates/windows | Not implemented; no shared feature or decision interface |
| **Proposed future integration** | Historical similarity feeding retraining or data selection | Investigate if retrieval can support analyst prioritization after separate validation | No connection to current retraining decisions; not justified by Android pilot |
| **Deferred** | Android detector-calibration external evaluation | Protocol draft and metadata-only confound analysis exist | No freeze manifest, external predictions, or Stage 2 result |

## Component notes

### Track A retrieval path

The reference is quantized using fixed feature bins. Each nonmissing feature-value pair is a token; postings encode rows containing that token. Packed B accumulates exact per-distance histograms by row scan. Bitmap C combines token postings into bit-sliced counters, then extracts class counts by distance. Ck stops after the exact tie-inclusive cutoff for each k/radius request is determined. D refines tokens into shared classes, but in M4-Q it still adds a shared bitmap once per matching token, so it does not reduce additions. M4-M1 applies RRR-63 compression to token/class bitmaps and includes streamed construction and heap or mmap access.

All representations are compared for exact output against independent reference implementations; M4-Q reports vote counts, not ordered neighbor IDs. M4-M1 has its own exact app-max contract; it does not share the AWS TCP worker path.

### Track B update path

The implemented offline runner separates prediction-time state from delayed labels and candidate fitting. Its validation gate is opt-in. The known-family reference set can guard against recall regressions on its defined population; it does not certify unseen-family recall. Disk staging is not equivalent to a fully out-of-core adaptive system: cumulative label materialization, Random Forest fitting and validation remain in-memory.

### Track C similarity path

The saved Random Forest remains the baseline. Pilot fold RFs and reference folds yield per-query/per-app maxima, then `S_global` and app-label lift become inputs to the existing spline/logistic combiner. This is an offline exploratory analysis, not a new classifier architecture and not PSI/retraining integration. The detector-calibration check is deferred. Training-only freeze helpers and synthetic tests from the earlier Stage 1 proposal remain in the source tree, but the freeze was interrupted before a complete manifest or pilot recompute was produced; any partial run files are local-only and are not evidence of a frozen evaluation. No external-check stage was authorized or run.

### Track D distributed path

The Rust TCP coordinator receives exact worker summaries over the existing wire protocol; workers load already staged physical shards and build/use the existing A–D retrieval backends. Separately, Spark reduces PSI counts and has its own retrieval baseline. The AWS Rust campaign records binary consistency and data/result manifests, but it does not contain the M4-M1 `rrr_classes` arm. That remains local CESNET evidence.

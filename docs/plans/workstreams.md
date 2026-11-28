# Workstreams and implementation prompts (2026-11-28)

Priorities and rationale: [research-roadmap.md](research-roadmap.md). Git sequence: [upstream-integration-plan.md](upstream-integration-plan.md).

**Rules for every workstream:**
- **Data:** never set `CSE542_ALLOW_FINAL_TEST`. Respect the admission rule (a 4 GiB reserve plus the stage's estimate). Ask before heavy benchmarks.
- **Git:** stage files by explicit path; never `git add -A`. No force-push and no history rewrite. Push only to `upstream` `experiment/*` branches, and only when approved.
- **Docs:** update the owning doc in the same change (AGENTS.md). Use unique output paths.

## Dependency graph

```
W0 Git consolidation (sync → PR0 → PR1 → PR2 → PR3 docs)
 │   (repository housekeeping; every workstream branches from main once W0 lands,
 │    or from the listed SHA before that)
 ├─> WC Android external check   (deferred; session-overlap report complete)
 ├─> WR Retrieval measurement    (E-A1 head-to-head, E-A2 profiling: base 6a320ca)
 │     WC and WR share rust/flow_index/src/{mantis,rrr}.rs: WC must not edit Rust;
 │     WR must keep the on-disk format and app_max_batched unchanged
 ├─> WB Adaptive track           (E-B1 item 3 core → E-B2 selective updating; Python only; base 2c10339 or main)
 └─> WA AWS (teammate)           (independent; existing harnesses on 2c10339; no M4-M dependency)
```

**Shared data:**
- WB, WC and WR all read training-group flows.
- Detector-calibration labels: used by WB recalibration. WC has no approved external evaluation.
- v3 replay: WB workload only.

**Independence:** WA, WB and WR can proceed in parallel in separate worktrees. WB's E-B2 waits for E-B1. WR's decoder work (H-B2) waits for E-A2.

| | WA AWS | WB Adaptive | WC Android | WR Retrieval |
| --- | --- | --- | --- | --- |
| Owner | Teammate | Local (track B) | Local (track C) | Local benchmark owner (track A) |
| Branch | `experiment/aws-followups-2` | `experiment/adaptive-item3-core` | `experiment/hsim-external-check` | `experiment/retrieval-fixed-budget` |
| Worktree | teammate's own | `../wt-adaptive` | `../wt-hsim-external` | `../wt-retrieval` |
| Base | `2c10339` | `main` after W0, else `2c10339` | `200163d` | `6a320ca` |
| Files owned | `scripts/aws_*`, `spark/`, `docs/developer/aws*.md` | `experiments/bounded_replay.py`, `pipeline/update_strategies.py` (gated arm), tests, `docs/developer/bounded-replay.md`, `docs/plans/local-parallel-replay.md` | `experiments/android-historical-similarity/**` (new files only in `hsim/`), the plan doc | `experiments/cesnet_tls22_*`, `experiments/cesnet-tls22/**`, new Rust feature-gated counters only |
| Shared interfaces (do not break) | coordinator protocol, `flow_distributed` CLI | `pipeline/update_policies.py`, `validation_gate.py`, drift detector | `mantis_bench appmax` CLI, `hsim/*` public functions | IndexFile format, `Layout`/`Grouping`, `IndexView::app_max_batched`, `mantis_bench` output fields |

---

## Archived prompt WC: Android external exploratory check (deferred)

The [metadata-only session analysis](../../experiments/android-historical-similarity/evidence/freeze_20261128/session_overlap.md) is complete. The remaining prompt is a historical proposal, not authorization to freeze or run an evaluation.

```text
Context: repository cse542 at upstream branch experiment/offline-historical-similarity (200163d). Create
worktree ../wt-hsim-external on new branch experiment/hsim-external-check from 200163d. Read
experiments/android-historical-similarity/{README,IMPLEMENTATION,RESULTS,EXTERNAL-CHECK-PROTOCOL}.md and
docs/plans/offline-historical-similarity.md first. Python venv ~/.venvs/cse542-retrieval (sklearn 1.7.2);
Rust binary ~/data/android-hsim/rust-target/release/mantis_bench (sha256 11fc950a…; no Rust changes).

Goal: implement and run the protocol P18-P30 exactly. Keep the original RF unchanged
(results/app_disjoint.joblib). Reuse the existing Combiner, select_tau, lift, similarity, metrics and
cluster_bootstrap functions unchanged. No new combiner, classifier, TAGE, full OOF, AWS, or coupling to PSI
or retraining. Never set CSE542_ALLOW_FINAL_TEST.

Stage 1 (no detector_calibration access):
 1. scripts/session_overlap.py: metadata-only regeneration of protocol §1 tables (W in {0,30,120,360},
    AM/PM-conservative placements = written date + time-of-day mod 12 h + {0,12 h}); commit its output.
 2. hsim/external.py: (a) column splice for cap = min(d_a, C) from stored capped/uncapped maxima;
    (b) app x app exclusion mask applied as NaN before global_max/hits (fold-level prior unchanged);
    (c) pooled 10,000 outer rows from the stored pilot folds; (d) a fit-blocker context manager.
 3. scripts/freeze_external.py: loads only 'training'; recomputes the pilot under cap=min(d_a,C) and under
    the W=120 mask (report next to published numbers); selects one tau per variant/mask (groups = outer
    folds); fits Models 0/1/2; precomputes 100 permutations; fits Quantizer on all training flows; builds
    plain capped/uncapped 579-app indices with RustBackend.build and keeps them; records thresholds;
    hashes everything into freeze_manifest.json (P28). Assert no non-training app anywhere.
 4. tests/test_external.py (synthetic): splice == per_app_max_numpy on a min(d_a,C) reference; mask ==
    brute-force column removal; freeze determinism; eval refuses without manifest/hash; blocked fits raise;
    isolation violations raise.
 STOP: commit stage 1 locally, show the owner the session tables and the freeze manifest summary, and wait
 for explicit approval before stage 2.

Stage 2 (once, after approval):
 5. scripts/external_check.py: verify manifest hash and one-shot marker; load detector_calibration with the
    guarded loader; all 410,611 flows; bin with frozen Quantizer; saved RF probabilities; plain-backend
    queries in chunks; features at frozen tau; frozen combiners; save + hash predictions BEFORE metrics;
    then metrics, package-cluster bootstrap (1,000), permutations, capped vs uncapped, W=120 masked arm,
    threshold control (declare degenerate if t'=0.50), per-family and session-stratified tables.
 6. Write a RESULTS.md section using only P26/P30 wording; update docs/index.md row and the plan checklist.

Acceptance: all existing tests pass (python -m unittest discover -s tests; drift_detection/test_drift_psi.py;
HSIM_RUST_BIN=… python -m unittest discover -s experiments/android-historical-similarity/tests); new tests pass;
memory guard respected (Python peak < 2 GiB expected; RF 1.24 GB freed after scoring); one look only.
Completion: stage-2 results committed with manifest hash, predictions hash and the disclosures in protocol §3.
```

## Prompt WR: retrieval fixed-budget comparison and profiling (track A)

```text
Context: worktree ../wt-retrieval on new branch experiment/retrieval-fixed-budget from 6a320ca. Read
experiments/cesnet-tls22/{PLAN.md, M4-Q-RESULTS.md, M4-M1-RESULTS.md, M4-M1-RUST-PLAN.md} and
docs/plans/research-roadmap.md §2-3. Runs happen in the existing Colima VM via
experiments/cesnet-tls22/run_in_vm.sh; data in ~/data/cesnet-tls22 (outside Git). Ask before every heavy run.

Goal E-A1 (primary): answer "at a fixed memory budget, which exact representation minimizes offline batch
time?" on CESNET 1M rows, FS-A and FS-B. Arms: 4-bit packed rows (B histogram) loaded through the existing
streaming path or an equivalent bounded loader that does NOT keep the decoded input matrix; streamed plain
bitmaps (plain_tokens / Ck); class-grouped RRR at batch 8. Same queries (first 1,500 eval), same oracle
(M4-Q NumPy votes and cells), same cgroup caps spanning each arm's resident size (e.g. FS-A 10/12/16/20 MiB;
FS-B 40/48/56/64 MiB), heap and mmap where supported. Report total batch wall time, VmHWM, RssAnon/RssFile,
major faults and refaults, >= 3 interleaved repetitions in one quiet period. If a packed streaming loader is
needed, add it additively (no change to existing arms or defaults) with exactness tests.

Goal E-A2 (measurement only): (a) mantis_bench appmax --batch {8,64,256,1000} on the Android all-rows
reference (H-B3a; predicts >= 10x q/s at batch 1000, RRR/plain <= 5x); (b) predicted decode share from the
measured sequential decode rate and per-query token-group unions (H-B1a). Only if >20% unexplained: Instant
counters behind a new cargo feature (decode_ns, count_ns, pass2_ns, decoded_words). Decoder changes (H-B2)
only if decode share >= 80%, in-memory only, bit-identical output, and owner approval.

Constraints: on-disk format frozen (BLOCK, SAMPLE, CLASS_BITS, colex order, CHUNK_ROWS, header/section order);
IndexView::app_max_batched and mantis_bench output fields unchanged; no CQF, MST, LSH, Spark, distributed RRR,
or new representation beyond the bounded packed loader. Tests: cargo test --release --locked --offline (all,
incl. tests/mantis.rs and tests/appmax.rs), python -m unittest discover -s tests, drift tests.
Completion: a results file experiments/cesnet-tls22/M4-B-RESULTS.md (fixed-budget frontier table + profiling
verdicts with go/no-go), evidence under experiments/cesnet-tls22/evidence/, and roadmap §3.1 updated.
```

## Prompt WB: adaptive milestones core and selective updating (track B)

```text
Context: worktree ../wt-adaptive on new branch experiment/adaptive-item3-core from upstream main (after W0)
or 2c10339. Read docs/plans/scalable-adaptive-replay.md (MVP correctness gates), docs/plans/local-parallel-replay.md,
docs/developer/{bounded-replay.md, validation-gate.md, alarm-policy.md}. No retrieval, similarity or AWS code.

E-B1 (item 3 core): in experiments/bounded_replay.py replace the hard-coded ScheduledPolicy with the existing
policies (AlarmPolicy with cooldown from pipeline/update_policies.py), make the monitor recalibrate after an
accepted update (DetectorMonitor.model_changed semantics), and read cumulative labels in chunks. Write a short
preregistration note first (equivalence fields per batch: row IDs, label release, model/reference versions,
predictions, alarms, gate reasons, decisions; the memory claim excludes the in-memory RF fit). Add synthetic tests:
accepted update, cooldown, alarm then recalibrate, labels delayed across an update. Then ONE paired real run
against experiments/alarm_policy_comparison.py (about 2 x 9 min, about 4.2 GiB; ask first). Any mismatch is a
failure to report, not a performance result.

E-B2 (after E-B1, needs team-approved margins): add a gated arm to pipeline/update_strategies.py; compare frozen,
scheduled full, alarm full, gated, unconditional on all released labels and on the gate's non-validation subset;
report fits avoided, insufficient-evidence vs validated rejections, time and cost; expected outcome "stays frozen".
Do not implement the detector-calibration recall reference set (it is the track-C external-check group).
Tests: python -m unittest discover -s tests; drift tests. Docs: bounded-replay.md, local-parallel-replay.md,
validation-gate.md, roadmap §3.2.
```

## Prompt WA: AWS follow-ups (teammate-owned; for the teammate to adapt)

```text
Context: existing harnesses on origin/main 2c10339 (scripts/aws_rust_bench.sh, spark/, docs/developer/aws*.md,
docs/plans/aws-followups-handoff.md). Do not redesign the coordinator or protocol; no distributed RRR or
mantis_bench; no similarity code on AWS.
1. S3 collection audit (read-only): list archived prefixes; compare file counts and checksums with trials.jsonl and
   failed_epochs.jsonl; record any gaps (the sync step currently swallows errors with `|| true`).
2. Single-host build-flag ablation: one m7i-flex.large, direct mode, certified 30K real reference, arms B/C/Ck,
   default vs RUSTFLAGS="-C target-cpu=x86-64-v3", 3 interleaved repetitions; label every table with its build.
3. Memory attribution with existing tools: relabel archived VmHWM as whole-process peak dominated by input decode;
   optionally per-phase peaks via native_bench --features profile-alloc.
4. Real 60K reference only after a team decision (the local draw mixes reference and calibration roles and scans
   the shared parquet).
Reporting: >30K is replicated systems load; no Bw on replicated data; medians with min-max; raw records on S3 with
checksums; estimated cost under $2.
```

## Prompt W0: Git consolidation (repository owner; every step approved separately)

```text
Follow docs/plans/upstream-integration-plan.md §3 exactly. Pre-flight: install and authenticate gh; git fetch
upstream origin; verify SHAs (upstream/main 1ceaf1b, origin/main 2c10339, 60dc3ad, 6a320ca, 200163d); query
branch protection. Step 0 archive branches; step 1 fast-forward sync (plain push, rejected unless fast-forward, or
merge-commit PR); PR0, PR1 (call out fdea671 with --remerge-diff), PR2, PR3, each with --base main,
--merge --match-head-commit <sha>; run the listed tests before each merge; never squash, rebase, force-push or
delete branches. Stop and report after each step.
```

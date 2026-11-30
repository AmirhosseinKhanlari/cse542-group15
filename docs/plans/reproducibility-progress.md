# Release candidate v2: progress log (durable; read first when resuming)

Branch `final-candidate-v2`, created 2026-11-30 07:45 UTC from `origin/main` **`22f430d`** (tag
`report-ready-20261130`, the report-ready baseline; `main` stays unchanged until final acceptance).

Scope (owner plan, 2026-11-30): uv migration → README → AWS reproduction run-002 and run-003 → three-way comparison
→ merge only if every acceptance criterion passes. Constraints: cumulative AWS spend ≤ $35 (≈ $2.42 used by the
original campaign); deadline Mon 2026-11-30 20:00 EST; never modify `final-evaluation/v1` or `v2`; no new algorithms
or experiment arms; no force-push.

| Time (UTC) | Phase | Event | Commit / run id |
|---|---|---|---|
| 07:45 | 1 | report-ready `main` pushed and tagged (`report-ready-20261130`) | `22f430d` |
| 07:45 | 2 | candidate branch created | `final-candidate-v2` @ `22f430d` |

## Resume

1. `git checkout final-candidate-v2 && git pull --ff-only`, then read this log bottom-up.
2. Active AWS runs, if any, are listed above with their run ids. Status:
   `configs/final-experiments/tools/resume_final.sh status`-style commands are in the campaign section below.
3. Never relaunch a run id listed here; never write to `results/final-evaluation/`.

## Status at 07:55 UTC: paused (session usage limit); nothing running on AWS

Done:
- Phase 1: `origin/main` = `22f430d` (tag `report-ready-20261130`): final evaluation, `docs/results/`, both handoffs,
  v2 package referenced, and consolidated teammate branches (bitmap-knn incl. bitmap-index and knn, mst-color-index,
  feature-set-comparison, cesnet-tls22-evaluation). `data-cleaning-v2` is intentionally not merged (see the results
  handoff §10).
  - Tests: 617 run; the only non-passing tests are the known pre-existing or environmental ones (aws_contract ×2,
    m4_arms, retrieval_scaling ×2 local-memory, Spark ×2, which pass in isolation); drift_psi 20/20.
- Phase 2: this branch, baseline `22f430d`.

Phase 3 inventory (findings; nothing changed yet):
- Requirements files: root `requirements.txt`, `configs/runner/requirements-guest{,-m6}.txt` (used by every submission
  via `environment.requirements` → `scheduler/plan.py` → `scheduler/envs.py` pip install), `experiments/requirements-
  {faiss,flow-retrieval}.txt`, `spark/requirements-spark.txt`, `data-cleaning/requirements.txt`,
  `experiments/aws-mantis-integration/requirements.txt`, `experiments/cesnet-tls22/shared/requirements-guest.txt`;
  `envs/final-analysis/` (uv). There are about 45 doc and config references; `experiments/pipeline-runner/evidence/**`
  is historical and must not be edited.
- The original guests recorded only top-level versions (Python 3.12.3, numpy 1.26.4, pandas 2.3.3, pyarrow 23.0.1,
  scikit-learn 1.7.2, scipy 1.15.2, tables 3.11.1, joblib 1.6.0, psutil 7.2.2, PyYAML 6.0.2): **transitive versions of
  run 1 are unknown** (provenance gap to document).
- The lazy-import check needs redoing with plain grep (`git grep -E` with `\b` returned nothing, which is not
  trustworthy).

Next steps (planned design):
1. Root `pyproject.toml` + `uv.lock`:
   - core = the guest pins above;
   - groups `aws` (boto3/botocore 1.44.13), `faiss` (faiss-cpu 1.12.0), `spark` (pyspark 4.0.1, py4j 0.10.9.9),
     `analysis` (matplotlib 3.9.4), `lightgbm`, `dev`;
   - `constraint-dependencies` for packaging 25.0;
   - fold `envs/final-analysis` into the root and update the references in `docs/results`, the handoffs and
     `resume_final.sh`.
2. Scheduler:
   - submissions declare `environment: {uv_groups: [...]}`;
   - `plan.build` derives the exact pins with `uv export --frozen --no-hashes --no-emit-project`, evaluating markers
     for linux x86_64 / CPython 3.12;
   - guests keep venv + pip;
   - `ensure_env` records `pip freeze` into the job record.
   - Keep `requirements:` support for archived submissions.
3. Archive provenance files to `configs/archive/environments/` (header: not an installation source); delete the
   others; update references.
4. README rewrite; clean-install + per-group verification; full suite; compare test inventories (baseline: 617).
5. Only then: reproduction configs with `s3_prefix: results/reproducibility/run-002` (unique run ids).
   - Estimate ≈ $2.4 and ≈ 3 h wall per campaign; vCPU 26 + Spark 10 staggered (quota 32).
   - Check credits first.
   - Run 2, then the gate, then Run 3, then the comparison, then acceptance; merge only if everything passes.

## Phase 3–5 log (resumed 07:41 UTC)

| Time (UTC) | Phase | Event | Commit / run id |
|---|---|---|---|
| 07:50 | 3 | uv migration committed: root pyproject.toml + uv.lock, opt-in groups, lazy backends, archived requirements, README | `73d952b` |
| 07:55 | 3 | clean clone: core-only install has no faiss/pyspark/boto3/matplotlib/lightgbm; final cells E1 B0 and E5 B4 complete+verified in it; every group installs alone (lightgbm needs libomp on macOS, verified on Linux) | `73d952b` |
| 07:58 | 3 | full suite 626 = 617 + 9 new; one new error (env --base-python parsing) fixed; remaining non-passing = baseline set | `5929f9e` |
| 08:00 | 5 | run-002/run-003 configs + protocol (acceptance criteria fixed before results); v2 tables regenerate byte-identically from archived artifacts | `5929f9e` |
| 08:00 | 5 | **EC2 preflight launched** (uv bootstrap check; smoke plan, 1 worker, max $1.0, guest deadline 09:16) | `repro-preflight-202611300800` |
| 08:10 | 5 | preflight **passed**: 10/10 outcomes as expected (7 verified, OOM probe, 2 B1k refusals by design); job records carry pip freeze (48) + lock sha; cleaned up | `repro-preflight-202611300800` |
| 08:11 | 6 | tag **`repro-launch-v2` = `dc335cc`** (launch commit for Runs 2 and 3) | `dc335cc` |
| 08:11 | 6 | first launch attempt refused by the launcher (driver left a `.venv` symlink in the launch worktree); nothing reached AWS; driver fixed | branch tip |
| 08:13–08:16 | 6 | **Run 2 launched** (budget gate: 2.60 spent + 9.40 worst case = 12.00 of 35): `run002-systems-202611300811`, `run002-retraining-202611300812`, `run002-p1-202611300814`, `run002-retrieval-202611300815`; Spark queued until 10 vCPU free | `dc335cc` |

Run 2 commands: `SPENT=<usd> configs/reproducibility/campaign.sh run-002 status|launch-spark|collect|analyze`
(state in `results/reproducibility/run-002/runs.txt`; launch records in `~/projects/cse542/cse542-repro-launch/results/aws-runner/`).
| 09:51–10:07 | 6 | Run 2 systems (68 / 6 env / 7 OOM), retraining (71 / 14 OOM / 3 refused / 5 blocked / 1 env) and Spark (2/2) terminal: outcome counts identical to Run 1; collected (hash-verified) and torn down; Spark launched 09:52 (`run002-spark-202611300951`, gate 6.30 of 35) | `dc335cc` |
| 10:20 | 8 | partial Run 2 vs Run 1 (209 of 250 cells): tier A 904/904 identity checks equal; **tier B 168/168 prediction digests identical** (incl. all retraining, gate and oracle arms); tier C 209/209 outcomes identical. Tier D: 23 of 2,182 comparisons > 25%; timing median abs. deviation ≈ 4%, memory ≈ 0.1–0.2%. Every flagged cell runs on one of three instances with a systematic per-instance shift (retraining w2 +14%, w3 +16%, systems w3 −5% median throughput; others within ±4%), same CPU model, no throttling: **host-level variability of fresh m7i-flex instances, not a regression** (predictions identical). | analysis |
| 10:31–11:01 | 6 | Run 2 retrieval (43/43) and P1 (18 / 9 env / 3 refused) terminal; all collected (hash-verified), torn down; 0 live instances | `dc335cc` |
| 11:34 | 6 | Run 2 analysis: audit 0 flagged, 15/15 identity; CAL d1 reconstructed independently (same quantiles, byte-identical validation); cost ≈ $2.30 (18 instances, 27.8 node-hours) | |
| 11:40 | 6 | **Run 2 accepted** vs Run 1: tier A 1,256/1,256; tier B 175/175 prediction digests identical; tier C 250/250 outcomes identical; tier E 96/96 claims unchanged; PSI+kNN tables byte-identical; tier D 42 flags explained (per-instance host variability; sub-second build/load timings) | `compare-run1-run2` |
| 11:36–11:39 | 7 | **Run 3 launched** from the same tag (`dc335cc`; gate 4.80 + 9.40 = 14.20 of 35): `run003-systems-202611301134`, `run003-retraining-202611301135`, `run003-p1-202611301136`, `run003-retrieval-202611301137`; Spark after systems | `dc335cc` |
| 13:22–13:28 | 7 | Run 3 retraining and systems terminal (outcome counts identical to Runs 1 and 2); collected, torn down. Spark launched 13:23 (`run003-spark-202611301322`, gate 8.30 of 35) | `dc335cc` |
| 14:09 | 7 | **Infrastructure failure 1:** `run003-spark-202611301322`: all 5 instances shut themselves down in bootstrap; console: Ubuntu mirrors 503 / connection failed (13:23–13:28), apt exit 100, no logs uploadable. Same bootstrap succeeded everywhere else. | — |
| 14:09 | 7 | **Infrastructure failure 2:** `run003-retrieval-202611301137`: 42 verified, last queued job `R3-2000000-B-cap512` `not_run_deadline` (runtime limit 2 h + 45 min reserve exceeded the remaining timebox on a slightly slower host; it takes 32 s; Runs 1 and 2 reached it just in time) | — |
| 14:12 | 7 | Recovery (one per deployment, same tag `dc335cc`): Spark relaunched `run003-spark-202611301411b`; retrieval resumed `run003-retrieval-202611301412r` (`RESUME_FROM` the 42 verified). Failed Spark resources torn down; marked superseded in `repro_compare` | `dc335cc` |
| 14:43 | 7 | Run 3 P1 (18 / 9 env / 3 refused), Spark relaunch (2/2) and retrieval resume (42 imported + 1 verified) terminal; all Run 3 cells final | `dc335cc` |
| 15:09 | 7 | Collection slow (≈ 25 min): `campaign.sh collect` re-ran `collect --full` (full re-download) and re-hashing for already-collected deployments on every pass. Healthy, not stuck; completed: every Run 3 deployment hash-verified | — |
| 15:15 | 7 | **Cleanup bug found and fixed:** `scheduler.aws` reads its ledger relative to the code it runs from; the driver ran cleanup from the main tree while the launch records are in the launch worktree, so expiry schedules were not deleted (32 left; no compute running, the Lambdas were already gone). Driver now runs from the worktree; cleanup re-run for all 12 Run 2/3 deployments: 0 schedules, 0 Lambdas, 0 instances, 0 volumes | branch tip |
| 15:20 | 8 | Analysis tools keep each job's best outcome across a deployment and its resume (verified > imported / not-run) | branch tip |
| 15:20–16:30 | 8 | Run 3 analysis: audit COMPLETE, 0 flagged. Three-way comparison (`results/reproducibility/compare-all`, 0 missing cells): tier A 1,256 checks, 0 failures, 1 frontier flip (R3 2M FS-B cap128 `packed`: killed in Runs 1–2, completed in Run 3; protocol tier C exception, now applied to nested R3 arms by `nested_frontier`, unit-tested); tier B 175/175 digests identical in all three; tier C 250/250; tier D 298/3,395 flags > 25% (297 timing: per-deployment host variability on the same CPU, steal ≈ 0; 1 memory: page cache charged to the job cgroup, process RSS identical); tier E 96/96 claims unchanged | branch tip |
| 16:00 | 8 | **Cost correction:** the never-collected failed Spark run had no `finished_at`, so `final_costs` used "now" (10.97 node-hours, $1.00). Its instances shut down at 13:28 UTC (console logs). `final_costs --ended RUN=TIME` adds an evidence-based upper bound (13:30Z): $0.05. Run 3 = $2.53 (30.65 node-hours). Cumulative: Run 1 $2.42 + preflight $0.03 + Run 2 $2.30 + Run 3 $2.53 = **≈ $7.28 of $35** | branch tip |
| 16:30 | 9 | `docs/results/10-reproducibility.md`, `tables/repro_*.csv`, `figures/repro_variability.png` (family × metric heatmap); executive summary, artifact index, docs index, README updated | branch tip |
| 17:00–17:40 | 10 | Final documentation pass (no AWS): FS-B packed vs ck-stream convergence (measured) and projected parity near 9M rows (extrapolated) in `03` + `tables/r12_fsb_convergence.csv`; job-level 250/250 vs nested-arm 214/215 clarified in `10` and the executive summary; cross-campaign ranges in the report-writing guide + `figures/repro_headlines.png`; test-suite status in `07`. Test-only fixes: Spark JVM event-log leak (order dependence), stale pre-registration expectation, gang helpers / sourced lib in the AWS contract test. Remaining known failures: `runner-guest.sh` mode bit, 2 memory-admission refusals. Links: 324 checked, 0 broken | branch tip |

# `research/adaptive-psi`: can a monitor alarm less often without missing useful changes?

**Future implementation; no launch authorization.** Branch from corrected `main` after independent review
and merge. Start with [E5](../results/04-retraining.md) and the [raw-evidence ledger](../reviews/correction-ledger.md).
The operational problem is that B3 used all 14 S0 refits and suspended on three S1 folds. It is not yet known
whether changing the PSI reference solves either problem. A detector that stops alarming because it learns
the injected shift immediately could look quiet while becoming less useful.

## 1. Diagnose before changing the detector

Use the verified **passive, unchanged-model** traces for signal attribution: S0 `e6-scalability-b0-b1`
arm B1 on the 1M-flow `cesnet-final-s0` workload (2,003 batches; repeat 0 cell `B1-944e8f0bab43`); S1 Rk
`events.jsonl` cells `Rk-615d0042125c` (fold 0), `Rk-9890419c66fb` (fold 1), `Rk-398ae241a359`
(fold 2), `Rk-78c31b24b24e` (fold 3) and `Rk-6479b16e8b28` (fold 4). Rk S1 stays model version 0
and records every alarm bit; B1 was not run on S1. Do not substitute updated B3 traces for this attribution.
For S0 policy screening, replay the recorded B3 alarm and label-release trace to reproduce its 14 eligible
requests. For S1 screening, apply policies to the passive Rk alarm bits and matching released-label schedule;
this is an unchanged-model trace simulation, not observed active-policy quality. Report observed B3 active
trace separately and segment at suspension because its model no longer follows the unsuspended counterfactual. Group by workload, day, model version, before/after injection
and suspension. Tabulate `alarm_psi`, `alarm_uncertain`, overlap, `alarm_flag` and union (do not sum marginal
counts). Reconcile with recorded alarm totals. Report episode lengths and gaps; separate raw alarms, eligible
requests, no-label skips, cooldown blocks, post-HOLD suppression, fits and deployments. For S0 use “no
injection”, not “known stationary”.

Check four alternatives: TRAIN reference differs from STREAM; CAL/HOLD null-window sampling misses contiguous
day effects; a changed model shifts uncertainty; dense alarms plus the policy's cooldown/suspension create
the update pattern. Compare per-feature PSI and uncertainty readings before and after each swap and on B1's
unchanged model. Compare the same null sample size, day mix, overlap and contiguous-vs-sampled windows.
The reviewed **active B3** S0 traces have 307 PSI alarms and 451/458/496 uncertainty alarms (seeds 42/43/44).
The selected passive **B1** S0 repeat-0 trace has 307 PSI alarms, 429 uncertainty alarms and 729 combined
alarms. These are different monitor/model paths; do not merge those counts. The B1 exclusive PSI contribution
is 300/729 (41.2%); the active B3 PSI-only contributions are 298–302 of 749–798 combined alarms (37.8–39.8%).
Attribution is not causation. It leaves room for reference-policy changes but does not show they help; calculate
exclusive/joint counts on the correct passive traces and stop the reference experiment if they cannot meet
the prespecified practical target.

## 2. Implementation contract and controls

**Order for Copilot:** attribution → cheap policy replay → at most one shortlisted policy with actual refits
and matched controls → separately authorized reference or suspension study. The following numerical settings
are proposals for Opus to ratify before implementation, not retrospective success criteria.

After the correction merge, run `git fetch --no-tags origin main`, verify the reviewed correction is present
in `origin/main`, then `git worktree add --no-track -b research/adaptive-psi ../cse542-adaptive-psi origin/main`.
Record the base SHA. Put new settings in `configs/research/adaptive-psi/` and the cheap trace driver in
`experiments/adaptive_psi_policy.py`. Copy workload/model/label settings from `configs/bench/final/e5-trigger-s0.yaml`
and `configs/bench/final/e5-retraining-s1.yaml`, not their output paths. Use the original S0 model seeds
42–44 and S1 seed 42 per fold. Recover `run.json` and `events.jsonl` via
`s3://cse542-g15/results/final-evaluation/v2/manifests/inventory.csv`; raw prefix
`s3://cse542-g15/results/pipeline_runner/`. For actual replay require the pinned XS, matching workload manifest
and reference/model identities from `run.json`.

### Cheap policy matrix (no new reference, classifier or threshold)

First replay PSI-only, uncertainty-only and original union on the **same** batches; report exclusive, joint,
other-flag-only and no-alarm counts. On each fixed trace simulate these policies; simulations estimate
opportunities, **not counterfactual quality** after different fits.

| Policy | Evidence at batch `t` | Minimum gap since last fitted attempt | Minimum newly released training rows |
|---|---|---:|---:|
| Original B3 | original combined alarm bit now | original 0.5 day | 1 |
| Longer cooldown | same | 1 day; 2 days (two arms; operational controls only) | 1 |
| Consecutive | last 3 batches all alarmed | 0.5 day | 1 |
| Rolling accumulation | ≥3 of last 5; **also** 5/5 and 8/10 at 0.5-day gap | no extra gap for ≥3/5; 0.5 day for 5/5 and 8/10 | 1 |
| Accumulation + cooldown | ≥3/5, 5/5 or 8/10 | 0.5 day; 1 day (two arms) | 1 |
| Label evidence only | alarm now | 0.5 day | 5,000 |
| Accumulation + label evidence | ≥3/5 | 0.5 day | 5,000 |

Resolve day durations with the existing `days_to_batches` rule. A raw alarm is the monitor output, independent
of policy state. A **fit request** is *eligible* only if the policy's evidence rule is met, cooldown since the
last fitted attempt has expired, the label floor is met, and the original admission/suspension safety guard
allows an attempt. Count one eligible request immediately before calling the updater. Cooldown blocks,
insufficient-label alarms, HOLD-suppressed alarms and eligibility refusals are separately logged, not included
in the eligible count. B3 recorded 26–27 legacy opportunities per S0 run, of which 12–13 had no new labels;
its count of eligible fit requests is 14 per seed.

“Newly released training rows” means distinct row UIDs that have become available to the candidate updater
since the last **fitted attempt** (since stream start for the first), after the arm's existing training-view
rules, data selection/cap and validation withholding are applied. Exclude initial TRAIN rows, duplicates,
validation rows only where the arm withholds them (B4/B4u); B3 uses its actual `available()` training view,
which includes the 30% validation partition. Exclude evaluation-only and not-yet-released rows. The number
must be computed from release events/label-store views, not labels `y`, model outcomes or predictions. A
fitted attempt resets the count even if rejected; a no-label skip/precheck that fits nothing does not.

Require full persistence windows; reset the alarm window only after a fitted attempt and begin gathering
fresh alarm bits on the next batch, including during cooldown. Do not reset at day boundaries or on a rejected
precheck. In `pipeline/kernel/coordinator.py:Coordinator._step`, release precedes
`policy.opportunity(t,signals)`. Pass only the derived integer count to a new policy after release; keep the
legacy signature working and do not pass labels to `monitor.observe`. Use `done` and updater `last_fitted` in
`pipeline/kernel/adapt.py`; log overlapping reasons and the mutually exclusive final disposition without
double-counting requests. See `pipeline/kernel/contracts.py`. For the S0 occupancy ceiling, maximum feasible
fits are computed as the longest sequence of batch indices that satisfy the minimum gap and the label floor
since the preceding fit (first request measured from stream start), over the common post-delay interval,
without requiring an alarm. Greedily taking the earliest feasible index maximizes this count because label
availability is monotone. Report actual eligible requests / that ceiling per seed; state the interval endpoints.

Score two distinct S1 outcomes on the passive Rk trace and policy replay:

- **Detection delay:** first raw combined alarm at or after injection onset; success means an alarm no later
  than 72 batches after onset. This is not a fit and does not imply useful labels are available.
- **Useful retraining response:** first **eligible fit** at or after onset + 72 batches (the configured label
  delay). Apply original unsuspended B3's alarm/cooldown policy to the same passive Rk trace and released-label
  schedule as the comparator; do not compare the candidate's passive-trace fit to a suspended B3 observation.
  On each admitted fold, shortlisted policy response must be no more than 72 batches later than this unsuspended
  B3 policy replay. Report actual B3 active fits and suspension separately. Report onset, first raw alarm,
  label-availability batch, first eligible fit and difference to B3 independently. A fit before onset+72 is not
  a successful post-onset response.

For cheap-trace screening require both (a) ≥30% fewer eligible S0 fit requests than original unsuspended B3
on **each** seed and (b) ≤75% of maximum feasible fit count under each seed's gap and label-release
constraints on **every** S0 seed. Apply both gates before ranking; do not choose a fallback that fails either.
Opus replay found no existing row passes both on all seeds (consecutive-3 passes only seed 42). The 1-day
cooldown remains an operational comparator only: it uses 7/7 feasible fits (100% occupancy), so it cannot be
selected for timing. Add `5 of 5` and `8 of 10` rolling alarm policies, each with a 0.5-day gap; these were
specified after inspecting traces, so results remain development evidence; Opus's replay found each makes 4–6
S0 fits and 10–13 S1 fits. Keep consecutive-3, ≥3/5, and their cooldown combinations. If multiple policies
pass, shortlist the one with lowest maximum S0 occupancy, then
fewer median eligible S0 requests, then table order. If none pass, report “no timing-shortlist policy” and
stop the timing comparison; do not weaken the gates. These are opportunity screens only, not counterfactual
quality. Reusing these weeks is development; reserve a new period before claiming generalization.

### Equal-count test of timing, before reference adaptation

Retain original B3 and daily B2 as operational baselines. For the shortlist also run two controls per
workload/seed: (1) **evenly spaced** `k` fits near midpoints of `k` equal eligible-time intervals;
(2) **random matched** `k` fits, timing seeds 0,1,2. `k` is the candidate's realized fitted count, not alarm
count. Match training-label floor, gap, release availability, admission, refit procedure and model seed.
Use `BatchSetPolicy` / `random_matched`; for extra label constraints use only the release plan, never
evaluation outcomes. Pick the feasible scheduled tuple minimizing summed absolute displacement from midpoints
(ties lexicographically earlier). Draw uniform gap-feasible random schedules, reject those failing the label
floor, cap at 1,000 draws/seed; otherwise mark untestable. Never silently shrink the gap or change `k`.
Use the **same** suspension setting within each contrast (research-only `continue` for all three equal-count
arms; original B3 retains permanent suspension). A safety refusal or count mismatch disqualifies the timing
contrast, not the operational comparison.

Require `k≥2`, ≤75% of maximum feasible fits under gap **and** label constraints, and median absolute displacement
of ordered random vs candidate refit batches ≥36 batches for at least two of three timing seeds. Report all
displacements and labels seen per fit; matched count need not imply equal data. A gain only against B3 supports
a policy/burden difference. Claim timing selectivity only against **both** equal-count controls. If schedules
lack freedom, stop the timing claim.

### Separate advanced experiments (optional)

- Keep `drift_detection/drift_psi.py` and frozen configs as the baseline. `pipeline/kernel/monitor.py`
  (`calibrate`, `PsiMonitor.observe`) owns binning, thresholds and features; `recalibrate.py`
  (`AdaptivePsiMonitor.model_changed`) currently **only** recalibrates uncertainty with fixed PSI.
  Wire a separately keyed opt-in config in `pipeline/kernel/frozen.py`. Default-off must reproduce the
  historical trace. Do not weaken the fixed-reference invariant in the existing recalibrator.
- Proposed reference arm: fixed TRAIN bin edges and initial counts; replace reference proportions with counts
  over the previous 143 batches once the window is full. Update per batch, retaining baseline smoothing and
  empty-bin semantics; no resets on swap. Freeze the exact normalization and window in the new register.
  At batch `t`, **score first**, then ingest allowed unlabeled features for use at `t+1`. Exclude labels,
  onset metadata, validation/HOLD and future rows. Never select an update window using evaluation error.
  Key state by workload, feature order, bin schema, reference version, model and calibration policy.
- Start in passive replay with a frozen model. Include fixed reference/original rule; reference-only with
  matched decision logic; fixed reference with CAL-calibrated threshold or persistence only; and their
  combination. Use the same calibration opportunities for the reference-changing arms (replay adaptation
  causally on CAL). Keep an immutable anchor trace to detect absorption of sustained shifts. Test hysteresis
  or consecutive-batch persistence separately from reference changes; hold uncertainty fixed across that pair.
- For a **separate suspension experiment**, freeze the original reference, policy, label share, model and
  thresholds. Compare permanent `suspend`, research-only `continue`, and one recoverable pause in `adapt.py`.
  Proposed recovery: after failure wait one full day, require 5,000 newly released training labels since the
  failure and a fresh trigger; allow one probationary candidate. Calibrate on CAL and check its HOLD rate
  **before** swapping. Pass ≤7.5% to resume; otherwise retain the incumbent and stop permanently. Allow at most
  one such recovery per run. Never repeatedly sample HOLD until a candidate passes. Log recoveries and count
  probationary fits in cost. Keep recovery disabled in reference ablations. If using an oracle, pair zero vs
  143 batches of lag in `oracle_onset`; report number and age of released post-onset labels with one fit in both.
- Preserve coordinator order and inference outputs. Extend per-batch records with raw signal bits, reference
  hash/version before scoring, reference update/freeze, decision-rule state, eligible/suppressed reason,
  calibration result and time/bytes. Retain baseline `events.jsonl`, `run.json`, `evaluation_batches.npz`,
  model versions and digests. A reference update must invalidate stale PSI threshold/null caches.

## 3. Admission, tests and stopping rules

Before trials, commit a **new** protocol: choice of reference and parameters trained on development/CAL only,
label delay/budget, schedules, HOLD limit, normal/pre-onset burden target, practical effect margins for
macro-F1, delay and overhead, number of seeds/replicates and authorized compute cap. Do not select the winner
using HOLD or the previously examined STREAM outcomes. Reusing the same week is exploratory, not unseen validation.

1. **Unit and parity tests.** Extend `tests/test_psi_monitor.py`, `tests/test_retraining.py` and coordinator
   differential checks. Cover deterministic old-mode trace and prediction digests, order-sensitive toy shift,
   no lookahead (alter future batches), labels hidden, empty/constant bins, bounded state over long streams,
   persistence reset, version/hash changes, deterministic replay, threshold cache invalidation, and suspension
   suppressing opportunities but not signals. Require the full suite and standalone PSI tests with skips recorded.
   Add boundary fixtures: `11011` qualifies for rolling 3/5 but not consecutive 3; 4,999 vs 5,000 new labels;
   an attempt exactly at gap expiry; no-label skips never restart the timer; parity of equal-count schedules
   and no last-batch refit. Test one successful recovery, failed rollback and permanent stop on second failure.
2. **Passive acceptance.** Apply the frozen initial HOLD rule (point rate ≤7.5%); also give raw counts and
   uncertainty, noting overlapping windows. Require the prespecified reduction in S0/pre-onset burden **and**
   acceptable post-onset detection probability/delay vs fixed reference; report censored misses explicitly.
   Compare time-to-clear after a shift with sustained-shift misses. A lower alarm rate alone is not success.
3. **Timing identifiability before quality comparisons.** For each authorized count `k` compute feasible slack
   `hi − lo − (k−1)×min_gap`, occupancy vs maximum feasible fits, inter-update gaps, matched random schedules'
   displacement from B3 and spread across seeds. Predeclare a minimum useful displacement in batches relative
   to label delay and an occupancy ceiling on development data. If the controls again collapse to one schedule,
   stop the timing claim; do not relax gaps/counts after inspecting quality.
4. **Compare policies**, only if admitted: primary paired evaluation-only macro-F1 vs B0/B2 and matched B2r;
   secondary accuracy, per-class recall, accepted/rejected candidates, deployed tenures, suspension and missed
   opportunities, fit stall time, throughput and peak RSS/cgroup memory. Pair row IDs within workload and seed,
   use day-stratified batch-block bootstrap (1,000, fixed seed), per-day and leave-one-day-out sensitivity,
   each S1 fold separately. Report seven days, one seed/fold if unchanged, descriptive across-fold range;
   repeated AWS hosts do not expand the independent sample. Report the full ablation, including refusals.
5. **Decision.** Promote only on meaningful prespecified benefit with no unacceptable degradation/delay/cost;
   stop on leakage, parity failure, failed admission, resource cap, loss of shift sensitivity or insufficient
   timing freedom. Mixed/imprecise results are inconclusive. No automatic escalation to AWS or combined kNN.
   Apply the [validation and publication contract](../reviews/correction-ledger.md#future-work-and-publication-boundary).

**Proposed decision and resource limits for sign-off.** For actual refits require lower paired macro-F1 bound
above −0.01 vs B2 on each admitted S1 fold and S0 seed, ≥30% fewer fits vs B3 on S0, and no new tenure-accuracy
breach below −0.01. For a timing-benefit claim require Δmacro-F1 ≥+0.005 with lower bound >0 vs even schedule
and vs mean of matched random seeds on each admitted S1 fold; average random arms' *paired metric differences*
within each bootstrap draw, not their class labels. Otherwise report quality and cost by fold. For optional
reference adaptation require ≥30% lower passive S0 combined-alarm burden vs fixed across seeds, no new onset
miss within 72 batches, and ≤10% additional median monitor time/batch on identical hardware. Separate raw alarms
from post-policy requests throughout. Run trace screening locally one workload at a time, one process, ≤4 GiB
RSS, ≤2 CPU-hours; stop and record partial evidence if exceeded. No cloud spend authorized. Before any full
refit matrix, Opus must approve pilot timings × enumerated cells, memory limit, wall-time and a separate budget;
until then stop after the cheap screen. Use new paths in `results/research/adaptive-psi/<run-id>/`;
proposed S3 publication root: `s3://cse542-g15/results/research/adaptive-psi/`.

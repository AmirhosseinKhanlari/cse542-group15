# Adaptive PSI: approved trace-only screen (2026-12-03)

**Scope completed:** individual PSI/uncertainty alarm attribution and offline fit-opportunity replay only. No detector
or pipeline code was changed; no classifiers were trained; no refits were executed; no AWS resources were launched.
This is the Opus-approved scope for `research/adaptive-psi`, not evidence of counterfactual quality or an active
monitoring improvement. The full machine-readable output, input hashes and output checksums are in
[`evidence/`](adaptive-psi-trace-screen/evidence/). The frozen register is
[`configs/research/adaptive-psi/trace-screen.yaml`](../../configs/research/adaptive-psi/trace-screen.yaml).

## Inputs and provenance

- **S0 passive reference:** B1 repeat 0, `B1-944e8f0bab43`, final S0 workload, 2,003 batches. B1 held the initial
  model fixed. Its `events.jsonl` is the signal-attribution source.
- **S1 passive reference:** model-version-0 Rk cells `Rk-615d0042125c` (fold 0), `Rk-9890419c66fb` (fold 1),
  `Rk-398ae241a359` (fold 2), `Rk-78c31b24b24e` (fold 3), `Rk-6479b16e8b28` (fold 4). B1 was not run on S1.
- **S0 fit schedule:** three actual B3 traces, seeds 42–44 (`B3-4262654b8dc5`, `B3-a71b606056ee`,
  `B3-18dbd3f31627`). The policy replay uses their recorded alarm bits and released-label schedules to
  reproduce the B3 request count.
- **S1 release schedule:** `label_plan_batch.npy`, shifted by the frozen 72-batch delay, for each pinned
  workload. Its per-batch release counts match all four admitted B3 `events.jsonl` traces exactly. Fold 2's
  active B3 was refused at admission; its release schedule therefore comes from its hash-pinned workload plan,
  not an invented B3 trace.
- All selected event/run files, attempt `SHA256SUMS`, workload manifests, schedules and label plans were
  checked against the register. `input_verification.csv` lists 13 verified attempts plus the six workload
  manifests/schedules/plans; the eight generated evidence files pass `SHA256SUMS`.
- Config SHA-256: `ddd03368df8a8ff4b7d8ff3c9546a07df5b108977798b8b402848bf30d68b578`;
  register commit `f070f9587cbe761cda71beb86112807b742b00e4`; execution commit
  `5263069389d5f43ef8eb8f907be93068dc3cb345`. The final run directory was
  `results/research/adaptive-psi/trace-run-20261203-local9/` (local, ignored); S3 publication was not authorized.
  Earlier `local1`–`local8` runs were implementation/debug attempts (some failed before output, some produced
  superseded trace-only files); they performed no model fits and are not cited as findings. Their ignored local
  directories are retained. The committed `evidence/trace_run_manifest.json` and input-verification table link
  this final summary to source digests.
  The CSVs are normalized from the generator's CRLF to LF for Git; `source-output-SHA256SUMS.txt` retains the
  original generator's output hashes, and the bundle `SHA256SUMS` verifies the normalized committed copy.

## Signal attribution: combined alarms, decomposed without causal claims

Alarm bits are model/trace-specific. The summary distinguishes passive B1/Rk model-version-0 observations from
updated B3 context; do not combine their alarm counts.

| Passive trace | Batches | PSI bit | Uncertainty bit | Combined union | PSI only | PSI + uncertainty | Uncertainty only | Union rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S0 B1 repeat 0 | 2,003 | 307 | 429 | 729 | 300 | 7 | 422 | 36.4% |
| S1 fold 0 Rk | 2,003 | 646 | 1,692 | 1,701 | 9 | 637 | 1,055 | 84.9% |
| S1 fold 1 Rk | 2,003 | 123 | 1,573 | 1,589 | 16 | 107 | 1,466 | 79.3% |
| S1 fold 2 Rk (active admission refused) | 2,004 | 133 | 1,332 | 1,449 | 117 | 16 | 1,316 | 72.3% |
| S1 fold 3 Rk | 2,004 | 520 | 1,319 | 1,561 | 242 | 278 | 1,041 | 77.9% |
| S1 fold 4 Rk | 2,002 | 445 | 1,224 | 1,535 | 311 | 134 | 1,090 | 76.7% |

`alarm_flag` was zero on these six passive traces; no union-bit discrepancies occurred. The S0 passive B1 trace
has 300 PSI-only alarm batches (41.2% of its union), 422 uncertainty-only and seven joint. S1 shows why the
signals must be decomposed by fold: most union alarms are uncertainty-only on folds 0, 1, 2 and 3, while PSI's
exclusive contribution is larger on fold 4. These counts do not prove which signal is “causing” changes or
whether changing the PSI reference would safely reduce alarms.

**Reconciliation with the earlier shorthand.** The 307 PSI / 451–496 uncertainty counts quoted in the earlier
handoff are the **active B3** S0 traces, not the selected passive B1 trace. On active B3 seeds 42/43/44, PSI
fires 307 times, uncertainty 451/458/496 times, and the union 749/757/798 times. Their mutually exclusive
PSI-only counts are 298/299/302. These B3 values are retained as active-update context, not substituted for
B1's passive attribution. `active_b3_signal_context.csv` also labels every B3 segment by model version and
before/after suspension; post-suspension alarms come from the model that stopped updating and are not an
unsuspended counterfactual.

In passive S1 Rk, pre-onset alarm rates (days D20211011–12, before onset D20211013) are:

| Fold | Pre-onset batches | Combined alarms | PSI alarms | Uncertainty alarms | Combined rate | Initial HOLD-null point rate |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 602 | 300 | 8 | 298 | 49.8% | 3.5% |
| 1 | 581 | 187 | 2 | 185 | 32.2% | 1.0% |
| 2 | 651 | 289 | 1 | 289 | 44.4% | 9.0%; active admission refused |
| 3 | 667 | 235 | 8 | 231 | 35.2% | 3.5% |
| 4 | 676 | 264 | 16 | 254 | 39.1% | 7.0% |

Every admitted passive Rk trace's first alarm was at the onset batch itself (delay 0). That does **not** make a
retraining fit useful before the 72-batch label delay. The unchanged-model rates are not the same estimand as
the updated B3 active rates or initial HOLD admission rates.

## Offline policy replay: request burden and available timing freedom

For each candidate, a request counts only when the evidence rule passes, cooldown since the last simulated fit
has expired, the floor of **newly released training rows since the last fitted attempt** is reached, the stream
has a future batch, and admission allows the attempt. B3 uses its actual `available()` training view, including
the 30% validation partition. Counts are distinct release rows; the label *values* are never read. No-label skips
do not reset the cooldown or alarm history. Alarm windows require a full window and reset after an eligible fit.

“Maximum feasible fits” is the greedy earliest-fit sequence satisfying the same gap and label floor, with no
alarm restriction. This exposes timing occupancy rather than equating low alarm count with timing freedom.

| Policy | Seed 42 eligible / max | Seed 43 eligible / max | Seed 44 eligible / max | All S0 gates (≥30% fewer than B3 and ≤75% occupancy on each seed)? |
|---|---:|---:|---:|---|
| Original B3, 0.5-day gap | 14/14 | 14/14 | 14/14 | Baseline |
| 1-day cooldown | 7/7 | 7/7 | 7/7 | No (100% occupancy; operational only) |
| 2-day cooldown | 4/4 | 4/4 | 4/4 | No (100% occupancy; operational only) |
| Consecutive 3, 0.5-day gap | 9/14 | 12/14 | 12/14 | No (only seed 42 meets both) |
| Rolling 3/5, no extra gap | 155/1,930 | 160/1,930 | 170/1,930 | No (requests increase) |
| Rolling 3/5, 0.5-day gap | 12/14 | 13/14 | 13/14 | No |
| Rolling 3/5, 1-day gap | 7/7 | 7/7 | 7/7 | No (100% occupancy) |
| Rolling 5/5, 0.5-day gap | 6/14 | 6/14 | 6/14 | **Yes** |
| Rolling 8/10, 0.5-day gap | 6/14 | 5/14 | 4/14 | **Yes** |
| Alarm + 5,000 new rows, 0.5-day gap | 9/9 | 9/9 | 9/9 | No (100% occupancy) |
| Rolling 3/5 + 5,000 new rows | 8/9 | 8/9 | 9/9 | No |

The 1-day policy uses all seven feasible daily opportunities and cannot establish timing value. Both trace-selected rolling
policies pass the S0 request-reduction and occupancy gates, and both satisfy the S1 useful-response comparison
on every admitted fold. The frozen tie-break selects **rolling 8/10, 0.5-day gap**: same maximum occupancy as
5/5 but median five requests vs six. This is a shortlist for a later, separately approved policy study, not
an endorsement or a retraining-quality result. These two windows were chosen after inspecting traces, so this
screen is development evidence.

The 14-to-4–6 request reduction applies to **S0 only**. On the S1 passive-signal replay the same
policy uses nearly all feasible half-day opportunities:

| Workload | Original B3 requests | Rolling 8/10 requests | Share of feasible fits |
|---|---:|---:|---:|
| S0, seeds 42 / 43 / 44 | 14 | 6 / 5 / 4 | 29–43% |
| S1 fold 0 | 14 | 14 | 100% |
| S1 folds 1, 3, 4 | 14 | 12 | 86% |

S1 fold 2 was not admitted. The S1 counts exceed the 75% occupancy limit on every admitted fold,
and exceed the existing B2 daily schedule's six refits; B2 improved macro-F1 on all five S1 folds.
In the only unsuspended active S1 B3 trace (fold 1), 95% of post-onset batches alarmed despite
14 refits. Opus therefore found an active experiment unjustified; reconsider only after a new
trace screen meets the occupancy limit on S1 as well as S0, using B2 as a baseline. Passing the
response-delay gate does not establish that an earlier fit has useful labels or improves quality.

### S1 detection versus useful post-label response

Detection uses the first raw combined alarm at/after onset. The separate useful-response clock starts at
`onset + 72` (label-delay batches). The B3 comparison is its **unsuspended policy replayed on the same passive
Rk signal bits and label plan**, not the active B3 trace that suspended. The selected candidate yields:

| Fold | Onset batch | First alarm / delay | Post-onset labels available | Selected first eligible fit request | Unsuspended B3 request | Candidate − B3 | Admitted? |
|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | 602 | 602 / 0 | 674 | 699 | 792 | −93 | Yes |
| 1 | 581 | 581 / 0 | 653 | 676 | 788 | −112 | Yes |
| 2 | 651 | 651 / 0 | 723 | — | — | — | No: active arms refused at admission |
| 3 | 667 | 667 / 0 | 739 | 815 | 791 | +24 | Yes |
| 4 | 676 | 676 / 0 | 748 | 825 | 790 | +35 | Yes |

On admitted folds the selected request is no more than 72 batches later than the unsuspended B3 policy replay;
fold 0/1 are earlier. This only establishes timing/request behavior on fixed records. It does not evaluate
quality, labels consumed by counterfactual models, suspension recovery or live drift response. The S1 B3 active
traces separately suspended on folds 0/3/4 at batches 507/941/216 (two before onset); fold 1 continued for
14 fits. Fold 2 has no B3 active trace because admission refused. The post-suspension segments in the active
trace are explicitly separated in the artifact.

## Interpretation and limits

- Combined alarm counts on passive traces are high; S0 B1 has 36.4%, S1 Rk 72.3–84.9%. On S1 the per-batch
  uncertainty bit dominates several folds, but exact PSI/uncertainty overlap varies materially by fold.
- The 5/5 and 8/10 thresholds were selected after seeing traces; all policy and response values are descriptive
  development screen outputs, not independent validation.
- Within-day order is synthetic. Consecutive/rolling rules here filter this fixed replay's signal pattern; they
  do not test real-world temporal persistence or field generalization.
- Simulated fit requests do not refit a forest, change the uncertainty calibration, induce a new alarm path, or
  measure macro-F1, deployment safety, resource cost or causal benefit. The observed Rk/B1 model remains frozen.
- No adaptive reference, recalibrating threshold, recoverable suspension, oracle lag, memory-bounded redesign,
  active policy ablation or Phase 4 combination was implemented or run. Any further work requires its own
  preregistration, review and resource authorization.

## Reproduction

From the `research/adaptive-psi` worktree, provide read-only copies of the final collected attempts and workload
arrays. Command used for the final trace output (choose a new output directory when rerunning):

```sh
python -m experiments.adaptive_psi_policy \
  --collection ../cse542-final-integration/results/final-evaluation/collected \
  --workloads ../cse542-final-integration/results/final-evaluation/workloads \
  --out results/research/adaptive-psi/reproduction-20261203
```

The script verifies the registered attempt hashes, run/event files, workload manifest, schedule and label-plan
hashes before replay. Do not edit the final preregistration or reuse an output directory. Generated output is
checksummed locally; this run was **not uploaded to S3**. The proposed, review-gated objects are in the
[publication manifest](adaptive-psi-trace-screen/publication-manifest.md).

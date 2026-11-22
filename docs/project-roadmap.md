# Project goal and roadmap

This page explains what the project is building, why, and which experiments and development stages remain. Research details stay in the linked documents; this page does not change them.

## Goal: validation-gated adaptive retraining

We are building a **cloud-deployable, drift-aware Android adware detection system**. It should adapt to changing network traffic without blindly replacing its model after every retraining attempt.

```text
Network traffic -> batch processing -> ML classification -> drift detection
                -> candidate retraining -> model validation -> accept / reject update
```

**Why validation matters.** The original design assumed that detecting drift and retraining would improve detection. Our experiments so far show that it does not have to: on the local replay, scheduled and alarm-triggered full retraining gave essentially the same recall for an unseen adware family as the frozen model. See [update-strategy results](experiment-results/update-comparison.md) and [Stage 0](experiment-results/retraining-stage0.md).

The proposed engineering improvement is **selective model updating**. When drift is detected, the system would:

1. decide whether retraining is appropriate and enough labeled data is available;
2. train one or more candidate models, using strategies our experiments support;
3. evaluate each candidate against the deployed model on independent labeled validation data;
4. deploy a candidate only if it meets predefined improvement and safety criteria;
5. otherwise keep the current model.

The aim is not maximum absolute accuracy. It is to:

- keep useful malware recall;
- limit benign false positives;
- avoid harmful updates;
- control retraining cost.

**The offline gate is experimental.** Selective deployment in the live pipeline is not implemented. See [status](architecture/overview.md#implementation-status).

## Experiments that inform the design

### E2: retraining effectiveness (completed, except the optional Part B)

E2 is an **offline investigation, not the controller itself**. It asks:

- Is standard retraining insufficient because new labeled examples have too little influence?
- Does weighting recent examples help?
- Do gains generalize across captures and malware families?
- Can an alternative learner do better than the Random Forest?
- Does adapting to benign traffic shifts reduce false positives?

Its parts tell us which candidate-training strategies the controller should consider:

| Part | Topic | Status |
| --- | --- | --- |
| Stage 0 | Reproduce the original retraining results; compare at matched benign false-positive rates | Done ([results](experiment-results/retraining-stage0.md)) |
| Part A | Why retraining barely helped Selfmite | Done: weighting did not help Selfmite; the preregistered verdict, flow-level ambiguity, is supported but not proven ([results](experiment-results/retraining-part-a.md)) |
| Part B | Replication on a second family (Feiwo) | Not started; optional, see the Part A results |
| Part C | Benign-shift adaptation | Done: no improvement at matched recall; extra benign data only trades recall for FPR ([results](experiment-results/retraining-part-c.md)) |

### E3-min: evaluation methodology (recommended)

E3-min compares random-flow splits with app-disjoint splits, to measure how optimistic random splitting is on our data. The validation gate needs this answer: it must not approve models that only look better because of recording-specific patterns or leakage. Keep E3 small and focused.

### E1: application-level aggregation (optional)

The classifier labels individual flows. E1 would test whether combining flow predictions per application or capture gives more reliable detection. This becomes more relevant if E2 suggests individual flows carry too little information.

The dataset's recording-session and reboot confounds mean any gain needs careful controls. **E1 is not part of the required roadmap** unless later evidence justifies it.

### Temporal models and HMMs (conditional future research)

An HMM could in principle detect behavioral sequences that an independent-flow classifier misses. Our data limits this:

- timestamps have one-second granularity;
- network flows overlap;
- there are few independent adware recordings;
- reboot and recording-session artifacts are present.

**First test whether temporal order carries predictive information.** Compare, on independent captures where possible:

- correctly ordered sequences;
- shuffled sequences;
- order-independent aggregation.

Pursue an HMM only if genuine order shows a reproducible advantage over those simpler alternatives. **It is a conditional extension, not a core requirement.**

**Tested (2026-11-21):** [the temporal feasibility check](experiment-results/temporal-feasibility.md) found no measurable advantage for the ordered HMM over its shuffled control. HMM work is stopped. The [independent audit](plans/capture-auc-audit.md) verified the aggregate's 0.980 AUC, but only 60 of 35,374 adware–benign capture pairs share a recording date. E1 stays optional.

## Engineering roadmap

**For current priorities, see [status and next steps](plans/next-steps.md#recommended-next-steps).** That page supersedes the ordering below. The list below is the original plan from 2026-11-21.

**Completed offline systems check:** checking released validation evidence before training avoided four of six candidate fits on the fixed placeholder replay. All decisions and 130,000 predictions matched the fit-first gate; measured wall time fell from 479.15 to 206.78 seconds. See the [benchmark and scope](developer/validation-gate.md#fit-first-versus-evidence-first-benchmark-2026-11-22). The separate comparison against frozen and unconditional retraining remains open.

1. Complete E2 and identify promising retraining strategies.
2. Run E3-min to evaluate generalization and validation methodology.
3. Implement a candidate-model validation gate. *(Offline component implemented: [validation gate](developer/validation-gate.md); criteria still placeholders.)*
4. Integrate it into the existing drift-detection and retraining pipeline.
5. Connect the shared Python pipeline with the AWS implementation, which a teammate owns.
6. Evaluate the final system against frozen-model and unconditional-retraining baselines.

**The core improvement is selective model updating.** We do not commit to multiple deployed models, dynamic model selection, E1 or HMMs unless experimental evidence supports their value. More complex adaptation policies are optional.

## Reproducibility and collaboration

- **Environments.** macOS ARM64 is the primary local development environment. Earlier experiments, including the recorded update comparisons, ran on Linux x86_64.
- **Fits differ across architectures.** Random Forest refits can differ between architectures even with pinned libraries, while predictions from a saved model do not. Compare models only within one controlled environment, and record seeds, dependency versions, dataset hashes and split metadata. Experiment snapshots do this automatically. See [reproducibility across machines](developer/caching.md#reproducibility-across-machines-2026-11-21).
- **AWS ownership.** AWS integration is owned by another teammate. This repository's Python pipeline is the shared interface; see [developer interfaces](developer/interfaces.md).

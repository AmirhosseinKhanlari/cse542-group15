# M5: review of the proposed final experimental settings (for team approval)

**Status: proposal, 2026-11-29.**
- Supersedes the proposal table of [M4 experimental settings](m4-experimental-settings.md) where they differ.
- `configs/bench/preregistration.yaml` stays `status: draft`, with these values as `proposed`.
- Final configurations (`purpose: final`) are refused until the team freezes it.
- **Evidence:** only offline data (TRAIN, CAL, HOLD) and engineering runs that measure feasibility (memory, time, counts) were used. No setting below was chosen from effectiveness outcomes on STREAM evaluation rows.
- **Evidence files:** `experiments/pipeline-ablation/evidence/m5_20261129/` (`gate_null_probe.json`, `retraining_pilot.json`).

## Proposed settings and their review

| Setting | Proposed | Feasibility | Fairness | Statistical validity | Verdict |
| --- | --- | --- | --- | --- | --- |
| Primary task | 21-category (CATEGORY) | Model 18 MB at 20 trees × ≤ 2,048 leaves | — | Under CATEGORY, S1 creates almost no novel classes (M1). No class-incremental or unseen-class claim from it | **Ready.** APP (191 classes) is an optional secondary experiment: its 20-tree model is about 129 MB (capacity probe), over the 64 MiB budget |
| Initial model artifact | Content-addressed, adopted by SHA-256 per workload, trained once on Linux | — | Every arm of a workload uses the same artifact (checked by `inputs_shared`) | Forests are not reproducible across platforms, so train once on the final platform and adopt | **Ready** |
| Label budget | 5% of STREAM flows (`labels.per_batch` = 5% of the batch) | — | Same label plan in every arm (a workload property) | Validation share 30%, so 1.5% of flows. See the evidence minimum below | **Ready** |
| Label delay | 0.25 synthetic day (`labels.delay_days`) | Converted per workload: 3 batches at 100K (500-flow batches), about 344 at full XS | Same conversion for every arm of a workload | Within-day order is synthetic; a "day" is a share of the replay | **Ready** |
| Cooldown | 0.5 synthetic day (`retraining.cooldown_days`), restarted after every attempt (`cooldown_after: attempt`) | In the pilot, B4's fits fell from 18 (M4, restart only after deployments) to 9 for comparable attempts | Equalizes B4 and B4u fitting opportunities | — | **Ready** |
| Gate: macro-F1 gain | ≥ 0.01 and cluster-bootstrap 90% lower bound > 0 | — | Same criteria in every gated arm | **Fails at small evidence.** With a seed-only candidate on HOLD-sel, false acceptance is 8–15% at 200 validation flows, 5–10.5% at 500, and 0–0.5% at 1,000–2,000 (3 candidate seeds × 200 draws). The gain's sd is 0.027–0.035 at 200 flows (3× the margin) and 0.006–0.007 at 2,000 | **Ready with a change:** raise the evidence minimum (next row) |
| Gate: evidence minimum | **1,000 validation flows** (was 200) and 10 clusters | At full scale about 10K validation labels per day. At 100K never reached in the stream (about 85 per day), so the gate cannot be evaluated at 100K | Same rule for every gated arm | From the probe above | **Ready**, and it rules out 100K-scale gate claims |
| Gate: per-class recall | Loss ≤ 0.05 on classes with ≥ 30 validation flows | — | — | At 30 flows one flow is 3.3 points | **Ready** |
| Bootstrap clusters | Label-origin batch | — | — | Consecutive batches of one day are not independent. A day-block sensitivity has only 7 clusters (report, not decide) | **Ready**, with the day-block analysis as a sensitivity |
| Suspension after a failed recalibration | Suspend alarm-triggered updates for the rest of the run once a post-update HOLD-null rate exceeds 1.5 × α | **Fires early in practice.** In the pilot, B3 was suspended after its 3rd update at 40K and 160K TRAIN rows and after its 10th at 400K (HOLD-null rates 8–10.5%; 5–37 later alarms not acted on) | Applies only to alarm-triggered arms, so B3's realized count, and hence B2r's, shrinks | Each HOLD-null check uses 200 overlapping windows. At a true 5% rate, a point estimate above 7.5% occurs in about 6% of checks, so with 10 updates a spurious suspension has roughly a 45% chance. A Clopper–Pearson lower bound > 7.5% would be the conservative alternative | **Decision needed:** keep the point-estimate rule (conservative toward not acting), or suspend only when the CP lower bound exceeds 1.5 × α. Both are implemented by the rule's threshold; the point rule is what the pilot used |
| Calibration admission (initial) | HOLD-null rate ≤ 1.5 × α for alarm-triggered final runs | S0 passes (4.5%); S1 fold 0 fails (15%) | Scheduled, random and oracle arms run regardless | — | **Ready.** S1 alarm arms are reported as not admissible (negative result) |
| Model budget | 64 MiB per model version | CATEGORY 18 MB, so ample. APP exceeds it | — | — | **Ready (CATEGORY)** |
| System memory cap | Set from the training size, not 360 MiB (below) | 360 MiB fits only about 40K TRAIN rows | Same cap for every arm compared | — | **Changed** |

## Retraining feasibility at larger scale (pilot, S0, Linux, 2 CPUs, proposed settings)

| TRAIN rows | Fit per update | Training matrix | Anonymous peak | Process peak | Updates (B3) | Stall share of steady wall |
| --- | --- | --- | --- | --- | --- | --- |
| 40,000 | 2.2 s | 17 MiB | 277 MiB | 372 MiB | 3 (then suspended) | 90% |
| 160,000 | 8.6 s | 67 MiB | 524 MiB | 618 MiB | 3 (then suspended) | 97% |
| 400,000 | 22 s | 168 MiB | 975 MiB | 1,070 MiB | 10 (then suspended) | 99.5% |

Fit time and memory are linear in the training rows (20 trees, one thread). The process peak is about 300 MiB + 4.6 × the training matrix, or about 2.1 KiB per training row.

**Recommended scales and memory budgets** (to be confirmed by a cap sweep at the chosen scale):

| Tier | TRAIN rows | STREAM | Online cap (B0 / B1) | Cap for retraining arms | Note |
| --- | --- | --- | --- | --- | --- |
| Engineering | 40K | 40K | 160 MiB | 288–360 MiB (measured lowest success 288) | Existing |
| **Final quality (recommended)** | 160K | full W-41 eligible share, or a 1M cap | 192 MiB | **768 MiB** (peak 618 + 25%) | About 9 s per refit. With 0.5-day cooldowns, at most about 13 refits per run |
| Scalability | 400K | full | 256 MiB | **1.5 GiB** (peak 1,070 + 40%) | About 22 s per refit, 99% of steady wall in refits on 40K-flow streams; meaningful only with a longer stream |
| Not recommended | ≥ 1M | — | — | ≥ 3 GiB | Synchronous refits of about 1 min block classification |

Total system memory = online process peak + process-pool workers (about 150–190 MiB each, B1m) + JVM (B1d) + retrieval index (FAISS: one bit per (feature, bin) per reference row). The memory-budget family keeps these separate (`memory.*` sections).

## Remaining decisions for the team

1. **Suspension rule:** point estimate (as piloted) or CP lower bound (fewer spurious suspensions).
2. **Final TRAIN scale:** 160K (recommended) or 400K, and the final STREAM size.
3. **Gate evidence minimum** of 1,000 validation flows: accept, or raise further.
4. **Repetitions:** 3 for engineering pilots, 5 for headline comparisons (quality is deterministic per workload and seed; repeats measure time and memory). Additional seeds (model seed, label-plan seed) for effectiveness confidence intervals: proposed 3.
5. Freeze the register (`status: frozen`, date) after review. Only then do final cells run.

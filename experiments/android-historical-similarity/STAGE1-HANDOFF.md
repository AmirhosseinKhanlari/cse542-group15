# Stage 1 handoff (2026-11-28): training-only freeze for the external check

**Archived; do not execute this prompt.** The owner deferred the external check. The completed follow-up is the [session-overlap report](evidence/freeze_20261128/session_overlap.md); the historical prompt below is superseded by the [current status](EXTERNAL-CHECK-PROTOCOL.md).

```text
You are continuing Stage 1 of the Android historical-similarity external check. Work only in this worktree,
on local branch `experiment/hsim-external-check` (created from `b564303` =
upstream/docs/research-roadmap-20261128). Commit locally only; push to upstream only when the owner approves.
Stage files by explicit path; never `git add -A`; no force-push; never modify main.

READ FIRST:
- experiments/android-historical-similarity/EXTERNAL-CHECK-PROTOCOL.md (P18-P30, approved with clarifications)
- docs/plans/research-roadmap.md
- experiments/android-historical-similarity/{README,IMPLEMENTATION,RESULTS}.md
- hsim/analysis.py, combine.py, lift.py, similarity.py, reference.py

HARD LIMITS:
- Do NOT load detector_calibration flows and do NOT write or run the external check (stage 2).
- Never set CSE542_ALLOW_FINAL_TEST.
- No AWS.
- No new combiner, classifier or TAGE.
- No full OOF.
- No Rust changes.
- Reuse Combiner, select_tau, lift, global_max and cluster_bootstrap unchanged.
- Respect the memory guard (hsim.guard: 4 GiB reserve plus the stage estimate). If not admitted, wait or ask.

ENVIRONMENT:
- Python: ~/.venvs/cse542-retrieval/bin/python (sklearn 1.7.2)
- Rust binary: ~/data/android-hsim/rust-target/release/mantis_bench (sha256 11fc950a…)
- Data: /Users/kalvinliang/projects/cse542/cse542-group15/data-cleaning/output/flows_sorted.parquet
- Saved RF: /Users/kalvinliang/projects/cse542/cse542-group15/results/app_disjoint.joblib, a BaselineClassifier
  with .model, .feature_names and .app_partition_signature
- Pilot fold arrays: ~/data/android-hsim/pilot_20261128/folds/*.npz; verify them against
  evidence/pilot_20261128/fold_arrays.sha256
- Freeze output directory, outside Git: ~/data/android-hsim/freeze_20261128/

ALREADY DONE (uncommitted in the worktree; review, then keep):
1. hsim/sessions.py: label-free AM/PM-conservative time-window exclusion; capture times are read from Git
   object f86f66c (v2 per_app_summary.csv).
2. scripts/session_overlap.py: has been run, with output in ~/data/android-hsim/freeze_20261128/session/.
   - Results: pilot 28/32 same-day, median 1.44 h; detector-calibration 21/25, median 2.57 h; the W table
     matches the protocol §1.4.
   - Replay median is 1.82 h with v2 times (the protocol says 1.28). Update protocol §1.3 to the script output.
3. hsim/external.py:
   - build_reference_min_cap: cap = min(d_a, C);
   - splice_min_cap: exact column splice from the stored capped/uncapped maxima;
   - inject_variants: 'capped_ii' and 'capped_ii_w120';
   - pooled_outer: the pilot's 10,000 outer rows with groups = outer fold;
   - lift_by_tau.
   NOT yet tested or run.

TODO:
A. tests/test_external.py (synthetic data):
   - splice_min_cap equals per_app_max_numpy on a build_reference_min_cap reference;
   - mask_scores equals brute-force column removal;
   - exclusion_matrix on hand-made AM/PM cases;
   - determinism.
   Then run the existing suites: hsim tests with HSIM_RUST_BIN, `python -m unittest discover -s tests`, and
   drift_detection/test_drift_psi.py.
B. scripts/freeze_external.py (training only; must assert that no non-training app is present anywhere):
   1. Verify the pilot fold-array hashes. Load the folds as scripts/analyze_pilot.py does. Build the
      579x579 W=120 exclusion matrix over manifest app_ids, then inject_variants.
   2. Recompute the nested pilot analysis with hsim.analysis.analyze for 'capped_ii' and 'capped_ii_w120'
      (100 permutations, 1,000 bootstrap reps). Report next to the published capped/uncapped numbers.
   3. On the pooled outer rows, for each variant (capped_ii primary; uncapped sensitivity; capped_ii_w120
      sensitivity):
      - one tau via combine.select_tau(p, y, w, groups=outer fold, L);
      - fit Model 0/1/2 with the Combiner, unchanged; save with joblib and record coefficients and hashes.
   4. Thresholds:
      - t' = metrics.matched_threshold(y, w, p_rf, p_in2);
      - matched-FPR thresholds = threshold_for_fpr(y, p_in_k, w, rate(y, p_rf > .5, w, 0)) for RF and M0-M2.
   5. Permutations (capped_ii): 100 x rng = default_rng([20261128, p]).
      - Permute each outer fold's labels (permute_labels) and then the 579 reference labels with the same rng.
      - Re-select tau_p; fit Model 2_p; store tau_p, the models and the permuted 579 labels.
      - Note: the permutation only affects lift (Model 2). Fix the protocol P27 wording, which says "H1 and H2":
        the permutation p-values are for M2-M0 dPR-AUC and dlog-loss, as in the pilot.
   6. Load the 'training' group (hsim.data.load_group).
      - Quantizer.fit on all 485,936 flows, then transform.
      - Build the capped_ii reference (build_reference_min_cap, C from the 579 apps) and the uncapped
        reference (reference.build_reference(capped=False)).
      - Build both with RustBackend(plain, tokens).build; keep the index files; hash them.
      - Assert that the reference app set equals the 579 training apps.
   7. Verify the saved RF:
      - sha256;
      - class and params (100 trees, seed 42);
      - feature_names == pipeline.partitioning.FEATURE_COLUMNS;
      - app_partition_signature == AppGroups.signature();
      - preprocessing = raw float32 features in feature_names order.
      Do not refit it.
   8. Write freeze_manifest.json (P28), with:
      - all hashes;
      - git HEAD and dirty state;
      - code hashes;
      - data, groups and binary hashes;
      - C;
      - tau per variant;
      - alpha = 1;
      - the spline configuration;
      - the thresholds;
      - the endpoints and SESOI (+0.005 PR-AUC, -0.002 log-loss, selected after the pilot);
      - the W=120 rule and its metadata sha256.
      Copy the compact manifest, session tables and pilot-recompute summary into
      evidence/freeze_20261128/.
C. Update EXTERNAL-CHECK-PROTOCOL.md with the frozen values. Mark it "frozen (manifest sha256 …), external
   check NOT run". Update the plan checklist.
D. STOP. Show the owner the completed frozen protocol, the session-overlap tables and the pilot recompute under
   cap = min(d_a, C) and the W=120 mask. Wait for explicit approval before stage 2 (scripts/external_check.py).
```

**Other pending owner-approved items** (see docs/plans/upstream-integration-plan.md and workstreams.md):
- Git consolidation steps. Each step needs approval, and `gh` must be installed first.
- E-A1, the fair fixed-memory comparison of packed rows vs plain bitmaps vs RRR, with equivalent streaming. It is on the roadmap, not started.
- Two repository tests (`tests/test_retrieval_scaling`) were refused by the memory-admission guard (about 4.4–4.5 GiB free) when the docs commit was tested. Rerun them with more free memory.

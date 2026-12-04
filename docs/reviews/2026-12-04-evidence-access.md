# External-grader evidence access — 2026-12-04

Audit target: `research-closure-20261203` (`f7b6f0e1a245ba001c722eb277b13fe15460e348`).
This assessment assumes the grader can read the repository but has no access to private S3
or the researcher's local files. See the [numerical ledger](2026-12-04-numerical-reference-ledger.md)
for the actual verification level of each claim.

## What GitHub alone supports

| Artifact available in Git | What a grader can independently do | What it does not establish |
|---|---|---|
| `docs/results/tables/*.csv` | Check displayed means, ratios, units, rounding, outcome counts, stated paired intervals and claim categories | Most group tables omit individual repeats; a stated CI cannot generally be recomputed from its endpoints |
| `configs/bench/`, workload specs, frozen registers, code and tags | Inspect intended configurations, estimators, matching rules, metrics and acceptance criteria | Actual execution, correct input hashes or run completion without records |
| `docs/research/mse-evaluation/evidence/predictions.csv.gz` and metric tables | Recompute all raw/clipped OOF point metrics and conditional day-block intervals; verify file integrity | Refit original models without input features/CAL data; independently reproduce Opus's filtered refits |
| Adaptive trace evidence, config and hashes | Check request arithmetic, occupancy, selected response delays and recorded attribution tables | Independently reconstruct all signal bits or released-label schedules without original attempts/workload plans |
| M1–M3 / M4-Q / M4-M1 compact evidence | Recompute byte ratios, summarized trial counts and selected timing/memory ratios; inspect provenance | Re-run independent exactness or reconstruct all trial-level timing distributions from summaries alone |
| Reproducibility CSV subsets | Check 175 recorded model comparisons, 96 claim rows and the disclosed nested-arm exception | Rehash all three original prediction archives or inspect all 1,256 identity /3,395 performance comparisons |
| Review history and closure publication manifests | See approved scope, post-hoc exceptions, source URIs and known limitations | Obtain private files merely by knowing a URI or SHA-256 |
| This audit's `calculations.json`, script and SHA-256 manifest | Inspect exact numerical recomputations and 917 raw-source file identities; rerun the same arithmetic if source access is supplied | Treat the audit's extracted results as an independently accessible raw archive |

In particular, committed MSE predictions are substantially stronger evidence than a report-only
metric table. Preserve them; they allow meaningful verification without private network data.

## Evidence currently inaccessible to a GitHub-only grader

1. **Final AWS attempt-level records and arrays.** Original per-repeat `run.json`, events,
   confusion matrices, predictions, retrieval arm records and job memory envelopes are primarily
   under private `s3://cse542-g15/results/pipeline_runner/`. This audit used preserved local
   copies and verified the used files against attempt manifests.
2. **Full final-v2 per-run package.** `tables/per-run/pipeline_runs.csv`,
   `retrieval_runs.csv`, `e5_deployments.csv`, per-instance costs and the complete matrix audit
   are under private `s3://cse542-g15/results/final-evaluation/v2/`.
   Git's curated subsets are not interchangeable with the complete per-run tables.
3. **Full three-campaign comparison and campaign records.** Private
   `s3://cse542-g15/results/reproducibility/comparison/`, `run-002/` and `run-003/`.
   The 1,255/1,256 and 298/3,395 counts were recounted from the full comparison package here,
   not newly rederived from three raw campaigns.
4. **Pinned workload labels, feature shards and CAL-d1 records.** The public CESNET source
   and deterministic generator are described in the repository, but the exact staged workloads
   and campaign arrays are not committed. Rebuilding them is not the same as being able to inspect
   the historical arrays immediately. No raw traffic data is needed in a minimal grading bundle.
5. **Original M4-Q/M4-M1 trial logs and index files.** Compact reports and hashes exist in Git;
   complete per-trial logs and staged arrays are historical local/archive evidence. This audit
   did not certify a private S3 object for every original prior-study log.
6. **Opus filtered-MSE refit outputs and QR/parity calculations.** The review is committed, but
   the filtered OOF arrays, full CI endpoints and computation output were not found in the
   committed MSE bundle. These are attributed review results. Do not manufacture them from
   the frozen predictions; excluding rows from existing predictions is not equivalent to refitting.
7. **Full closure unit-test log.** The local original was read and its hash recorded; the result
   excerpt is in this audit. Neither the full log nor the final 653-test result was in the tagged
   results summary. Older test reports are different snapshots.
8. **Earlier Rust/Spark and Android raw evidence.** Private cloud archives and/or local fold
   arrays are needed for the historical claims enumerated at the end of the ledger.
   Android source/fold data should not be copied merely to make a summary look self-contained.

## Minimum additional evidence recommended

No new experiments or model fitting are necessary. The smallest useful improvement is a
**sanitized, compact grading archive of existing evidence**, committed in a subsequent approved
documentation/evidence change or provided directly to the grader:

1. **Per-run scalar tables and complete comparison counts.** Include final-v2 pipeline and
   retrieval per-run rows, the 608 matched-tenure table, matrix audit, and full comparison tier
   A–E tables. Retain workload IDs, cell IDs, repeats, metric units, outcomes and source hashes.
   Remove unnecessary local paths, host/account identifiers and free-text environment details.
   These small files make most mean/CI and denominator checks possible without S3.
2. **Minimal claim-specific measurements.** Include sanitized retrieval `record.json` metric
   fields for the headline 5M and R4 cells; selected job-envelope memory limits/peaks; E5 update
   batch/action/reason records; and the two successful Spark steady-state counts/times and trace
   hashes. Include original source-file SHA-256 values and document every omitted field.
   This is stronger than copying another prose summary.
3. **Privacy-preserving statistical sufficient counts.** Existing per-batch evaluation class
   confusion counts, day identifiers and anonymous workload IDs would permit paired macro-F1
   bootstrap verification without row identities, IPs, raw traffic features or per-flow labels.
   Derive only from preserved arrays and label any such extraction as an audit artifact.
4. **Test log evidence.** A sanitized full closure log or exact relevant transcript excerpt,
   original log hash, interpreter/platform, skipped count and tested code/tree identity.
   Do not replace historical failures with only the later success.
5. **Only if the sensitivity is prominently cited:** preserve Opus's already-existing
   filtered-refit metric/CI outputs and reproduction notes, if available. Otherwise cite
   the review explicitly and keep it secondary; do not rerun it under this audit.

The highest-value minimal set is **items 1 and 4**, plus selected raw scalar records from item 2.
Item 3 is warranted if the professor is expected to recompute paired intervals independently.
Full datasets, model binaries, million-row feature matrices and credentials are unnecessary.
The committed audit calculation file is a useful map, not a substitute for these original records.

## Publication/privacy boundaries

- This audit made **no S3 writes** and changed no historical artifact.
- Its new calculation output contains numerical observations, source hashes and bucket/object
  references, not raw private datasets, credentials, row-level network features or personal paths.
- The adaptive S3 publication sanitized only its unnecessary absolute config path; the original
  manifest remains historical Git evidence. Its source-output checksum list describes the
  original generator output, while the publication checksum list describes the sanitized copy.
- Before committing any recommended raw subset, review fields and keep an explicit sanitization
  map and new checksums. Do not rewrite the original digest or imply a sanitized file is byte-identical.

**Bottom line:** GitHub already supports inspection and substantial numerical cross-checking,
especially for MSE. It does not yet support a complete independent audit of all AWS and historical
claims without additional evidence access. Use the ledger's verification labels in the report.

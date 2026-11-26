# Curated local experiment archive

A 198-file aggregate archive is available under `s3://cse542-g15/results/kalvin_local/`.
It contains completed benchmark summaries, certificates, manifests, RSS CSV files and compact JSON/Markdown reports from sibling CSE542 worktrees.

## Verification

- AWS profile: `cse542`
- Local files selected: 198 unique SHA-256 identities
- Local aggregate size: 4,214,644 bytes
- Upload failures: 0
- Remote verification failures: 0
- Existing shared `results/retrieval/` and `results/psi_dev/` artifacts were not duplicated.

The verification record includes source worktree, source commit, local size, SHA-256, archive key and remote ETag/size.

## Major categories

- Native Rust kNN matched, RSS and wire trials
- Four-arm bitmap/packed kNN certificates and plans
- Bitmap and Mantis-inspired indexing summaries
- Rust/index optimization benchmark summaries and logs
- KNN technical review and aggregate trial records
- Completed retraining summaries and selected aggregate replay evidence
- PSI and retrieval aggregate summaries already linked in existing AWS documentation

Browse the archive:

```sh
aws s3 ls s3://cse542-g15/results/kalvin_local/ --recursive --profile cse542
```

Download it:

```sh
aws s3 cp s3://cse542-g15/results/kalvin_local/ local_kalvin_archive/ --recursive --profile cse542
```

## Exclusions

Raw datasets, replay stores, restricted/final-test data, virtual environments, build caches and credentials were excluded. Large or uncertain replay/parity fixtures were skipped and are listed separately in the local archive inventory but not uploaded.

This archive does not imply that every linked result is independently reproducible from the uploaded aggregates alone. Use the source commit, plan/manifest and linked detailed guide to determine required inputs and commands.

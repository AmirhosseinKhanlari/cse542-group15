# Proposed MSE S3 publication — pending independent review

**Status: published after Opus review and owner authorization.** The text below records the original
proposal. The publication used `s3://cse542-g15/results/research/mse-evaluation/run-20261203-local1/`.
All 22 objects were created with `If-None-Match: *`, downloaded independently and SHA-256 verified.
The root `SHA256SUMS` has SHA-256
`169af58680d1e7891c70b73a9a29a17e4ebca9affda06bc232408a30dd24df45`.
No EC2 instances were launched.

Proposed immutable prefix:
`s3://cse542-g15/results/research/mse-evaluation/run-20261203-local1/`.
Confirm the prefix is empty and choose another version if it is not; never overwrite existing objects.

| Proposed objects under prefix | Local source | Integrity / meaning |
|---|---|---|
| `evidence/*` | `docs/research/mse-evaluation/evidence/` | Exact file list and SHA-256 values in [`evidence/SHA256SUMS`](evidence/SHA256SUMS); compressed predictions contain all OOF rows |
| `protocol/analysis.yaml` | `configs/research/mse-evaluation/analysis.yaml` | SHA-256 `3161d40cb8bf9fa6f31da44380c2bf4d58f62a716f75c9f26a220e8067fb3346`; committed before fit |
| `protocol/analysis-addendum.yaml` | `configs/research/mse-evaluation/analysis-addendum.yaml` | SHA-256 `53a6d6c875dba976e468805365ef5d44e2842386cd25d9c20727e4935da67c8c`; explicitly post-run |
| `code/mse_evaluation.py` | `experiments/mse_evaluation.py` | SHA-256 `91d1e6069ef7686b854bc1ba563ddd340d0429388990594613d5c5da0d5a209a`; run execution commit `67f341b` |
| `environment/uv.lock` | `uv.lock` | SHA-256 `744c62a69215096fba9726801f3b6ca415b5992641fc725723e0fd3886226dcc`; actual versions are recorded in the run manifest |
| `tests/test_mse_evaluation.py` | `tests/test_mse_evaluation.py` | SHA-256 `6cdb4deae2500401fdfed4721978abbf2a537090bdd961c7702a8d5fbaae4136`; tests committed at `11e85b0` |
| `original-output/*` | `results/research/mse-evaluation/run-20261203-local1/` | Optional original CRLF outputs including 35,615,264-byte `predictions.csv`; original hashes in [`source-output-SHA256SUMS.txt`](evidence/source-output-SHA256SUMS.txt). The Git bundle normalizes CSVs and gzip-compresses predictions without changing their decompressed bytes. |

The run's raw attempt locations and digests are in the protocol and `evidence/run_manifest.json`; original
campaign artifacts stay at their existing S3 URIs and are **not copied or replaced**. The complete local suite
log is not in this bundle; its SHA-256 is in the result report.

After explicit approval: assemble a fresh local staging directory, generate a file-level SHA-256 manifest that
includes this proposal, final result report, Git execution/config commits, the exact chosen objects and the
destination URI; perform create-only writes, independently download each object, verify bytes/checksums, then
commit the validated URI and verification record. A Git push must not trigger artifact publication.

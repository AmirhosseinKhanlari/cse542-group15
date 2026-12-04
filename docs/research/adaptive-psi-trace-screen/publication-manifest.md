# Proposed adaptive PSI S3 publication — pending independent review

**Status: published after Opus review and owner authorization.** The text below records the original
proposal. The publication used `s3://cse542-g15/results/research/adaptive-psi/trace-run-20261203-local9/`.
All 18 objects were created with `If-None-Match: *`, downloaded independently and SHA-256 verified.
The root `SHA256SUMS` has SHA-256
`84769368597fec14498f6cf039a198370c9377f75f1adb7bf2effd17798a35ec`.
The publication copy replaces only the personal absolute `config_path` in `evidence/trace_run_manifest.json`
with the repository-relative path and regenerates the evidence checksums. The original committed manifest
and original source-output checksums remain unchanged; `PUBLICATION.txt` explains the distinction.

Proposed immutable prefix:
`s3://cse542-g15/results/research/adaptive-psi/trace-run-20261203-local9/`.
Confirm the prefix is empty; choose a different version if it is not. Never overwrite objects.

| Proposed objects under prefix | Local source | Integrity and provenance |
|---|---|---|
| `evidence/*` | `docs/research/adaptive-psi-trace-screen/evidence/` | Exact file list and hashes in [`evidence/SHA256SUMS`](evidence/SHA256SUMS); source-output hashes are separately preserved there |
| `protocol/trace-screen.yaml` | `configs/research/adaptive-psi/trace-screen.yaml` | SHA-256 `ddd03368df8a8ff4b7d8ff3c9546a07df5b108977798b8b402848bf30d68b578`; register commit `f070f9587cbe761cda71beb86112807b742b00e4` |
| `code/adaptive_psi_policy.py` | `experiments/adaptive_psi_policy.py` | SHA-256 `b8577f78f49f2eccc395418ddee50252012cdd5f80254f0c8ccc58df6749c608`; execution commit `5263069389d5f43ef8eb8f907be93068dc3cb345` |
| `tests/test_adaptive_psi_policy.py` | `tests/test_adaptive_psi_policy.py` | SHA-256 `8381bb2daee7cd744e17ef99f4e7f68467017c116cdc04a2554c95433b3eaf63` |
| `environment/uv.lock` | `uv.lock` | SHA-256 `744c62a69215096fba9726801f3b6ca415b5992641fc725723e0fd3886226dcc`; actual environment is in the run manifest |
| `original-output/*` | `results/research/adaptive-psi/trace-run-20261203-local9/` | Optional original generator files; hashes in [`source-output-SHA256SUMS.txt`](evidence/source-output-SHA256SUMS.txt). Committed CSVs normalize line endings. |

Inputs remain at their existing locations; the register and run manifest identify their hashes.
After approval, assemble a fresh staging directory with the final report and this proposal, generate
a file-level SHA-256 manifest including chosen objects, destination and Git commits, perform create-only
writes, independently download and verify each object, and commit the verified URI and readback record.
A Git push must not trigger publication.

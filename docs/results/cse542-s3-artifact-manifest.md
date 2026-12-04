# CSE542 local research artifact inventory for independent audit

## Later research-closure publications

The two independently reviewed follow-up packages are not part of the historical inventory counts below.
The [closure artifact index](08-artifact-index.md#2026-12-03-research-closure-packages) records their
S3 prefixes, object counts, SHA-256 manifests, readback verification and adaptive manifest sanitization.

**Snapshot:** local worktree inventory at `f5e3dd4d6deb23dec9516671e008e815c233124b`, consolidated on the
`research/selective-familiarity` branch. This is an artifact inventory, not a new experiment or a claim that every
artifact is independently reproducible.

- **New evidence prefix:** `s3://cse542-g15/results/audit-consolidation/f5e3dd4-20261203/`
- This Markdown manifest is also published as `.../MANIFEST.md`; its authoritative version is the committed Git file.
- **Bucket/profile:** private bucket `cse542-g15`; profile `cse542`, region `us-east-2`. Credentials are not included.
- **Estimate before transfer:** 218.64 MiB for the initial plan, plus 0.73 MiB for nine distinct raw FAISS benchmark
  arrays identified during review. Final evidence transfer: **12,426 objects, 230,026,187 bytes (219.37 MiB)**,
  excluding the three small index objects.
- **Verification:** every new evidence object was sent with its SHA-256 checksum using a create-only S3 write, then
  independently downloaded and SHA-256 checked. **12,426 passed; zero failed.** The three index objects were also
  created without overwrite and independently read back and verified. No EC2 resources were launched.

## Full file-level index

| Index | S3 object | SHA-256 |
|---|---|---|
| Local-path, checkout-commit, size, SHA-256, S3 URI and disposition CSV (gzip) | `.../inventory.csv.gz` | `183170972129393b789a616fbdd46c7aa938ebabbbf3b82116a2e998ee87db56` |
| Checksums for all newly uploaded evidence objects | `.../SHA256SUMS` | `a289cd54ea16c6bb85c039e6a9a1180de14af7b07d49ecf7bddd871f6f9abe24` |
| Worktree-level inventory summary | `.../inventory-summary.json` | `8fab5cf77fd5aacec4b7152f0a39383ace6f5c3696dc682cbfb1b072e6cd03d9` |

`.../` in the table means the new evidence prefix above. The index lists **64,581 selected local paths**:
12,426 new objects, 48,496 paths matched by SHA-256 to existing S3 archive content, and 3,659 duplicate-content
paths mapped to canonical S3 objects. New objects preserve their original path under
`worktrees/<worktree-name>/<repository-relative-path>`. Identical-content aliases intentionally point to the
canonical object's S3 URI rather than creating redundant copies; use the index's `relative_path` and `s3_uri`
columns to reconstruct the original paths.

`worktree_checkout_commit` is the worktree's HEAD at inventory time, **not necessarily the commit that executed an
experiment**. Prefer a run's own configuration, run record, provenance file or prediction digest where present.
Tracked results, configs, code and the selective-familiarity report are available from Git at their respective
checkout commits and were not duplicated solely because they are tracked. The index covers selected ignored and
untracked evidence under `results/` and experiment evidence/result/artifact subdirectories; it is not a full-disk
inventory. The summary includes worktree scan counts and explicit excluded categories.

## Windows / WSL retrieval

Configure read access to the private bucket and the appropriate local AWS profile first; `cse542` is the profile used
on the Mac and need not already exist on Windows. With AWS CLI v2:

```bash
export AWS_PROFILE=cse542 AWS_REGION=us-east-2
export AUDIT=s3://cse542-g15/results/audit-consolidation/f5e3dd4-20261203
mkdir -p cse542-audit && cd cse542-audit
aws s3 cp "$AUDIT/inventory.csv.gz" .
echo '183170972129393b789a616fbdd46c7aa938ebabbbf3b82116a2e998ee87db56  inventory.csv.gz' | sha256sum -c -
gzip -dc inventory.csv.gz | head -20
```

To retrieve **all new objects** in their canonical worktree-relative paths and verify them, allow approximately
220 MiB plus filesystem overhead:

```bash
aws s3 sync "$AUDIT/" .
echo 'a289cd54ea16c6bb85c039e6a9a1180de14af7b07d49ecf7bddd871f6f9abe24  SHA256SUMS' | sha256sum -c -
sha256sum -c SHA256SUMS
```

This sync does not retrieve aliases pointing into the existing archives. To retrieve one indexed item, copy its
`s3_uri` to the desired `relative_path` and compare it with the row's `sha256`; use a CSV parser rather than
splitting on commas. Fetching all alias targets may download far more than 220 MiB.

## Major experiment families and provenance

Paths below are relative to the named worktree; the inventory CSV maps individual local paths and content-identical
aliases to their exact S3 URI. New objects are under the new prefix unless an index row points to a pre-existing
archive. Checkout HEADs identify the snapshot, not necessarily execution commits.

| Experiment family | Local paths / worktree | Checkout HEAD | Evidence location |
|---|---|---|---|
| Selective familiarity, S0/S1 | `docs/results/selective-familiarity/`, `docs/research/selective-familiarity/`, `configs/research/selective_familiarity.json` in `cse542-group15` | `f5e3dd4d6deb23dec9516671e008e815c233124b` | Git; six original Rk attempts below; related local evidence in indexed worktree prefix |
| Local replay, drift, retraining, hybrid RF+kNN, FAISS, MST and follow-ups | `cse542-group15/results/` | `f5e3dd4d6deb23dec9516671e008e815c233124b` | `worktrees/cse542-group15/results/`; per-file aliases in index |
| Pipeline ablation and local benchmark cells | `pipeline-ablation/results/bench/` | `61232e7da0c75440ae4697bfbfa13983cec96926` | `worktrees/pipeline-ablation/results/bench/` |
| Final evaluation, collected AWS runner summaries and reproducibility campaigns | `cse542-final-integration/results/` | `734c85c536e2bcd3d6634f7840cdacdbb93bdc29` | Existing `results/final-evaluation/v2/`, `results/pipeline_runner/`, `results/reproducibility/`; missing local summaries under indexed worktree prefix |
| Mantis/bitmap AWS integration | `cse542-aws-mantis-bitmap-integration/results/` | `17d07e221affe697b55ef6bc01523352cef97738` | `worktrees/cse542-aws-mantis-bitmap-integration/results/` and aliases |
| AWS Rust and retrieval trials | `cse542-aws-rust/results/` | `56e2f8aa60bc3726cd9957889e6e6d75a0913d6a` | `worktrees/cse542-aws-rust/results/`; existing `results/rust_aws/`, `results/retrieval/` and `results/kalvin_local/` |
| Bitmap, kNN and index optimization | `cse542-bitmap/results/`, `cse542-bitmap-knn/results/`, `cse542-knn/results/`, `cse542-index-optimization/results/`, `rust-knn-evaluation/results/` | `8f6a8acafe4a8bc0e7749ddfc4dafcb50a16960a`, `09d1243518883cc77bd7481da8a5f5415feee4c8`, `e00d6962190cb5ff9bf74e189ef308970b813942`, `fdcc758967d94374044b645f29290926d16582d1`, `41a61141c39c6fa612ea098b14a2766edc82d310` respectively | Corresponding `worktrees/<name>/results/` and index aliases |
| PSI historical familiarity and reproducibility launch | `cse542-psi-historical-familiarity/results/`, `cse542-repro-launch/results/` | `ef13e5a837af35d23ae68f803efdd3336611fb5f`, `dc335cc1de6dc6b72f435b894bea6bb264f391ae` | Corresponding indexed worktree prefixes |

The separate `cse542-psi-historical-familiarity` worktree also had four modified **tracked** documentation files;
they were not committed, overwritten, or represented as the checkout commit's contents. Other scanned worktrees had
no tracked modifications. Uncommitted or untracked content outside the scoped result/evidence directories was not
inventoried.

### Previously published S3 evidence

The archive comparison read and SHA-256 hashed all 200 currently listed objects under
`s3://cse542-g15/results/kalvin_local/`, and matched local files against the published final-evaluation checksum list
and **780** S3 raw-attempt `SHA256SUMS` manifests. A remote manifest entry matching a local hash is recorded as an
existing object; unlike newly uploaded objects, every existing raw object was **not** re-downloaded in this audit.
Existing packages have their own provenance and verification records:

- `s3://cse542-g15/results/final-evaluation/v2/` — final tables, manifests, configurations and checksums;
  [handoff](../plans/final-results-handoff.md).
- `s3://cse542-g15/results/pipeline_runner/` — raw final attempt files and their `SHA256SUMS`.
- `s3://cse542-g15/results/reproducibility/` — repeat campaigns and comparison evidence.
- `s3://cse542-g15/results/kalvin_local/` — previous curated local archive;
  [archive notes](../experiment-results/kalvin-local-s3-archive.md).
- `s3://cse542-g15/results/retrieval/`, `results/psi_dev/`, `results/rust_aws/`, `results/spark/` — earlier
  published experiment families. These prefixes were identified, not exhaustively rehashed in this inventory.

The six selective-familiarity Rk attempts, including recorded STREAM predictions, probabilities, row IDs and `d₁`,
are already published:

| Workload | Existing attempt prefix under `s3://cse542-g15/results/pipeline_runner/` |
|---|---|
| S0 | `final-systems-p0-202611300248/attempts/Rk-93fb83808910.ed32aa9873/1/` |
| S1 fold 0 | `final-p1-202611300251/attempts/Rk-615d0042125c.7a7408eba2/1/` |
| S1 fold 1 | `final-p1-202611300251/attempts/Rk-9890419c66fb.3fba030a1b/1/` |
| S1 fold 2 | `final-p1-202611300251/attempts/Rk-398ae241a359.3531da323c/1/` |
| S1 fold 3 | `final-p1-202611300251/attempts/Rk-78c31b24b24e.50d537cba5/1/` |
| S1 fold 4 | `final-p1-202611300251/attempts/Rk-6479b16e8b28.0146ea547a/1/` |

## Exclusions and missing evidence

- Raw datasets, replay stores, model binaries, virtual environments, caches, temporary build artifacts, credentials,
  private keys and files with credential-like content were excluded. Most generic binary arrays were excluded;
  prediction/probability/row-ID arrays, evaluation batches and the selected raw FAISS benchmark arrays were included
  where not already archived. Binary indexes and model/replay artifacts should not be inferred to be present.
- The temporary selective-familiarity CAL caches and locally refitted RF model are **not** uploaded; the six recorded
  STREAM inputs are already on S3, but the package alone does not contain every local CAL intermediate. Reproduction
  may require the separately managed workload inputs and rebuilding those intermediates; no rebuilding was performed
  here.
- Android historical-similarity per-fold `.npz` arrays referenced by `fold_arrays.sha256` were previously reported
  missing; their aggregate records and hashes are not a substitute for the arrays.
- The scan did not search unrelated Mac directories, external disks, every possible binary format, or remote prefixes
  not named above. Missing local paths, excluded files and absent execution provenance must not be treated as
  successful runs.

# Shared CESNET-TLS22 datasets

The private `s3://cse542-g15/datasets/cesnet-tls22/v1/` repository is designed for two consumer contracts. **Checkpoint status:** the pipeline workload recipes are published and round-trip verified; retrieval recipes await final dataset verification/publication. No EC2 resources were launched.

* **Retrieval (planned):** `familiarity/fold0/{447000,1000000,2000000}/recipe.json` will resolve a fixed query set and the shards needed up to that size. The first 447K rows have the physical order of the prior native AWS benchmark. Suffix shards contain actual eligible historical flows in hash order. All sizes use the *same* 1,024 evaluation flows. `schema.json` supplies FS-B feature order, bin edges and counts, and the FS-A column indices. The identity arrays contain source `ID` (`row_uid`), day and row position; these are not features. The currently verified local XS-only candidate has 2,229,793 eligible historical rows total; it cannot reach 5M. Those retrieval arrays are neutral-label and contain no APP/CATEGORY training sidecar. The existing pipeline recipes are self-contained but are not joined to the retrieval prefixes. Any future classifier join must preserve its own role/label-release manifest and store labels separately from features.
* **Classification:** `pipeline/<workload_id>/recipe.json` restores the existing `manifest.json`, `schema.json`, feature Parquet, label sidecars, release plan and stream schedule at their original relative paths. Use `pipeline.workload.reader.Workload` and `StreamReader` in the pipeline checkout. `manifest.files[*].sha256` pins file bytes; `content_id` pins decoded content. The existing 100K scenarios each have 40K TRAIN, 10K CAL, 10K HOLD and 40K STREAM. Only the coordinator may consume delayed labels. Their schema IDs are distinct from familiarity's 22/110-column retrieval schemas (and from their post-constant-drop 21/109-column classifier sets). The familiarity shards are **not** additional TRAIN rows for those manifests. A new workload using more TRAIN history requires the pipeline's role/holdout policy, its own edge fit, hashes and new IDs.

Objects under `sha256/<hex>` are shared across sizes/workloads. The eventual 447K retrieval recipe reuses the original verified A/B reference and query objects; retain those base objects while its recipe is in use. Recipe publication is conditional, last, and never replaces existing bytes. Every new object uses a full-object SHA-256 checksum checked by S3; legacy objects without that checksum are streamed and rehashed. Retrieval rechecks every file locally. Recipes carry attribution and license. Keep raw archives, signed download redirects and deployment credentials out of Git and S3. The dataset is [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); see [source provenance](../../experiments/cesnet-tls22/DATASET.md). No raw upload is needed.

## Restore existing pipeline workload (verified)

For example, the already-published workload `165ae9a97ebaeebc82f7f8d8acef6edc9d7fa6aa8b537717322673b492056438` has recipe SHA-256 `d649c1e63c72039ba873f20fd4034a36942ecb45608feda189135d37a60a812a`. The recipe sidecar is written outside the workload directory so it does not violate the pipeline manifest's closed-file-set check:

```bash
export AWS_PROFILE=cse542 AWS_REGION=us-east-2
python experiments/cesnet-tls22/shared/repository.py fetch \
  pipeline/165ae9a97ebaeebc82f7f8d8acef6edc9d7fa6aa8b537717322673b492056438 \
  d649c1e63c72039ba873f20fd4034a36942ecb45608feda189135d37a60a812a \
  ~/data/pipeline-workloads/165ae9a97ebaeebc82f7f8d8acef6edc9d7fa6aa8b537717322673b492056438
```

The local round-trip was verified with the pipeline's `manifest.verify(..., content=True)`; both file SHA-256s and semantic `content_id` matched.

## Rebuild from historical inputs

From this worktree, Python 3.12 with NumPy, pandas, PyArrow, PyTables, psutil, boto3 and certifi:

```bash
S=experiments/cesnet-tls22/shared
export AWS_PROFILE=cse542 AWS_REGION=us-east-2
python "$S/prepare.py" ~/data/cesnet-tls22 \
  results/aws-mantis-local-TY1vEwgM/aws-pkg-A \
  results/aws-mantis-local-TY1vEwgM/aws-pkg-B results/shared-xs/rebuilt
python "$S/repository.py" publish retrieval results/shared-xs/rebuilt
for p in ../pipeline-ablation/results/bench/artifacts-linux/workloads/*; do
  python "$S/repository.py" publish pipeline "$p"
done
```

Use a fresh output directory. The existing familiarity M2 rank/key Parquets and `prep_447k/fold0/prepared.json` must match their pinned digests. The legacy A/B packages are recoverable from `s3://cse542-g15/results/rust_aws/mantis-single/mantis-full-20261129T045124Z/inputs/pkg-{A,B}/` with `aws s3 cp --recursive`. `prepare.py` reads raw XS in 16,384-row chunks, projects with `cesnet_tls22_prepare.project`, and applies the historical edges with `drift_psi.bin_indices`. A disk-backed SQLite unique index enforces distinct source IDs and hash keys; writes are at most 65,536 rows. The frozen A/B base and all queries must reproduce the archived packages. Reserve several GiB of disk for sorting and temporary outputs.

After an approved retrieval publication, restore and assemble without loading a full matrix into RAM:

```bash
python experiments/cesnet-tls22/shared/repository.py fetch \
  familiarity/fold0/2000000 <RECIPE_SHA256> results/shared-xs/download-2m
python experiments/cesnet-tls22/shared/assemble.py \
  results/shared-xs/download-2m 2000000 results/shared-xs/stage-2m
```

The assembler verifies the recipe, manifest and every listed object before writing contiguous `reference-A/B.npy`, fixed `queries-A/B.npy`, `counts-A/B.npy`, row identities and (when present) separate reference label metadata. Record each recipe digest from the successful publication receipt; do not guess it.

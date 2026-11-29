# Shared CESNET-TLS22 datasets

The private `s3://cse542-g15/datasets/cesnet-tls22/v1/` repository is designed for two consumer contracts. **Status (2026-11-29):** the pipeline workload recipes are published and round-trip verified. The retrieval release `w40full-r1` (nested 447K / 1M / 2M / 5M references from the complete W40 archive) is described [below](#full-w40-retrieval-release-w40full-r1). The XS-only candidate described in the next paragraph was superseded by it and was never published. No EC2 resources were launched.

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

## Full-W40 retrieval release `w40full-r1`

**What it is.** Nested references for familiarity fold 0: 447,000 / 1,000,000 / 2,000,000 / 5,000,000 rows, plus the unchanged 1,024 fixed queries, the C1/C2 calibration roles, the 70K evaluation role and per-shard oracle histograms. Every row is a real flow; nothing is duplicated. Features (22 FS-A, 110 FS-B), bin edges and counts are the **frozen** fold-0 schema for every size (`schema.json` is byte-identical to the XS-only preparation). No refit edges are used.

**Eligible history.** The complete W40 `flows-*.csv.gz` members of the fold's H days (D04/D05/D06/D09) hold 46,507,013 flows. Of these, 12,099,280 belong to the 47 held-out APPs and 921,760 match a prior XS sample row by content and are excluded, leaving **33,485,973 new eligible flows**. With the 447K base, **33,932,973 eligible historical rows** are available, so 5M is reached (10M or more would also be possible; it was not requested).

| Day | CSV flows | XS rows (all found) | Prior-sample content matches excluded | Held-out APP | Eligible new |
|---|---:|---:|---:|---:|---:|
| D20211004 | 15,200,442 | 1,074,760 | 304,493 | 4,030,587 | 10,865,362 |
| D20211005 | 12,877,157 | 910,273 | 254,674 | 3,172,558 | 9,449,925 |
| D20211006 | 11,994,945 | 849,231 | 236,729 | 3,086,403 | 8,671,813 |
| D20211009 | 6,434,469 | 454,604 | 125,864 | 1,809,732 | 4,498,873 |

**Construction (`prepare_w40.py`, `w40csv.py`).**
- **Base:** rows 0..446,999 are the archived 447K base, byte-identical to the S3 objects of the prior AWS run, in archived physical order.
- **Suffix:** eligible full-W40 rows in ascending `mix64(CSV ID ^ mix64(day index ^ mix64(20261129)))` order. Sizes are prefixes, so every smaller set is contained in every larger one.
- **Join:** the CSV `ID` is not the XS `ID`, so CSV and XS rows are joined by a 128-bit fingerprint over every raw field except `ID`/APP/CATEGORY, using XS dtypes.

**Partition rules (fail closed).**
- Only H days are read. C1/C2 days and W41 are never read.
- Held-out APPs are excluded. CSV names are mapped to XS codes through content-joined rows; the mapping must be a bijection, and all 47 held-out codes must be mapped.
- Any CSV row whose content equals a row of the prior XS W40 sample (global ranks 0..1,399,999, all days: M2 sample, base, edge fit, C1/C2 draws) is excluded, including content twins.
- Every XS row of each H day must be found in its day's CSV with identical frozen bins. 3,288,868 XS rows were checked, with 0 missing and 0 bin mismatches.

**Edge cases and resources.**
- **Unmapped APP names:** four CSV APP names (`apple-siri`, `ksrzis`, `wikimedia-commons`, `xiaomi-account`; 53 eligible rows in total) occur in no XS code. Because the mapping is a bijection that covers every held-out code, they are provably not held out. Their label sidecar value is APP = −1, and the names are kept in `w40-provenance.json`. The 5M prefix contains 2 such rows.
- **Day mix:** every prefix has the eligible pool's day mix to within 0.1 percentage points.
- **Cost:** 939 s wall, 1.13 GB peak RSS, about 6.3 GB of temporary on-disk spool (deleted). The output is 761 MB for 5M (A+B, keys, labels, fixed roles).
- **Fail-closed rerun:** a first run failed closed because those four names were unmapped (log kept as `shared-w40/r1-failclosed-apps.log`). The mapping evidence was then widened to every unambiguous content group, and the gate was changed to require every held-out code to be mapped.

**Files.**
- `ref-{A,B}-<start>.npy` (int8), `keys-<start>.npy` (`row_uid` i8, `day` i4, `source_position` i8) and `labels-<start>.npy` (APP, CATEGORY i2) per shard. Shards are [0, 447K), [447K, 1M), [1M, 2M), then 1M-row shards to 5M.
- **Identity namespaces:** `row_uid >> 32` is 0 for XS rows (XS `ID`, XS row) and 1 for full-CSV rows (CSV `ID`, CSV data line).
- `queries-{A,B}.npy` and `query-keys.npy` hold the fixed 1,024 W41 queries, which equal `eval-E-*[:1024]`.
- `cal-C1-*`, `cal-C2-*` and `eval-E-*` hold the bins, keys and **separate** label sidecars of the calibration and evaluation roles. `eval-E-known.npy` is the known/unknown APP flag. Labels are evaluation metadata and never retrieval features.
- `oracle-{A,B}-<start>.npy`: additive per-shard int64 `[1024, F+1]` distance histograms (`oracle.py shards`). A size's oracle is the sum over its shards. `manifest.oracles.*.sum_c_order_int64_sha256` pins each sum, and `assemble.py` checks it.
- `w40-provenance.json` records the CSV member SHA-256s (each checked against the fetch manifest before use), the per-day inventory, the APP/CATEGORY mappings, timings and the preparation script hashes.

### Published recipes (2026-11-29; verified by a fresh fetch, assembly and oracle-sum check of every size)

| Rows | Recipe | Recipe SHA-256 | Files | Bytes fetched |
|---:|---|---|---:|---:|
| 447,000 | `s3://cse542-g15/datasets/cesnet-tls22/v1/familiarity/fold0/w40full-r1/447000/recipe.json` | `a647a00a76e81f6b1e5e77fa6da2bed8ec32230233ff5bc76d40c3cc11e62768` | 27 | 88,261,148 |
| 1,000,000 | `…/w40full-r1/1000000/recipe.json` | `c7fac4cae40732b09dce04ed5c5967190d52fcc09ee3369ad4bfdfd261c68d5f` | 33 | 175,627,708 |
| 2,000,000 | `…/w40full-r1/2000000/recipe.json` | `082f38bdb03f6cbbe401db494deb1e75fe4ba715730ee73ca51fcd4221a6fbf8` | 39 | 332,726,268 |
| 5,000,000 | `…/w40full-r1/5000000/recipe.json` | `7331a3b277d9a6496d4e640803f5912c967e846eeba4a9ddb4fffc31adc8945e` | 57 | 804,021,948 |

**What each recipe holds.**
- Each recipe lists the shards of its prefix plus the shared files: schema, counts, queries, fixed roles, oracle partials of its shards, `w40-provenance.json` and the dataset `manifest.json`.
- It also carries a `preparation` block: the commands, and `scripts_commit` `0677124bbbaf98c680c1f8a212ef84bef6d24e08`, whose `prepare_w40.py`, `w40csv.py` and `prepare.py` bytes were verified against the hashes recorded during preparation before publishing.

**Storage and sharing.**
- Content objects are shared across sizes. The release added 103 objects / 856 MB under `v1`, against 1.40 GB if each size were stored separately.
- The 447K A/B base and query arrays reuse the verified objects of the earlier AWS run (`results/rust_aws/mantis-single/mantis-full-20261129T045124Z/inputs/`). Keep those objects while these recipes are in use.

**Costs.**
- S3 Standard storage is about $0.020 per month (0.86 GB × $0.023/GB-month).
- Same-region S3 → EC2 transfer is free. Downloading the 5M recipe to a laptop is about 0.80 GB of internet egress, roughly $0.07.

**Safety.**
- Nothing existing was overwritten: uploads use `If-None-Match: *` and a full-object SHA-256 checksum.
- The bucket stays private, and IAM, ACL and public-access settings were not changed.
- No raw CSV or HDF5 was uploaded. Downloads from this host ran at about 0.6 MB/s; one transient connection error was resumed by rerunning `fetch`, which keeps verified files.

**Consumers:**

```bash
S=experiments/cesnet-tls22/shared; export AWS_PROFILE=cse542 AWS_REGION=us-east-2
python $S/repository.py fetch familiarity/fold0/w40full-r1/5000000 \
  7331a3b277d9a6496d4e640803f5912c967e846eeba4a9ddb4fffc31adc8945e DL-5M
python $S/assemble.py DL-5M 5000000 STAGE-5M      # reference-{A,B}.npy, oracle-{A,B}.npy, queries, keys, labels, roles
python $S/check_dataset.py DL-5M                  # optional, largest recipe only: independent integrity checks
```

The experiment scheduler stages the same recipes as `kind: recipe` inputs; see `experiments/cesnet-tls22/shared/experiment-inventory.json`.

**Independent checks.** `check_dataset.py` shares no code with the preparation. It checks hashes and closed file set, contiguous nested shards, schema range and completeness, FS-A = FS-B[:, A_columns], 5,000,000 unique identities, H days only, no held-out APP, role days and disjointness, and queries = E[:1024]. All checks pass. The base partial oracles equal the independently computed archived 447K oracles.

**Rebuild** (raw CSV members are fetched once with `fetch_w40.py`, never uploaded):

```bash
S=experiments/cesnet-tls22/shared; P=results/aws-mantis-local-TY1vEwgM
python $S/prepare_w40.py ~/data/cesnet-tls22 $P/aws-pkg-A $P/aws-pkg-B \
  ~/data/cesnet-tls22/raw/full/W-2021-40 OUT
python $S/check_dataset.py OUT
python $S/oracle.py shards OUT A ORACLES && python $S/oracle.py shards OUT B ORACLES
python $S/oracle.py register OUT ORACLES
```

# Retrieval scalability handoff (local checkpoint)

> **Superseded (2026-11-29):** next actions 1–6 below are done or replaced; see the [final report](../../../docs/developer/retrieval-final-report.md).
> - **Action 1 (AMD64 release CLI check):** the container hung in cargo under QEMU. It was replaced by an emulated exactness check of the pinned x86-64-v3 executable.
> - **Action 2 (XS-only v2):** superseded by the full-W40 release `w40full-r1` (33.9M eligible rows, 447K–5M published and verified).
> - **Actions 3–4:** the CSV-to-XS overlap check was implemented as a content join over every XS H-day row. The oracles were generated and verified.
> - **Action 5:** the native EC2 matrix is configured in `configs/mantis-aws-scalability.yaml`, with launch disabled.
> - Everything was committed locally.

**Branch:** `experiment/aws-mantis-bitmap-integration`
**Starting checkpoint:** `d09ab33` (the last push remains this commit).
**This checkpoint is intentionally local-only:** do not push/merge or start EC2. The next agent should review this file and the uncommitted/committed checkpoint before continuing.

## Completed in this checkpoint

### Streaming Ck

`BitmapKnnIndex::stream_neutral` in `rust/flow_index/src/bitmap_knn.rs` is a two-pass, bounded-read constructor for a complete `i8`/`i16` NPY reference and exactly one neutral class. It makes the same posting-major map, postings and class mask as materialized Ck, without holding the full feature matrix. Reads are capped at 8 MiB/chunk. Incremental SHA-256 over decoded reference bytes is compared across both passes; changed contents fail closed. Checked dimensions and fallible reserves guard the map, postings and class-mask allocations. This is **not** a general labeled/partial-reference API; missing reference bins are rejected. `mantis_bench ck-stream` reports build and persistent bytes, construction/ready RSS, query memory and exact outputs.

Tests compare the internal arrays, full histograms and votes against materialized Ck over row counts straddling 64-bit bitmap boundaries and partial chunks, with different read sizes, missing/OOV queries and an explicit three-way exact tie. Negative cases cover width, bin domain, missing reference values, zero chunk size, large-shape overflow and changed input between passes. Incremental SHA tests cover block boundaries.

### Packed brute force reuse

The existing E-A1 implementation from `b2bdc4a755a15b1acd2259dfb3dba58b333ac18c` was reused in this worktree: `packed_stream.rs`, packed-array reopen helpers and `mantis_bench packed-build` / `packed-query`. It streams the existing 4-bit packed-row representation; no new packed format was designed. Mt Plain/Tokens and RRR/Tokens are already exposed by `build` / `query`.

### Checks already completed

- Native Rust: full `cargo test --manifest-path rust/flow_index/Cargo.toml --locked` passed all 72 unit/integration tests and doc tests, including `packed_stream`, streaming Ck, k-stop, Mantis and port regression suites. The existing multi-chunk Mantis integration tests took about 389 seconds. Release `mantis_bench` built successfully.
- Linux AMD64, 2 GiB memory and swap cap, two CPUs, no network: streaming Ck tests passed in the existing x86-64 container under QEMU after overriding the image's `-Ctarget-cpu=x86-64-v3` setting. This is **correctness-only**; no throughput ranking was taken from emulation.
- A prior local Ck baseline/stream smoke over the 447K FS-B reference produced identical `[2,1024,1]` vote arrays and `[1024,1,111]` cell arrays. Its timings were on the local Mac and are not benchmark evidence.
- `oracle.py` and `assemble.py` passed small synthetic shape/identity fixtures; all shared Python scripts compiled. The published pipeline workload round-trip passed `manifest.verify(..., content=True)` from the pipeline checkout without modifying it.
- The 447K five-arm exactness runs passed for both staged feature sets: FS-B at `results/shared-xs/packed-exactness-447k-r2/` against oracle shape `[1024,111]`, and FS-A at `results/shared-xs/packed-exactness-447k-A/` against `[1024,23]`. For all 1,024 fixed queries, Ck materialized, Ck-stream, packed brute force, Mt Plain/Tokens and Mt RRR/Tokens produced exact tie-inclusive votes for k=1 and k=10. Packed matched the full oracle histogram; k-stop arms matched every cell through the k=10 tie-inclusive cutoff and had a zero suffix. Query windows were 8. A separate FS-B batch-window-1 run at `results/shared-xs/packed-single-exactness-447k/` matched oracle votes for the first 16 queries on all five arms, and each binary checked its single-call answer against its window answer. These are local correctness runs only, not throughput comparisons. Logs, indexes and output arrays are ignored local artifacts.
- A second bounded Linux AMD64 CLI verification after packed integration is running; it will test both Ck constructors on 16 fixed queries against the independent oracle. Record its result before finalizing this handoff. The prior 4-test Linux unit run passed before packed was added.

Useful focused commands:

```bash
$HOME/.cargo/bin/cargo test --manifest-path rust/flow_index/Cargo.toml --lib streaming_tests
$HOME/.cargo/bin/cargo test --manifest-path rust/flow_index/Cargo.toml --lib sha256::tests
$HOME/.cargo/bin/cargo test --manifest-path rust/flow_index/Cargo.toml --test kstop --test port

# Linux AMD64 correctness only; do not use these emulated timings for a ranking.
docker run --rm --platform linux/amd64 --memory=2g --memory-swap=2g --cpus=2 \
  --network none -e RUSTFLAGS= -e CARGO_TARGET_DIR=/tmp/flow-target \
  -v "$PWD:/repo:ro" -w /repo/rust/flow_index \
  --entrypoint cargo cse542/flow-distributed:d9971775a2ad-linux-amd64 \
  test --offline --lib streaming_tests
```

## Dataset inventory and status

### Local source and prepared material

- The only pre-existing raw file found under `~/data/cesnet-tls22/raw` was `CESNET-TLS22-XS.h5` (1,290,987,618 bytes; SHA-256 `b8292b4033a2f2a11945a8206e0cd9ccf8842e1ac07a6b95c334ca2eae570fdd`). It contains the 14 daily tables W40+W41, but is a 10M-row XS subset, not the complete archive.
- `~/data/cesnet-tls22` was 5.4 GiB at inventory time. Existing reusable inputs include familiarity fold-0 and five-fold prep, W41 70K labels/features, M2 rank/label Parquets, and M4-Q 1M A/B arrays. The existing M4-Q arrays have a different feature/bin provenance and must **not** be substituted for the frozen familiarity fold-0 schemas.
- The pinned familiarity fold uses a 447,000-row frozen reference; evaluation is the first 1,024 selected W41 E queries. FS-A is 22 columns; FS-B is 110. Labels are not retrieval features. The fixed edge fit, holdout APP fold, H/C1/C2/E dates and rank reservation are recorded in `prepared.json`.
- Scanning the local XS historical H days with that fold's holdout and reserved ranks found **2,229,793 eligible H rows total** in the XS subset. This is sufficient for 447K/1M/2M, not 5M. It is not the count for the complete W40 archive.
- The prior XS-only preparation was started in `results/shared-xs/v2/` using existing `experiments/cesnet_tls22_prepare.py::project`, `drift_psi.bin_indices`, and the A/B staged 447K package. It now writes separate A and B arrays, counts, fixed queries and row identities. Confirm the preparation log, file manifest, exact base-package matches and all scripts before using or publishing that output.

### Full archive retrieval / license

Zenodo record `10.5281/zenodo.10610895` identifies CESNET-TLS22 as **CC BY 4.0**, with attribution to Jan Luxemburk and Tomáš Čejka. The archive is 9,482,192,513 bytes, but the task does not require placing the 9.5GB ZIP or raw CSVs in S3. `fetch_w40.py` uses checked HTTP byte ranges and the ZIP central directory to fetch W40 CSV.gz members; each downloaded member is verified with the archive CRC32 and by streaming its gzip trailer. The recorded full-ZIP MD5 is provenance only: a range subset does **not** verify the whole-ZIP MD5.

The authorized range-fetch completed to `~/data/cesnet-tls22/raw/full/W-2021-40/`: all seven W40 CSV.gz members, 4,924,183,670 bytes total. `fetch-manifest.json` records member SHA-256/ZIP CRC32, and each gzip member passed a streaming trailer check. The fetch began before the script was narrowed, so it includes C1/C2 days as well as H days; processing must use only H days D04/D05/D06/D09 and must keep C1/C2 identities excluded. The whole-archive MD5 is not asserted because only members were range-fetched. Raw material remains outside Git and must not be uploaded to S3.

**Not complete:** there is no validated full-W40 processor in this checkpoint. The next agent should extend the existing `prepare.py`/`cesnet_tls22_prepare.py` flow only after building a small CSV-to-XS overlap check: the same IDs in full W40 CSV and local XS HDF5 must produce identical projected bins under the frozen fold-0 edges. Then stream/count eligible H rows, excluding exact edge-fit/C1/C2 IDs and holdout APPs, retain the frozen 447K prefix, deterministically rank additional real IDs, and keep APP/CATEGORY in separate aligned sidecars. Do not infer the available count from nominal W40 volume; do not use C1/C2 or W41 E rows to fill H. The exploratory processor draft from this session was removed because it had not passed those gates.

## S3 inventory and publication status

- Bucket: `s3://cse542-g15`, region `us-east-2`. Before publication, the bucket had 17,961 objects / 3,269,920,321 bytes in the account-wide listing and **no CESNET/TLS22-named dataset objects**. `cse542-g15` public-access blocks were all enabled; no bucket policy existed; ACL grants showed only the canonical owner. No IAM, ACL or public-access settings were changed.
- The existing pipeline workload outputs were uploaded as checksum-addressed objects and recipe manifests under `s3://cse542-g15/datasets/cesnet-tls22/v1/pipeline/`. Exact recipe SHA-256s: workload `165ae9a97ebaeebc82f7f8d8acef6edc9d7fa6aa8b537717322673b492056438` → `d649c1e63c72039ba873f20fd4034a36942ecb45608feda189135d37a60a812a`; `3f522bc25ccca8ced49c7c72d1b9e5ab271080cf953b20d63af04f34148a4806` → `9d7edfd1489d3bd00abaadb5dc46db911413c4874df196c10d354cf321ce3bff`; `ca30e7914b4e8c6a59192f9e0a79353195ee19bb521e076a7e8f51358e22113c` → `c7d2b0a5f36d5c0ce76be19d1cc6c93e9a120d7198c9ed5c26179a6d83b926c8`. Receipts are also in ignored local `results/shared-xs/pipeline-receipts.txt`. These retain the separate feature/label Parquet layout and pipeline manifests. Claude's worktree was not modified. The first recipe was fetched and verified from S3 with `manifest.verify(..., content=True)`; file hashes and `content_id` matched. The entire `datasets/cesnet-tls22/v1/` prefix currently has 111 objects / 26,813,475 bytes; at a nominal `$0.023/GB-month` this is about `$0.0006/month` of Standard storage. No retrieval family objects or raw archive objects have been uploaded.
- The new retrieval A/B shards have **not** been published as of this handoff. `repository.py` is designed to reuse the original full-run S3 A/B base references and query arrays and upload only new content-addressed shards plus recipes. Publishing must wait until local preparation, uniqueness/nesting, query identity, SHA manifests and exactness all pass.
- Layout intent: `datasets/cesnet-tls22/v1/sha256/<sha256>` is immutable shared content, `.../v1/familiarity/fold0/<rows>/recipe.json` describes each prefix without duplicate full nested arrays, and `.../v1/pipeline/<workload_id>/recipe.json` restores the separate manifest-based workloads. The bucket remains private. Never publish raw archives, download redirect credentials, IAM material or AWS userdata.

Local code:
- `experiments/cesnet-tls22/shared/prepare.py`: bounded XS fold extension and schema/identity manifest.
- `fetch_w40.py`: bounded range fetch with source checksums.
- `repository.py`: conditional content-addressed upload, S3 SHA-256 verification, recipe restore.
- `assemble.py`: bounded chunked NPY assembly for Rust benchmark processes.
- `oracle.py`: independent chunked full distance-cell oracle.
- `docs/developer/cesnet-shared.md`: data/consumer contracts.

Before production S3 publication, test `repository.py` against an isolated temporary prefix or a fresh unique version. Recheck all remote object hashes and total bytes, verify the recipes resolve, and record a signed-off storage/cost estimate. No new retrieval objects have been uploaded yet.

## Benchmark command templates

Use assembled NPY inputs from the selected versioned recipe. `R`, `C`, `Q` below are the reference, bin counts and fixed 1,024-query matrix for the same FS. `F` is 22 or 110; `IDX` is a new per-arm index path. Use unique result paths for every repetition. These are local command shapes only; no AWS run has been launched.

```bash
# Ck materialized (drops the source matrix after build for ready-idle sampling)
./mantis_bench baseline --method ck --reference "$R" --counts "$C" --classes 1 \
  --queries "$Q" --configs "1:$F/10:$F" --window 8 --warmup 128 --singles 256 \
  --drop-input true --votes "$OUT/votes.npy" --cells "$OUT/cells.npy"

# Ck streamed two-pass construction
./mantis_bench ck-stream --reference "$R" --counts "$C" --queries "$Q" \
  --configs "1:$F/10:$F" --chunk-rows 64512 --window 8 --warmup 128 --singles 256 \
  --votes "$OUT/votes.npy" --cells "$OUT/cells.npy"

# Packed brute-force existing 4-bit representation
./mantis_bench packed-build --reference "$R" --counts "$C" --classes 1 \
  --chunk-rows 64512 --out "$IDX"
./mantis_bench packed-query --index "$IDX" --queries "$Q" --configs "1:$F/10:$F" \
  --window 8 --warmup 128 --singles 256 --votes "$OUT/votes.npy" --cells "$OUT/cells.npy"

# Mt Plain/Tokens or RRR/Tokens (identical grouping isolates the layout change)
./mantis_bench build --reference "$R" --counts "$C" --classes 1 --layout plain \
  --grouping tokens --chunk-rows 64512 --out "$IDX"
./mantis_bench query --index "$IDX" --mode heap --queries "$Q" --configs "1:$F/10:$F" \
  --batch 8 --window 8 --warmup 128 --singles 256 --votes "$OUT/votes.npy" --cells "$OUT/cells.npy"
```

Repeat with RRR/Tokens, batch windows 1/8/32, three build repetitions and at least three query repetitions. Also measure load/ready idle and fixed cgroup caps, never infer persistent headroom from construction-only peaks. Compare exact votes for every query to the independent NumPy oracle; packed must match the full histogram, and k-stop arms must match every cell through the tie-inclusive cutoff. Report single-call latency samples separately from batch-window latency. Keep the 447K oracle/query IDs fixed at every size.

### Provisional cost model (not authorization)

`m7i-flex.large` is 2 vCPU/8 GiB; previous runbook priced instance+disk+IPv4 at about `$0.1041/hour` (the instance-only list price can vary). A 4–8 hour full sweep is therefore roughly `$0.42–$0.83` compute before ancillary/EBS/retention, with a `$5` hard authorization ceiling. Same-region S3-to-EC2 data transfer is expected to be `$0`; local recipe restore is roughly the processed dataset size. The XS-only matrices are about 0.25 GiB B-only or around 0.30 GiB with A/B, so S3 Standard storage is under one cent/month at current US pricing. Recalculate from verified final object bytes and current AWS prices before any launch. No EC2 was provisioned for this checkpoint.

## Next actions for the continuing agent

1. Finish the pending bounded Linux AMD64 CLI check recorded above. It is correctness-only and must not be used to rank performance.
2. Confirm the local XS-only `results/shared-xs/v2/` preparation log, file manifest, exact A/B base/query matches and fixed row identities; do not publish retrieval data until this review is complete. The 447K five-arm exactness run is already passed and its local output is described above.
3. Review the completed W40 range-fetch manifest. Before building a full-W40 history, implement and test a small CSV-to-XS overlap check: shared IDs must produce identical projected bins under frozen fold-0 edges. Then stream/count eligible H rows, excluding exact edge-fit/C1/C2 IDs and held-out APPs; retain the frozen 447K prefix, rank new real flows deterministically and keep APP/CATEGORY in aligned sidecars. Do not infer the eligible count from nominal W40 volume; do not use C1/C2 or W41 E rows to fill H.
4. Generate independent full-cell oracles, verify nested identities and fixed queries, and only then publish retrieval recipes/objects. Re-fetch to a fresh directory, verify all object/recipe SHA-256s, and calculate storage/transfer cost.
5. Configure—but do not launch until explicitly authorized—the native AMD64 AWS matrix. Compare Ck materialized vs Ck stream (same postings, different construction), then Mt Plain vs RRR/Tokens (same Mantis builder, encoding change), plus packed as a distinct brute-force algorithm. Include no-retrieval baseline/end-to-end as later work, not as evidence from this index-only benchmark.
6. Commit only intended code/docs/results metadata locally. Do not commit raw/processed datasets, do not modify Claude's worktree, and do not push/merge.

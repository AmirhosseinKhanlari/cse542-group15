# Upstream integration plan (proposed 2026-11-28; nothing executed)

**Policy:**
- **Remotes:** `upstream` (`kalvinliang965/cse542-project`) is canonical. `origin` (`AmirhosseinKhanlari/cse542-group15`) is inspected for history only and is never an integration target.
- **History:** no force-push, no history rewrite, no squash or rebase merges, no branch deletion.
- **Approval:** every step below needs explicit approval.

## 1. Live state (verified with `git ls-remote`, 2026-11-28)

| Ref | SHA | Meaning |
| --- | --- | --- |
| `upstream` HEAD (default branch) | `wenjun` = `e5ab5ab` | The repository's **root commit** (ralf, 2026-10-30, baseline data cleaning). It has no unique work and is an ancestor of `main` |
| `upstream/main` | `1ceaf1b` (4 commits, 2026-11-02) | Stale. It lacks `rust/`, `pipeline/app_groups.py`, `pipeline/reserve.py` and every roadmap and result |
| `upstream/drift-detection` | `2227276` | Head of upstream PR #1 (WenJFan), whose merge ref is based on `wenjun`. Superseded: its files reached `main` byte-identical through `7dda87e`, and later changes came via `aa08d07` |
| `origin/main` | `2c10339` | `upstream/main` plus 108 commits (80 under Kalvin Liang identities, 25 Wenjun Fan, 3 ralf; only 5 came through a GitHub PR) |
| `upstream/experiment/lsh-retrieval` | `3dc623c` | LSH feasibility docs (5 Markdown files) on `2c10339` |
| `upstream/experiment/local-research-followups` | `60dc3ad` | 3 commits on `2c10339` (weighted dedup backend, per-shard compute, heap phases) |
| `upstream/experiment/cesnet-tls22-worktree` | `6a320ca` | **The latest complete, validated development state.** 10 commits beyond `2c10339` |
| `upstream/experiment/offline-historical-similarity` | `200163d` | 1 commit on `6a320ca` (Android pilot) |
| `upstream/experiment/cesnet-tls22-evaluation` | `97dd194` | One side commit on `3dc623c`: `rust/exact_diagnostic/`, an exact-scan diagnostic for the LSH gate (not Mantis, despite its subject line). Not in the stack and unaudited; it merges cleanly. Keep it for an optional separate PR |

**Ancestry:**
- `1ceaf1b` ⊂ `2c10339` ⊂ two parallel lines:
  - `3dc623c` → `eccd163` → `015b4af` → `d39abf8`;
  - `91f35cd` → `6b3a55e` → `60dc3ad`.
- The lines join at **merge `fdea671`** (parents `d39abf8`, `60dc3ad`), then `75ebbf2` → `6a320ca` → `200163d`.
- All five upstream `experiment/*` branches share the baseline `2c10339`.

**Not in the stack** (unmerged teammate work; keep it, don't merge it here):
- `origin/data-cleaning-v2` (`f86f66c`): **cited by the stack** in `experiments/capture_novelty.py`.
- `origin/experiment/bitmap-knn` (`09d1243`, which contains bitmap-index and knn): **cited by the stack** in `experiments/rust_knn_parity.py` and the Rust kNN docs.
- `origin/feature-set-comparison`.
- `origin/feature/mst-color-index`: the MST prototype, "do not adopt".
- The local-only branch `e3-min`.

**Resolved before execution (2026-11-28):** the default branch is `wenjun`; the only open-looking PR is upstream PR #1 (`drift-detection` → `wenjun`, merge ref present), whose content already reached `main` byte-identical through `7dda87e`. Neither changes the target (`main`). Changing the default branch and closing PR #1 need repository-admin access and the owner (and WenJFan for PR #1); `upstream` stays canonical.

## 2. Answers

1. **Default branch:** `wenjun`, the root commit. A PR opened without `--base main` would target it.
2. **`upstream/main` as the PR target:** yes, after a fast-forward sync. Targeted directly, PR 1 would show 118 commits and 424 files, of which 108 commits and 314 files are already-integrated team history.
3. **Teammate commits to incorporate:** all 108 commits of `origin/main` (`1ceaf1b..2c10339`). They are ancestors of every branch in our stack, so they cannot be left out.
4. **Latest complete state:** `6a320ca` (`experiment/cesnet-tls22-worktree`); `200163d` adds the Android pilot on top. `97dd194` is not the full stack.
5. **Unrelated changes:** without a sync, yes (all 108 commits). After the sync, PR 1 still contains the LSH docs and the follow-ups unless those are merged first (§3).

## 3. Integration sequence

| Step | Head | Base | Content | Review focus | Tests |
| --- | --- | --- | --- | --- | --- |
| 0 | Archive the origin-only commits the stack cites: push `09d1243` → `refs/heads/experiment/bitmap-knn` and `f86f66c` → `refs/heads/data-cleaning-v2` on upstream (new branches, no merge) | — | Preserves reproducibility | Verify with `git ls-remote` | — |
| 1 | Sync: branch `sync/origin-main-2c10339` at `2c10339` | `main` | 108 commits, a fast-forward | History import only; no new code | — |
| 2 | **PR 0:** `experiment/local-research-followups` @`60dc3ad` | `main` | 3 commits, 18 files | Weighted dedup exactness; per-shard compute; the AWS handoff is a plan only | `cargo test` (44 at `60dc3ad`); unittest with `FLOW_DISTRIBUTED_BIN`; drift |
| 3 | **PR 1:** `experiment/cesnet-tls22-worktree` @`6a320ca` | `main` | 7 commits / 107 files: `3dc623c` (LSH docs, kept here to avoid a criss-cross merge base) plus the 6 CESNET/M4 commits | **`git show --remerge-diff fdea671`** (below); RRR exactness (`tests/mantis.rs`); evidence provenance; results vs evidence JSON | `cargo test --release --locked --offline` (56); `python -m unittest discover -s tests`; drift |
| 4 | **PR 2:** `experiment/offline-historical-similarity` @`200163d` | `main` | 1 commit, 38 files | Exhaustive `app_max_batched`; final-test guard; results labelled exploratory | Everything in PR 1, plus `cargo test --test appmax` and `HSIM_RUST_BIN=… python -m unittest discover -s experiments/android-historical-similarity/tests` |
| 5 | **PR 3 (docs):** this branch, `docs/research-roadmap-20261128` | `main` | Roadmap, protocol draft, stale-text fixes | Every number against its source | unittest; drift |
| 6 | Admin: set the default branch to `main`; ask WenJFan about closing upstream PR #1 as superseded | — | — | — | — |

**Merge method:**
- Use **"Create a merge commit"** with `--match-head-commit <sha>`, or for step 1 a plain (non-force) push, which Git rejects unless it fast-forwards.
- **Never squash or rebase.** That would drop `6a320ca` from `main`'s ancestry; PR 2 would then show PR 1's commits again and conflict, and SHAs cited in the docs would be orphaned.
- Pass `--base main` every time.

**Prerequisites:**
- `gh` is not installed locally; install and authenticate it first.
- Branch protection on `upstream/main` is unknown until queried.

## 4. Merge `fdea671` (review notes for PR 1)

`fdea671` ("mantis work") merges `60dc3ad` into `d39abf8` and also **adds content that is in neither parent**. That is legitimate in Git, but it must be called out in PR 1:
- `git show --remerge-diff fdea671` shows 7 files, +491/−82.
- 6 files exist in neither parent:
  - `docs/plans/m4-m-final-handoff.md`;
  - `experiments/cesnet-tls22/M4-M1-RESULTS.md`;
  - `evidence/m4m1_20261128/mst_gate.{py,jsonl}`;
  - `evidence/m4m1_20261128/provenance/run2_{provenance.txt,tracked.diff}`.
- **`rust/flow_index/src/bin/native_bench.rs`** is the only textual conflict, resolved by hand as a union of both sides:
  - M4-Q side: the `FLOW_BENCH_CLASSES` vote width, cells output, posting groups and `200.min(nq)`.
  - Follow-ups side: the weighted-histogram arms, `distinct_rows`, `FLOW_BENCH_DROP_INPUT` and `heap()` phases.
  - Nothing was dropped: checked line by line, plus 32/32 synthetic runs against a NumPy reference.
  - One behaviour change: retrieval-suite heap fields report −1 without `profile-alloc` (the follow-ups' intent; no reader depends on it).
  - **No committed test runs `native_bench`.** A smoke test (classes ≠ 2, `DROP_INPUT`, weighted cells) is proposed as a follow-up commit, not as a history change.

## 5. Contribution boundaries

| Contribution | PR | Separate? | Reason |
| --- | --- | --- | --- |
| Local research follow-ups | PR 0 | Yes | Independent Rust code with its own tests; already on its own upstream branch |
| LSH feasibility docs | inside PR 1 | No (docs only) | A separate PR would give PR 1 two merge bases and an inflated diff |
| M4-M systems implementation and CESNET results | PR 1 | Yes | The primary contribution; the Android work depends on it (`mantis.rs`, `rrr.rs`, `stream.rs` exist only from `d39abf8`) |
| Android pilot | PR 2 | Yes | An exploratory application; it cannot be merged without PR 1 (cherry-picking `200163d` alone conflicts and would not build) |
| `rust/exact_diagnostic` (`97dd194`) | none now | Yes | Unaudited, not needed; optional later PR with a corrected description |

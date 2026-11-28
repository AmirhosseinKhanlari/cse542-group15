# Conditional Rust pilot: uniform buckets and exact candidate scores

**Entry condition:** a written [diagnostic gate](diagnostic-plan.md) decision identifies the exact bottleneck, comparator, target scale, permitted error and resource budget. Without that approval, this is a design, not an implementation task. It targets **score-only** retrieval.

## Data and interfaces

Use a standalone `rust/lsh_retrieval/` Cargo project, outside the pipeline. Reuse the [NPY reader](../../rust/flow_index/src/npy.rs), [hash utilities](../../rust/flow_index/src/sha256.rs) and verified [staging protocol](../rust_native_stage.py) rather than adding a second archive format. Keep existing exact code unchanged. The following are proposed contracts:

| Operation | Input and output |
|---|---|
| Build | Validated reference bins and per-feature counts, raw/unique mode, $k,L$, seed and shortcut policy → immutable packed rows and tables. Record reference hash, sampled positions and sampler version. |
| Score a batch | Same input order and validation as exact `score(queries)` → one score per query in original order under the declared fallback policy. Keep the scratch space per worker. |
| Collect diagnostics | Separately collect status (exact hash hit, candidate result, empty, unsupported, exact fallback), bucket entries visited, unique IDs and actual exact comparisons. Do not include oracle calculations in timed query calls. |

## Build and query

1. **Select reference units.** Compare raw row positions to raw positions, or unique vectors to the exact unique baseline. Keep stable IDs and the original-record mapping in unique mode. Neither labels nor metadata influence keys or scores.
2. **Check the domain.** The first pilot accepts complete in-vocabulary reference/query rows with at most 15 bins per feature (codes 0–14). Reserve code 15 for the packed convention. Reject malformed input as the exact API would. For valid but unsupported references/queries (wide bins, missing cells, OOV queries), delegate to the general exact scorer or expose an explicit unsupported status in measurement mode. Do not hash missing and OOV as equivalent valid bins.
3. **Generate keys.** For each independently seeded table draw $k$ distinct coordinates uniformly without replacement, then retain their order. Pack the selected bins into successive four-bit lanes. A `u64` key requires $1\le k\le\min(D,16)$; require $L\ge1$ and check row-ID and allocation bounds. Reuse the same positions for insertion and lookup. Record actual coordinates; use prefixes of one table family to compare $L$ at fixed $k$ and seed.
4. **Build buckets.** Sort `(u64 key, u32 id)` by key then ID and store parallel `keys` and `rows` arrays. Equal keys form a contiguous bucket. Bounds-check array lengths. Separate arrays cost roughly $12LN$ payload bytes for $N$ indexed IDs, before packed rows, coordinates, mappings, scratch, allocator and construction peaks.
5. **Find candidates.** Apply the same optional equality-checked full-vector shortcut as the exact comparator. On a miss, form one key per table and use lower/upper bounds to read its ID range. Count every bucket entry, but rerank each retrieved ID once. A reusable seen-ID array is sufficient; if using generation stamps, clear on rollover. Preserve different raw records with identical vectors in raw mode.
6. **Return the best exact candidate score.** Pack the query once; use the same mismatch arithmetic as the verified exact scorer for this complete domain. Keep the smallest mismatch count and convert to the [existing score](README.md). No neighbor heap or class voting is required. With no candidate, return an explicit empty diagnostic; if the public interface requires a score, execute the declared exact fallback. Never invent a zero, and never present fallback-assisted recall as native candidate quality.

Keep storage simple. No bitmap bucket representation, color classes, Mantis, MST, XOR-delta reconstruction, or weighting in this pilot.

## Verification and acceptance

- **Construction fixtures:** keys at nibble boundaries, distinct sampled coordinates, deterministic rebuild from seed, sorted equal-key ranges, $k=D$ on a small fixture, ID bounds, and invalid parameters. At fixed seed and $k$, adding tables must not remove candidates.
- **Query fixtures:** identical and near rows, overlapping buckets, empty buckets, duplicates across classes, stamp rollover, singleton/batch equivalence, missing/OOV, empty reference, no jointly valid feature and invalid inputs. Check fallback semantics against the general scalar oracle. For tiny fixtures enumerate the bucket union independently; verify every candidate distance and returned maximum. A nonempty candidate result must not exceed the exact score.
- **Benchmarks:** apply the [same score-only protocol](diagnostic-plan.md) to exact and approximate arms, with at least five published independent index seeds and fresh processes per timing comparison. Use development calibration for choosing configurations; reserve separate development evaluation where available. If tuning and reporting use the same data, label the result descriptive. Report per-seed variability and account for dependence of repeated appearances; do not treat them as independent observations.
- **Owner acceptance:** all prespecified non-exact best-score/error and false-novelty limits pass; tails and throughput beat or meet the declared targets against the strongest equivalent exact baseline; total build cost amortizes within the measured query budget per refresh; retained and peak memory fit; the benefit persists at the target reference scale. Include the settings that fail. If some terms cannot be measured, name them rather than asserting a speedup or break-even. Passing authorizes a separate integration review only.

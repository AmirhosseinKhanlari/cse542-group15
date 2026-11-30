//! Exact score-only and top-k retrieval over packed categorical bins.
//!
//! Four layouts are exposed so the benchmark can separate their effects:
//!
//! * `dedup` — unique feature vectors, full four-word scan;
//! * `dedup-hash` — the same scan, but a query whose packed vector exists returns 1 immediately;
//! * `filter` — unique vectors stored as a contiguous word-0 array plus the remaining three words;
//!   the scan reads only word 0 for rows that cannot beat the current best, then loads the rest;
//! * `filter-block` — the filter kernel over a block of queries, so word 0 is read once per block.
//!
//! Every path returns exactly the Python `max(matches / valid)` score. No labels, capture IDs or
//! application IDs are used.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

use flow_index::error::{Error, Result};

use crate::pack::{nibble_mismatches, pack_query, pack_row, Packed, MAX_FEATURES};

/// A small deterministic hasher for the packed-vector lookup. The default SipHash is needlessly
/// expensive for a 32-byte integer key that is already well mixed.
#[derive(Default)]
pub struct PackedHasher {
    state: u64,
}

impl Hasher for PackedHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.state = (self.state.rotate_left(5) ^ u64::from(byte)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.state = (self.state.rotate_left(5) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.state
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<PackedHasher>>;

/// Feature order used when packing. All orders are exact; they only change which features are
/// checked first, and therefore how quickly the early-exit scan rejects a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Order {
    Natural,
    /// Descending Gini impurity `1 - sum_b p_b^2` (the chance a random pair differs).
    Gini,
    /// Descending Shannon entropy.
    Entropy,
}

#[derive(Debug, Clone, Copy)]
pub struct BuildOptions {
    pub dedup: bool,
    pub order: Order,
    /// Sort unique rows by descending multiplicity, so a frequent pattern establishes a tight best
    /// bound before the rest of the scan. Exact, but it changes tie/row order only for score-only.
    pub sort_by_multiplicity: bool,
    /// Enable the exact-vector shortcut. A hit means the maximum similarity is 1.
    pub hash: bool,
}

impl Default for BuildOptions {
    fn default() -> Self {
        Self { dedup: true, order: Order::Gini, sort_by_multiplicity: false, hash: true }
    }
}

/// A query's exact top-k result: `(distance, row_id)` ascending, matching a stable sort by distance
/// over the original reference row order. `distance` is the packed mismatch count; for a fixed
/// query it differs from `valid - matches` by the constant number of missing query features, so the
/// ranking is identical.
#[derive(Debug, Clone)]
pub struct TopK {
    pub ids: Vec<i64>,
    pub distances: Vec<i64>,
    pub rows: usize,
    pub k: usize,
}

#[derive(Debug, Clone)]
pub struct ExactIndex {
    counts: Vec<u32>,
    order: Vec<u16>,
    features: usize,
    /// First packed word of every stored row, contiguous for the filter scan.
    word0: Vec<u64>,
    /// Remaining three packed words, row-major.
    rest: Vec<[u64; 3]>,
    /// Original reference row position for every stored row.
    row_ids: Vec<u32>,
    /// Number of original rows represented by this stored row (1 when not deduplicated).
    multiplicity: Vec<u32>,
    exact: FastMap<Packed, u32>,
    dedup: bool,
    hash: bool,
}

impl ExactIndex {
    pub fn build(reference: &[i16], rows: usize, counts: &[u32], options: BuildOptions) -> Result<Self> {
        if rows == 0 {
            return Err(Error("reference must contain at least one row".into()));
        }
        if counts.is_empty() || counts.len() > MAX_FEATURES {
            return Err(Error("expected between 1 and 64 features".into()));
        }
        if counts.iter().any(|&c| c == 0 || c > 15) {
            return Err(Error("packed diagnostic requires bin counts in 1..=15".into()));
        }
        if reference.len() != rows * counts.len() {
            return Err(Error("reference shape does not match its data length".into()));
        }
        for (r, row) in reference.chunks_exact(counts.len()).enumerate() {
            for (f, &value) in row.iter().enumerate() {
                if value < 0 {
                    return Err(Error(format!("reference row {r} feature {f} is missing; packed path needs complete rows")));
                }
                if value as u32 >= counts[f] {
                    return Err(Error(format!("reference row {r} feature {f} bin {value} is outside 0..{}", counts[f])));
                }
            }
        }

        let features = counts.len();
        let order = feature_order(reference, rows, counts, options.order);

        let mut packed = Vec::with_capacity(rows);
        for row in reference.chunks_exact(features) {
            packed.push(pack_row(row, counts, &order));
        }

        let mut word0 = Vec::new();
        let mut rest = Vec::new();
        let mut row_ids = Vec::new();
        let mut multiplicity = Vec::new();
        if options.dedup {
            let mut seen: FastMap<Packed, u32> = FastMap::default();
            for (r, &p) in packed.iter().enumerate() {
                if let Some(&id) = seen.get(&p) {
                    multiplicity[id as usize] += 1;
                } else {
                    let id = word0.len() as u32;
                    seen.insert(p, id);
                    word0.push(p[0]);
                    rest.push([p[1], p[2], p[3]]);
                    row_ids.push(r as u32);
                    multiplicity.push(1);
                }
            }
        } else {
            for (r, &p) in packed.iter().enumerate() {
                word0.push(p[0]);
                rest.push([p[1], p[2], p[3]]);
                row_ids.push(r as u32);
                multiplicity.push(1);
            }
        }

        if options.sort_by_multiplicity && word0.len() > 1 {
            let mut perm: Vec<usize> = (0..word0.len()).collect();
            perm.sort_by_key(|&i| (Reverse(multiplicity[i]), row_ids[i]));
            let mut nw = Vec::with_capacity(word0.len());
            let mut nr = Vec::with_capacity(rest.len());
            let mut ni = Vec::with_capacity(row_ids.len());
            let mut nm = Vec::with_capacity(multiplicity.len());
            for &i in &perm {
                nw.push(word0[i]);
                nr.push(rest[i]);
                ni.push(row_ids[i]);
                nm.push(multiplicity[i]);
            }
            word0 = nw;
            rest = nr;
            row_ids = ni;
            multiplicity = nm;
        }

        let mut exact: FastMap<Packed, u32> = FastMap::default();
        if options.hash {
            exact.reserve(word0.len());
            for i in 0..word0.len() {
                exact.entry([word0[i], rest[i][0], rest[i][1], rest[i][2]]).or_insert(i as u32);
            }
        }

        Ok(Self {
            counts: counts.to_vec(),
            order,
            features,
            word0,
            rest,
            row_ids,
            multiplicity,
            exact,
            dedup: options.dedup,
            hash: options.hash,
        })
    }

    pub fn features(&self) -> usize {
        self.features
    }

    pub fn stored_rows(&self) -> usize {
        self.word0.len()
    }

    pub fn dedup(&self) -> bool {
        self.dedup
    }

    pub fn hash_enabled(&self) -> bool {
        self.hash
    }

    pub fn multiplicity(&self) -> &[u32] {
        &self.multiplicity
    }

    pub fn row_ids(&self) -> &[u32] {
        &self.row_ids
    }

    /// Persistent bytes of the index's own arrays (excluding allocator bookkeeping and the workload).
    pub fn persistent_bytes(&self) -> usize {
        self.word0.len() * 8
            + self.rest.len() * 24
            + self.row_ids.len() * 4
            + self.multiplicity.len() * 4
            + self.exact.capacity() * 40
            + self.counts.len() * 4
            + self.order.len() * 2
    }

    #[inline(always)]
    fn row(&self, i: usize) -> Packed {
        [self.word0[i], self.rest[i][0], self.rest[i][1], self.rest[i][2]]
    }

    #[inline(always)]
    fn mismatches_full(&self, query: &Packed, i: usize) -> u32 {
        let r = &self.rest[i];
        nibble_mismatches(query[0] ^ self.word0[i])
            + nibble_mismatches(query[1] ^ r[0])
            + nibble_mismatches(query[2] ^ r[1])
            + nibble_mismatches(query[3] ^ r[2])
    }

    /// The minimum packed mismatch count over the stored rows. When the exact-vector hash is
    /// enabled and the query is present, this is 0 without scanning.
    pub fn best_mismatches(&self, query: &Packed) -> u32 {
        if self.hash && self.exact.contains_key(query) {
            return 0;
        }
        let n = self.word0.len();
        if n == 0 {
            return self.features as u32;
        }
        let probe = n.min(64);
        let mut best = self.features as u32;
        for i in 0..probe {
            let m = self.mismatches_full(query, i);
            if m < best {
                best = m;
                if best == 0 {
                    return 0;
                }
            }
        }
        for i in probe..n {
            let m0 = nibble_mismatches(query[0] ^ self.word0[i]);
            if m0 >= best {
                continue;
            }
            let r = &self.rest[i];
            let mut m = m0 + nibble_mismatches(query[1] ^ r[0]);
            if m >= best {
                continue;
            }
            m += nibble_mismatches(query[2] ^ r[1]);
            if m >= best {
                continue;
            }
            m += nibble_mismatches(query[3] ^ r[2]);
            if m < best {
                best = m;
                if best == 0 {
                    return 0;
                }
            }
        }
        best
    }

    /// The word-0 filter in fixed-size chunks. The first loop has no early exit and is therefore
    /// vectorizable; the second loop only loads the remaining words for rows that can still win.
    pub fn best_mismatches_chunked(&self, query: &Packed, chunk: usize) -> u32 {
        if self.hash && self.exact.contains_key(query) {
            return 0;
        }
        let n = self.word0.len();
        if n == 0 {
            return self.features as u32;
        }
        let chunk = chunk.clamp(1, 256);
        let probe = n.min(64);
        let mut best = self.features as u32;
        for i in 0..probe {
            let m = self.mismatches_full(query, i);
            if m < best {
                best = m;
                if best == 0 {
                    return 0;
                }
            }
        }
        let mut m0 = [0u8; 256];
        let mut i = probe;
        while i < n {
            let len = (n - i).min(chunk);
            for k in 0..len {
                m0[k] = nibble_mismatches(query[0] ^ self.word0[i + k]) as u8;
            }
            for k in 0..len {
                let partial = m0[k] as u32;
                if partial >= best {
                    continue;
                }
                let r = &self.rest[i + k];
                let mut m = partial + nibble_mismatches(query[1] ^ r[0]);
                if m >= best {
                    continue;
                }
                m += nibble_mismatches(query[2] ^ r[1]);
                if m >= best {
                    continue;
                }
                m += nibble_mismatches(query[3] ^ r[2]);
                if m < best {
                    best = m;
                    if best == 0 {
                        return 0;
                    }
                }
            }
            i += len;
        }
        best
    }

    /// Score one query exactly as `pipeline/flow_retrieval.py` does.
    pub fn score_one(&self, query: &[i16]) -> f64 {
        let (packed, valid) = pack_query(query, &self.counts, &self.order);
        if valid == 0 || self.word0.is_empty() {
            return f64::NAN;
        }
        if self.hash && self.exact.contains_key(&packed) {
            return 1.0;
        }
        let best = self.best_mismatches(&packed);
        (self.features as i64 - best as i64) as f64 / valid as f64
    }

    /// `score_one` with the chunked word-0 filter.
    pub fn score_one_chunked(&self, query: &[i16], chunk: usize) -> f64 {
        let (packed, valid) = pack_query(query, &self.counts, &self.order);
        if valid == 0 || self.word0.is_empty() {
            return f64::NAN;
        }
        if self.hash && self.exact.contains_key(&packed) {
            return 1.0;
        }
        let best = self.best_mismatches_chunked(&packed, chunk);
        (self.features as i64 - best as i64) as f64 / valid as f64
    }

    pub fn score_many_chunked(&self, queries: &[i16], rows: usize, chunk: usize) -> Vec<f64> {
        let mut out = vec![f64::NAN; rows];
        for (i, query) in queries.chunks_exact(self.features).take(rows).enumerate() {
            out[i] = self.score_one_chunked(query, chunk);
        }
        out
    }

    /// Score a contiguous row-major query matrix.
    pub fn score_many(&self, queries: &[i16], rows: usize) -> Vec<f64> {
        let mut out = vec![f64::NAN; rows];
        for (i, query) in queries.chunks_exact(self.features).take(rows).enumerate() {
            out[i] = self.score_one(query);
        }
        out
    }

    /// Score a block of queries together. The word-0 array is read once per block, and a row's
    /// remaining words are loaded only for queries whose partial mismatch can still beat the
    /// running best. Exact and all-missing queries skip the scan entirely.
    pub fn score_block(&self, queries: &[i16], rows: usize, block: usize) -> Vec<f64> {
        let mut out = vec![f64::NAN; rows];
        if self.word0.is_empty() {
            return out;
        }
        let block = block.max(1);
        let mut packed = vec![[0u64; 4]; block];
        let mut valid = vec![0usize; block];
        let mut best = vec![0u32; block];
        let mut start = 0usize;
        while start < rows {
            let b = block.min(rows - start);
            for j in 0..b {
                let q = &queries[(start + j) * self.features..(start + j + 1) * self.features];
                let (p, v) = pack_query(q, &self.counts, &self.order);
                packed[j] = p;
                valid[j] = v;
                best[j] = if v == 0 || (self.hash && self.exact.contains_key(&p)) { 0 } else { self.features as u32 };
            }
            let n = self.word0.len();
            let probe = n.min(64);
            for j in 0..b {
                if best[j] == 0 {
                    continue;
                }
                for i in 0..probe {
                    let m = self.mismatches_full(&packed[j], i);
                    if m < best[j] {
                        best[j] = m;
                        if m == 0 {
                            break;
                        }
                    }
                }
            }
            for i in probe..n {
                let w0 = self.word0[i];
                let r = &self.rest[i];
                for j in 0..b {
                    if best[j] == 0 {
                        continue;
                    }
                    let m0 = nibble_mismatches(packed[j][0] ^ w0);
                    if m0 >= best[j] {
                        continue;
                    }
                    let mut m = m0 + nibble_mismatches(packed[j][1] ^ r[0]);
                    if m >= best[j] {
                        continue;
                    }
                    m += nibble_mismatches(packed[j][2] ^ r[1]);
                    if m >= best[j] {
                        continue;
                    }
                    m += nibble_mismatches(packed[j][3] ^ r[2]);
                    if m < best[j] {
                        best[j] = m;
                    }
                }
            }
            for j in 0..b {
                out[start + j] = if valid[j] == 0 {
                    f64::NAN
                } else {
                    (self.features as i64 - best[j] as i64) as f64 / valid[j] as f64
                };
            }
            start += b;
        }
        out
    }

    /// Exact top-k over the original reference rows. This is the independent ground truth for
    /// recall; it does not use the early-exit bound (ties are resolved by row position).
    pub fn topk(&self, queries: &[i16], rows: usize, k: usize) -> Result<TopK> {
        if self.dedup {
            return Err(Error("top-k requires the raw (non-deduplicated) index".into()));
        }
        if k == 0 {
            return Err(Error("k must be positive".into()));
        }
        let mut ids = vec![-1i64; rows * k];
        let mut distances = vec![-1i64; rows * k];
        for qi in 0..rows {
            let q = &queries[qi * self.features..(qi + 1) * self.features];
            let (packed, _) = pack_query(q, &self.counts, &self.order);
            let mut heap: BinaryHeap<(u32, u32)> = BinaryHeap::with_capacity(k + 1);
            for i in 0..self.word0.len() {
                let m = self.mismatches_full(&packed, i);
                heap.push((m, self.row_ids[i]));
                if heap.len() > k {
                    heap.pop();
                }
            }
            let mut result = heap.into_vec();
            result.sort_unstable();
            for (j, &(m, id)) in result.iter().enumerate() {
                distances[qi * k + j] = m as i64;
                ids[qi * k + j] = id as i64;
            }
        }
        Ok(TopK { ids, distances, rows, k })
    }

    /// A direct row-to-row mismatch count, used by tests and by the top-k path.
    pub fn mismatch_row(&self, query: &[i16], stored: usize) -> u32 {
        let (packed, _) = pack_query(query, &self.counts, &self.order);
        self.mismatches_full(&packed, stored)
    }
}

/// Rank features by how often a random pair differs. Only feature values are used; labels and
/// metadata are never consulted.
fn feature_order(reference: &[i16], rows: usize, counts: &[u32], order: Order) -> Vec<u16> {
    let mut features: Vec<u16> = (0..counts.len() as u16).collect();
    match order {
        Order::Natural => {}
        Order::Gini | Order::Entropy => {
            let mut scores = vec![0f64; counts.len()];
            let n = rows as f64;
            for (f, &bins) in counts.iter().enumerate() {
                let mut freq = vec![0u32; bins as usize];
                for r in 0..rows {
                    freq[reference[r * counts.len() + f] as usize] += 1;
                }
                scores[f] = if order == Order::Gini {
                    let mut sum = 0f64;
                    for &c in &freq {
                        let p = c as f64 / n;
                        sum += p * p;
                    }
                    1.0 - sum
                } else {
                    let mut h = 0f64;
                    for &c in &freq {
                        if c > 0 {
                            let p = c as f64 / n;
                            h -= p * p.ln();
                        }
                    }
                    h
                };
            }
            features.sort_by(|&a, &b| {
                scores[b as usize].partial_cmp(&scores[a as usize]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b))
            });
        }
    }
    features
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar_best(reference: &[i16], rows: usize, counts: &[u32], query: &[i16]) -> f64 {
        let mut best = f64::NEG_INFINITY;
        for r in 0..rows {
            let row = &reference[r * counts.len()..(r + 1) * counts.len()];
            let mut matches = 0;
            let mut valid = 0;
            for f in 0..counts.len() {
                if query[f] >= 0 && row[f] >= 0 {
                    valid += 1;
                    if query[f] == row[f] {
                        matches += 1;
                    }
                }
            }
            if valid > 0 {
                best = best.max(matches as f64 / valid as f64);
            }
        }
        best
    }

    #[test]
    fn all_layouts_match_scalar_on_complete_data() {
        let counts = vec![3, 3, 2, 4];
        let reference = vec![
            0i16, 1, 0, 3, 1, 2, 1, 0, 0, 0, 0, 0, 2, 2, 1, 1, 2, 1, 0, 2, 1, 1, 1, 1,
        ];
        let rows = 6;
        let queries = vec![0i16, 1, 0, 3, 1, 2, 1, 0, 0, 0, 0, 0, 2, 2, 1, 1];
        for dedup in [false, true] {
            for order in [Order::Natural, Order::Gini, Order::Entropy] {
                for hash in [false, true] {
                    let index = ExactIndex::build(
                        &reference,
                        rows,
                        &counts,
                        BuildOptions { dedup, order, sort_by_multiplicity: false, hash },
                    )
                    .unwrap();
                    let got = index.score_many(&queries, 4);
                    for (qi, &value) in got.iter().enumerate() {
                        let want = scalar_best(&reference, rows, &counts, &queries[qi * 4..(qi + 1) * 4]);
                        assert_eq!(value, want, "dedup={dedup} order={order:?} hash={hash} query={qi}");
                    }
                }
            }
        }
    }

    #[test]
    fn block_matches_single() {
        let counts = vec![3, 3, 2, 4];
        let reference = vec![
            0i16, 1, 0, 3, 1, 2, 1, 0, 0, 0, 0, 0, 2, 2, 1, 1, 2, 1, 0, 2, 1, 1, 1, 1,
        ];
        let queries = vec![0i16, 1, 0, 3, 1, 2, 1, 0, 0, 0, 0, 0, 2, 2, 1, 1];
        let index =
            ExactIndex::build(&reference, 6, &counts, BuildOptions::default()).unwrap();
        let single = index.score_many(&queries, 4);
        for block in [1, 2, 3, 8] {
            assert_eq!(index.score_block(&queries, 4, block), single);
        }
    }

    #[test]
    fn topk_is_sorted_and_k1_matches_best() {
        let counts = vec![3, 3, 2, 4];
        let reference = vec![
            0i16, 1, 0, 3, 1, 2, 1, 0, 0, 0, 0, 0, 2, 2, 1, 1, 2, 1, 0, 2, 1, 1, 1, 1,
        ];
        let queries = vec![0i16, 1, 0, 3, 1, 2, 1, 0, 0, 0, 0, 0, 2, 2, 1, 1];
        let index = ExactIndex::build(
            &reference,
            6,
            &counts,
            BuildOptions { dedup: false, order: Order::Gini, sort_by_multiplicity: false, hash: true },
        )
        .unwrap();
        let top = index.topk(&queries, 4, 3).unwrap();
        for qi in 0..4 {
            let ids = &top.ids[qi * 3..(qi + 1) * 3];
            let dist = &top.distances[qi * 3..(qi + 1) * 3];
            assert!(dist.windows(2).all(|w| w[0] <= w[1]));
            let score = index.score_one(&queries[qi * 4..(qi + 1) * 4]);
            let best = (4 - dist[0]) as f64 / 4.0;
            assert_eq!(score, best);
            assert!(ids.iter().all(|&id| id >= 0));
        }
    }

    #[test]
    fn missing_and_oov_keep_the_python_denominator() {
        let counts = vec![3, 3, 2, 4];
        let reference = vec![0i16, 1, 0, 3, 1, 2, 1, 0];
        let index = ExactIndex::build(
            &reference,
            2,
            &counts,
            BuildOptions { dedup: false, order: Order::Natural, sort_by_multiplicity: false, hash: true },
        )
        .unwrap();
        // Missing first feature: valid=3, matches=2 -> 2/3. OOV last feature is valid but cannot match.
        let query = [-1i16, 1, 0, 9];
        assert_eq!(index.score_one(&query), 2.0 / 3.0);
        let all_missing = [-1i16; 4];
        assert!(index.score_one(&all_missing).is_nan());
    }

    #[test]
    fn dedup_preserves_multiplicity() {
        let counts = vec![3, 3];
        let reference = vec![0i16, 1, 0, 1, 2, 2, 1, 0];
        let index = ExactIndex::build(
            &reference,
            4,
            &counts,
            BuildOptions { dedup: true, order: Order::Natural, sort_by_multiplicity: true, hash: true },
        )
        .unwrap();
        assert_eq!(index.stored_rows(), 3);
        assert_eq!(index.multiplicity().iter().sum::<u32>(), 4);
    }
}

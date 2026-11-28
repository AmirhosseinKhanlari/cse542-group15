//! Experimental exact class-distance histograms over **distinct** reference vectors with per-class
//! multiplicities (weighted row deduplication).
//!
//! Network-flow references repeat binned feature vectors heavily (the certified 30,000-row reference
//! holds 15,480 distinct vectors). The tie-inclusive kNN votes of [`crate::knn`] are a function of the
//! per-query `(class, distance)` cell counts only, and every copy of a vector has the same distance to
//! a query. Storing each distinct vector once with a count per class, and adding that count instead of
//! 1 during accumulation, therefore yields **identical cells** and identical votes, including all
//! boundary ties, while scanning fewer packed rows. Rows that share a vector but carry different labels
//! keep separate per-class counts on the same distinct row.
//!
//! The scan is the shared packed kernel ([`crate::brute::packed_mismatch_tile`]) over the distinct rows.
//! Labels stay metadata: they never enter the distance. Like the packed arms, references must be
//! complete and use at most 15 bins per feature.

use std::collections::HashMap;

use crate::arrays::resident_bytes;
use crate::brute::{pack_query_block, packed_mismatch_tile, words_for, Acc, BoundedBruteForce};
use crate::error::{err, Error, Result};
use crate::knn::{Histogram, Votes};
use crate::matrix::{Bin, MatrixRef};
use crate::validate;

pub struct WeightedKnnIndex {
    scanner: BoundedBruteForce,
    /// `distinct x classes` multiplicities (row-major).
    weights: Vec<u32>,
    classes: usize,
    source_rows: usize,
}

impl WeightedKnnIndex {
    /// Deduplicates `reference` by its packed codes, keeping first-occurrence order of distinct rows.
    pub fn new<T: Bin>(reference: MatrixRef<'_, T>, counts: &[i64], labels: &[i64], classes: usize) -> Result<Self> {
        let bins = validate::bin_counts(counts)?;
        if bins.iter().any(|&c| c > 15) || !validate::reference(reference, &bins, "invalid reference")? {
            return err("weighted kNN requires complete references with at most 15 bins per feature");
        }
        let rows = reference.rows();
        if classes == 0 || classes > u32::MAX as usize || labels.len() != rows
            || labels.iter().any(|&y| y < 0 || y as u64 >= classes as u64)
        {
            return err("invalid labels or class vocabulary");
        }
        if rows > u32::MAX as usize {
            return err("weighted kNN supports at most 2^32 - 1 reference rows");
        }
        let cols = reference.cols();
        let words = words_for(cols);
        let mut ids: HashMap<Box<[u64]>, u32> = HashMap::new();
        let mut key = vec![0u64; words];
        let mut distinct: Vec<T> = Vec::new();
        let mut weights: Vec<u32> = Vec::new();
        for (r, &label) in labels.iter().enumerate() {
            let row = reference.row(r);
            key.fill(0);
            for (f, &v) in row.iter().enumerate() {
                key[f / 16] |= (v.get() as u64) << (4 * (f % 16));
            }
            let id = match ids.get(key.as_slice()) {
                Some(&id) => id as usize,
                None => {
                    let id = ids.len();
                    ids.insert(key.clone().into_boxed_slice(), id as u32);
                    distinct.extend_from_slice(row);
                    weights.resize(weights.len() + classes, 0);
                    id
                }
            };
            weights[id * classes + label as usize] += 1; // at most `rows` <= u32::MAX in total
        }
        let n = ids.len();
        drop(ids);
        let unique = MatrixRef::new(n, cols, &distinct)?;
        let scanner = BoundedBruteForce::new(unique, counts, 32, 2048, 4096)?;
        if !scanner.packed() {
            return err("weighted kNN requires the packed layout");
        }
        Ok(Self { scanner, weights, classes, source_rows: rows })
    }

    /// Reference positions represented (the sum of all multiplicities).
    pub fn rows(&self) -> usize {
        self.source_rows
    }

    /// Distinct feature vectors actually scanned.
    pub fn distinct_rows(&self) -> usize {
        self.scanner.rows()
    }

    /// Distinct `(vector, label)` pairs, i.e. nonzero multiplicities.
    pub fn distinct_pairs(&self) -> usize {
        self.weights.iter().filter(|&&w| w != 0).count()
    }

    pub fn classes(&self) -> usize {
        self.classes
    }

    /// Logical owned array payload: packed distinct codes, bin counts and u32 multiplicities
    /// (not Vec capacity or RSS).
    pub fn persistent_bytes(&self) -> usize {
        resident_bytes(&self.scanner.arrays()) + self.weights.len() * 4
    }

    /// Exact `queries x classes x (radius + 1)` cells, identical to the unweighted packed histogram of
    /// the original reference. Suitable as an exact local shard summary (HST1).
    pub fn histogram<T: Bin>(&self, queries: MatrixRef<'_, T>, radius: usize) -> Result<Histogram> {
        let features = self.scanner.bin_counts().len();
        validate::query_matrix(queries, features)?;
        if radius > features {
            return err("histogram radius exceeds feature count");
        }
        let mut out = Histogram::empty(queries.rows(), self.classes, radius, features);
        if features <= u8::MAX as usize {
            self.accumulate::<T, u8>(queries, radius, &mut out);
        } else {
            self.accumulate::<T, u16>(queries, radius, &mut out);
        }
        Ok(out)
    }

    fn accumulate<T: Bin, A: Acc>(&self, queries: MatrixRef<'_, T>, radius: usize, out: &mut Histogram) {
        let counts = self.scanner.bin_counts();
        let features = counts.len();
        let words = words_for(features);
        let n = self.scanner.rows();
        let data = self.scanner.packed_data().expect("packed");
        let (qb, chunk) = (self.scanner.query_block(), self.scanner.ref_chunk());
        let width = radius + 1;
        let classes = self.classes;
        let mut qbuf = vec![0u64; words * qb];
        let mut tile: Vec<A> = vec![A::default(); qb * chunk.min(n.max(1))];
        let mut i = 0;
        while i < queries.rows() {
            let block = queries.slice_rows(i, (i + qb).min(queries.rows()));
            let b = block.rows();
            let valid: Vec<usize> = (0..b).map(|q| block.row(q).iter().filter(|v| v.get() >= 0).count()).collect();
            pack_query_block(block, counts, &mut qbuf[..words * b]);
            let mut j = 0;
            while j < n {
                let m = chunk.min(n - j);
                packed_mismatch_tile(&qbuf[..words * b], b, words, data, n, j, m, &mut tile);
                for (qi, &v) in valid.iter().enumerate() {
                    if v == 0 {
                        continue; // no valid feature: zero votes
                    }
                    let miss = features - v;
                    let h = &mut out.counts[(i + qi) * classes * width..(i + qi + 1) * classes * width];
                    for (t, &a) in tile[qi * m..(qi + 1) * m].iter().enumerate() {
                        let d = a.wide() as usize - miss;
                        if d < width {
                            let w = &self.weights[(j + t) * classes..(j + t + 1) * classes];
                            for (c, &x) in w.iter().enumerate() {
                                h[c * width + d] += x as u64;
                            }
                        }
                    }
                }
                j += m;
            }
            i += b;
        }
    }

    /// `[configuration, query, class]` votes; must equal the packed and bitmap arms exactly.
    pub fn retrieve_many<T: Bin>(&self, queries: MatrixRef<'_, T>, configs: &[(i64, i64)]) -> Result<Votes> {
        if configs.is_empty() || configs.iter().any(|&(k, _)| k <= 0 || k > u32::MAX as i64) {
            return Err(Error("expected configurations with positive uint32 k".into()));
        }
        let features = self.scanner.bin_counts().len() as i64;
        let radius = configs.iter().map(|&(_, r)| r).max().unwrap().clamp(0, features) as usize;
        self.histogram(queries, radius)?.votes(configs)
    }
}

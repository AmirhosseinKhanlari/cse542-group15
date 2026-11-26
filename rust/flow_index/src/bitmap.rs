//! Ordinary bitmap inverted index (port of `BitmapIndex` construction and `OptimizedBitmapIndex` scoring in
//! `pipeline/bitmap_indexing.py` / `pipeline/optimized_bitmap_indexing.py`, `experiment/bitmap-index` @ 8f6a8ac).
//!
//! Each nonempty `(feature, bin)` token owns one packed `uint64` row bitmap (row `r` is bit `r % 64` of
//! word `r / 64`); features with missing reference cells own one missing-row bitmap. The persistent
//! arrays, keys, dtypes and shapes are Python's `arrays()`.
//!
//! A query sums the bitmaps of its valid, known tokens into bit-sliced match counters
//! ([`crate::bitsliced`]). With a complete reference the denominator is the query's valid-feature count,
//! so the score is the bit-plane maximum over all rows divided by it, without decoding any row (Python's
//! optimized path). With missing reference cells a second counter sums the missing-row bitmaps of the
//! query's valid features, each row's denominator is `valid - missing`, and rows are decoded to take
//! the exact maximum ratio over rows with a positive denominator (Python's original exact path).
//! Unseen query bins add no bitmap but stay in the denominator; padding rows are masked out; a query with
//! no valid feature, an empty reference or no row sharing a valid feature scores NaN.

use crate::arrays::{ArrayRef, NamedArray};
use crate::bitsliced::{block_max, decode_lane, load, planes_for, valid_rows, BlockCounter, LANES};
use crate::error::{err, Result};
use crate::inverted::Work;
use crate::matrix::{Bin, MatrixRef};
use crate::validate::{self, SENTINEL};

#[derive(Debug, Clone)]
pub struct BitmapIndex {
    rows: usize,
    row_count: u32,
    words: usize,
    bin_counts: Vec<u32>,
    feature_offsets: Vec<u32>,
    token_to_bitmap: Vec<u32>,
    bitmaps: Vec<u64>,
    n_bitmaps: usize,
    missing_features: Vec<u16>,
    missing_feature_to_bitmap: Vec<i32>,
    missing: Vec<u64>,
    planes: usize,
    build_chunk: usize,
    query_word_chunk: usize,
    construction_scratch: usize,
}

impl BitmapIndex {
    /// Python defaults: `build_chunk=4096, query_word_chunk=256`. Both are validated and recorded for
    /// interface parity; construction streams rows straight into the final bitmaps and queries run in
    /// register blocks of `LANES` words, so neither changes results or allocations here.
    pub fn new<T: Bin>(reference: MatrixRef<'_, T>, bin_counts: &[i64], build_chunk: usize, query_word_chunk: usize) -> Result<Self> {
        if build_chunk < 1 || query_word_chunk < 1 {
            return err("build_chunk and query_word_chunk must be positive");
        }
        let counts = validate::bin_counts(bin_counts)?;
        validate::reference(reference, &counts, "reference bins or missing marker out of range")?;
        let feature_offsets = validate::feature_offsets(&counts);
        let (rows, features) = (reference.rows(), counts.len());
        let n_tokens = feature_offsets[features] as usize;
        let words = rows.div_ceil(64);

        // Pass 1: which tokens occur, and which features have missing cells.
        let mut present = vec![false; n_tokens];
        let mut has_missing = vec![false; features];
        for r in 0..rows {
            for (f, &v) in reference.row(r).iter().enumerate() {
                let v = v.get();
                if v >= 0 {
                    present[(feature_offsets[f] + v as u32) as usize] = true;
                } else {
                    has_missing[f] = true;
                }
            }
        }
        let mut token_to_bitmap = vec![SENTINEL; n_tokens];
        let mut n_bitmaps = 0usize;
        for (t, &p) in present.iter().enumerate() {
            if p {
                token_to_bitmap[t] = n_bitmaps as u32;
                n_bitmaps += 1;
            }
        }
        let missing_features: Vec<u16> = (0..features).filter(|&f| has_missing[f]).map(|f| f as u16).collect();
        let mut missing_feature_to_bitmap = vec![-1i32; features];
        for (i, &f) in missing_features.iter().enumerate() {
            missing_feature_to_bitmap[f as usize] = i as i32;
        }
        let construction_scratch = present.len() + has_missing.len();
        drop(present);
        drop(has_missing);

        // Pass 2: scatter each row's bits directly into the final bitmaps.
        let mut bitmaps = vec![0u64; n_bitmaps * words];
        let mut missing = vec![0u64; missing_features.len() * words];
        for r in 0..rows {
            let (word, bit) = (r / 64, 1u64 << (r % 64));
            for (f, &v) in reference.row(r).iter().enumerate() {
                let v = v.get();
                if v >= 0 {
                    let id = token_to_bitmap[(feature_offsets[f] + v as u32) as usize] as usize;
                    bitmaps[id * words + word] |= bit;
                } else {
                    missing[missing_feature_to_bitmap[f] as usize * words + word] |= bit;
                }
            }
        }

        Ok(Self {
            rows,
            row_count: rows as u32,
            words,
            planes: planes_for(features.max(1)),
            bin_counts: counts,
            feature_offsets,
            token_to_bitmap,
            bitmaps,
            n_bitmaps,
            missing_features,
            missing_feature_to_bitmap,
            missing,
            build_chunk,
            query_word_chunk,
            construction_scratch,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn bitmap_count(&self) -> usize {
        self.n_bitmaps
    }

    pub fn build_chunk(&self) -> usize {
        self.build_chunk
    }

    pub fn query_word_chunk(&self) -> usize {
        self.query_word_chunk
    }

    /// Bytes of the construction temporaries (token and missing-feature occurrence flags).
    pub fn construction_scratch_bytes(&self) -> usize {
        self.construction_scratch
    }

    /// Bytes of the per-call query scratch: two `usize` row-offset lists of at most one entry per
    /// feature. The counters are fixed-size stack arrays (`2 * 16 * LANES * 8` bytes per counter).
    pub fn query_scratch_bytes(&self) -> usize {
        2 * self.bin_counts.len() * std::mem::size_of::<usize>()
    }

    /// Same keys, order, dtypes and shapes as Python `BitmapIndex.arrays()`.
    pub fn arrays(&self) -> Vec<NamedArray<'_>> {
        vec![
            ("row_count", vec![], ArrayRef::U32(std::slice::from_ref(&self.row_count))),
            ("feature_offsets", vec![self.feature_offsets.len()], ArrayRef::U32(&self.feature_offsets)),
            ("bin_counts", vec![self.bin_counts.len()], ArrayRef::U32(&self.bin_counts)),
            ("bitmaps", vec![self.n_bitmaps, self.words], ArrayRef::U64(&self.bitmaps)),
            ("missing_features", vec![self.missing_features.len()], ArrayRef::U16(&self.missing_features)),
            (
                "missing_feature_to_bitmap",
                vec![self.missing_feature_to_bitmap.len()],
                ArrayRef::I32(&self.missing_feature_to_bitmap),
            ),
            ("missing_bitmaps", vec![self.missing_features.len(), self.words], ArrayRef::U64(&self.missing)),
            ("token_to_bitmap", vec![self.token_to_bitmap.len()], ArrayRef::U32(&self.token_to_bitmap)),
        ]
    }

    /// Bit-identical to Python's scores and `Work` counters.
    pub fn score<T: Bin>(&self, queries: MatrixRef<'_, T>, mut work: Option<&mut Work>) -> Result<Vec<f64>> {
        validate::query_matrix(queries, self.bin_counts.len())?;
        let mut out = vec![f64::NAN; queries.rows()];
        if self.rows == 0 {
            return Ok(out);
        }
        let features = self.bin_counts.len();
        let mut postings: Vec<usize> = Vec::with_capacity(features);
        let mut missing_rows: Vec<usize> = Vec::with_capacity(features);
        let mut counter = BlockCounter::new(self.planes);
        let mut missing_counter = BlockCounter::new(self.planes);
        for (i, slot) in out.iter_mut().enumerate() {
            let query = queries.row(i);
            postings.clear();
            missing_rows.clear();
            let mut nvalid = 0u32;
            for (f, &v) in query.iter().enumerate() {
                let v = v.get();
                if v < 0 {
                    continue;
                }
                nvalid += 1;
                if v < self.bin_counts[f] as i64 {
                    let id = self.token_to_bitmap[(self.feature_offsets[f] + v as u32) as usize];
                    if id != SENTINEL {
                        postings.push(id as usize * self.words);
                    }
                }
                let m = self.missing_feature_to_bitmap[f];
                if m >= 0 {
                    missing_rows.push(m as usize * self.words);
                }
            }
            if nvalid == 0 {
                continue;
            }
            if let Some(w) = work.as_deref_mut() {
                let population = |data: &[u64], off: usize| -> u64 {
                    data[off..off + self.words].iter().map(|x| x.count_ones() as u64).sum()
                };
                w.traversals += postings.len() as u64;
                w.entries += postings.iter().map(|&o| population(&self.bitmaps, o)).sum::<u64>();
                w.missing_traversals += missing_rows.len() as u64;
                w.missing_entries += missing_rows.iter().map(|&o| population(&self.missing, o)).sum::<u64>();
            }
            *slot = if self.missing_features.is_empty() {
                self.complete_max(&postings, &mut counter) as f64 / nvalid as f64
            } else {
                self.missing_max(&postings, &missing_rows, nvalid, &mut counter, &mut missing_counter)
            };
        }
        Ok(out)
    }

    /// Complete reference: maximum match count over all rows by bit-plane extraction per block.
    fn complete_max(&self, postings: &[usize], counter: &mut BlockCounter) -> u32 {
        if postings.is_empty() {
            return 0; // every row matches nothing
        }
        let mut best = 0u32;
        let mut w = 0;
        while w < self.words {
            counter.reset();
            for &off in postings {
                counter.add(load(&self.bitmaps[off..], w, self.words));
            }
            let planes = counter.finish();
            best = best.max(block_max(planes, valid_rows(w, self.rows)));
            w += LANES;
        }
        best
    }

    /// Reference with missing cells: exact maximum of `matches / (valid - missing)` over rows with a
    /// positive denominator, compared as rationals and divided once (division is monotone, so this is
    /// the maximum of the per-row `float64` quotients), or NaN.
    fn missing_max(
        &self,
        postings: &[usize],
        missing_rows: &[usize],
        nvalid: u32,
        counter: &mut BlockCounter,
        missing_counter: &mut BlockCounter,
    ) -> f64 {
        let (mut best_num, mut best_den) = (0u64, 0u64);
        let (mut num, mut miss) = ([0u32; 64], [0u32; 64]);
        let mut w = 0;
        while w < self.words {
            counter.reset();
            missing_counter.reset();
            for &off in postings {
                counter.add(load(&self.bitmaps[off..], w, self.words));
            }
            for &off in missing_rows {
                missing_counter.add(load(&self.missing[off..], w, self.words));
            }
            let mask = valid_rows(w, self.rows);
            let (planes, missing_planes) = (counter.finish(), missing_counter.finish());
            for (lane, &rows) in mask.iter().enumerate() {
                if rows == 0 {
                    continue;
                }
                decode_lane(planes, lane, &mut num);
                decode_lane(missing_planes, lane, &mut miss);
                for bit in 0..64 {
                    if (rows >> bit) & 1 == 0 {
                        continue;
                    }
                    let den = (nvalid - miss[bit]) as u64;
                    if den > 0 && (best_den == 0 || num[bit] as u64 * best_den > best_num * den) {
                        (best_num, best_den) = (num[bit] as u64, den);
                    }
                }
            }
            w += LANES;
        }
        if best_den == 0 {
            f64::NAN
        } else {
            best_num as f64 / best_den as f64
        }
    }
}

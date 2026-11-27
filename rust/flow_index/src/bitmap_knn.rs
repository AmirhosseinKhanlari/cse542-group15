//! Experimental exact class-distance histograms over ordinary or deduplicated bitmap postings.
//! Reference rows must be complete; labels are metadata, never distance features.

use crate::bitsliced::{load, planes_for, BlockCounter, LANES};
use crate::error::{err, Result};
use crate::knn::{Histogram, Votes};
use crate::matrix::{Bin, MatrixRef};
use crate::partition::refine_partition_word;
use crate::validate::{self, SENTINEL};

/// A physically self-contained reference shard. Color IDs are local to this index.
pub struct BitmapKnnIndex {
    rows: usize,
    counts: Vec<u32>,
    offsets: Vec<u32>,
    mapping: Vec<u32>,
    postings: Vec<u64>,
    class_masks: Vec<u64>,
    classes: usize,
    words: usize,
}

impl BitmapKnnIndex {
    pub fn new<T: Bin>(reference: MatrixRef<'_, T>, counts: &[i64], labels: &[i64], classes: usize, color: bool) -> Result<Self> {
        let counts = validate::bin_counts(counts)?;
        if counts.iter().any(|&c| c > 15) || !validate::reference(reference, &counts, "invalid reference")? {
            return err("bitmap kNN requires complete references with at most 15 bins per feature");
        }
        if classes == 0 || classes > u32::MAX as usize || labels.len() != reference.rows()
            || labels.iter().any(|&y| y < 0 || y as u64 >= classes as u64)
        {
            return err("invalid labels or class vocabulary");
        }
        let offsets = validate::feature_offsets(&counts);
        let tokens = *offsets.last().unwrap() as usize;
        let rows = reference.rows();
        let words = rows.div_ceil(64);
        let mapping = if color {
            refine_partition_word(reference, &offsets, 64)?.token_class
        } else {
            let mut present = vec![false; tokens];
            for r in 0..rows {
                for (f, &v) in reference.row(r).iter().enumerate() {
                    present[(offsets[f] + v.get() as u32) as usize] = true;
                }
            }
            let mut next = 0u32;
            present.into_iter().map(|p| if p { let id = next; next += 1; id } else { SENTINEL }).collect()
        };
        let n = mapping.iter().copied().filter(|&x| x != SENTINEL).max().map_or(0, |x| x as usize + 1);
        let mut postings = vec![0u64; n * words];
        let mut class_masks = vec![0u64; classes * words];
        for r in 0..rows {
            let w = r / 64;
            let bit = 1u64 << (r % 64);
            class_masks[labels[r] as usize * words + w] |= bit;
            for (f, &v) in reference.row(r).iter().enumerate() {
                let id = mapping[(offsets[f] + v.get() as u32) as usize] as usize;
                postings[id * words + w] |= bit;
            }
        }
        Ok(Self { rows, counts, offsets, mapping, postings, class_masks, classes, words })
    }

    /// Logical owned array payload, including class masks (not Vec capacity or RSS).
    pub fn persistent_bytes(&self) -> usize {
        (self.counts.len() + self.offsets.len() + self.mapping.len()) * 4
            + (self.postings.len() + self.class_masks.len()) * 8
    }

    pub fn rows(&self) -> usize { self.rows }

    /// Number of distinct local posting groups (ordinary tokens or color classes).
    pub fn posting_groups(&self) -> usize {
        if self.words == 0 { 0 } else { self.postings.len() / self.words }
    }

    /// Materialized output; suitable as an exact local shard summary.
    pub fn histogram<T: Bin>(&self, queries: MatrixRef<'_, T>, radius: usize) -> Result<Histogram> {
        validate::query_matrix(queries, self.counts.len())?;
        if radius > self.counts.len() { return err("histogram radius exceeds feature count"); }
        let mut result = Histogram::empty(queries.rows(), self.classes, radius, self.counts.len());
        let width = radius + 1;
        let mut selected = Vec::with_capacity(self.counts.len());
        let mut counter = BlockCounter::new(planes_for(self.counts.len()));
        for q in 0..queries.rows() {
            selected.clear();
            let mut valid = 0usize;
            for (f, &v) in queries.row(q).iter().enumerate() {
                let v = v.get();
                if v < 0 { continue; }
                valid += 1;
                if v < self.counts[f] as i64 {
                    let id = self.mapping[(self.offsets[f] + v as u32) as usize];
                    if id != SENTINEL { selected.push(id as usize * self.words); }
                }
            }
            if valid == 0 { continue; }
            for w in (0..self.words).step_by(LANES) {
                counter.reset();
                // Repeated color IDs are deliberately added with their full multiplicity.
                for &off in &selected { counter.add(load(&self.postings[off..], w, self.words)); }
                let planes = counter.finish();
                for d in 0..=radius.min(valid) {
                    let matches = valid - d;
                    for lane in 0..LANES.min(self.words - w) {
                        let mut mask = u64::MAX;
                        for (bit, plane) in planes.iter().enumerate() {
                            mask &= if matches & (1 << bit) != 0 { plane[lane] } else { !plane[lane] };
                        }
                        for c in 0..self.classes {
                            result.counts[(q * self.classes + c) * width + d] +=
                                (mask & self.class_masks[c * self.words + w + lane]).count_ones() as u64;
                        }
                    }
                }
            }
        }
        Ok(result)
    }

    /// Correctness-first API: materializes the block histogram before grid extraction.
    pub fn retrieve_many<T: Bin>(&self, queries: MatrixRef<'_, T>, configs: &[(i64, i64)]) -> Result<Votes> {
        if configs.is_empty() || configs.iter().any(|&(k, _)| k <= 0 || k > u32::MAX as i64) {
            return err("expected configurations with positive uint32 k");
        }
        let radius = configs.iter().map(|&(_, r)| r).max().unwrap().clamp(0, self.counts.len() as i64) as usize;
        self.histogram(queries, radius)?.votes(configs)
    }
}

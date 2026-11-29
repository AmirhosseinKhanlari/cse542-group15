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
    /// Two-pass builder for an immutable, complete, single-neutral-class `.npy` reference.
    /// Produces the same posting-major arrays as `new(..., false)` without a resident input matrix.
    /// Input reads are capped at 8 MiB per chunk regardless of the requested `chunk_rows`.
    pub fn stream_neutral(path: &std::path::Path, counts: &[i64], chunk_rows: usize) -> Result<Self> {
        Self::stream_neutral_after_first_pass(path, counts, chunk_rows, || {})
    }

    fn stream_neutral_after_first_pass(path: &std::path::Path, counts: &[i64], chunk_rows: usize, after_first_pass: impl FnOnce()) -> Result<Self> {
        use crate::stream::NpyRows;
        let counts = validate::bin_counts(counts)?;
        let offsets = validate::feature_offsets(&counts);
        let mut input = NpyRows::open(path)?;
        let rows = input.rows;
        let size = rows.checked_mul(counts.len());
        if chunk_rows == 0 || input.cols != counts.len() || counts.iter().any(|&c| c > 15) || size.is_none_or(|n| n as u64 >= u32::MAX as u64) {
            return err("invalid neutral streaming reference");
        }
        let chunk_rows = chunk_rows.min((8 * 1024 * 1024 / counts.len()).max(1));
        let mut mapping = Vec::new();
        mapping.try_reserve_exact(*offsets.last().unwrap() as usize).map_err(|_| crate::error::Error("cannot allocate streaming token map".into()))?;
        mapping.resize(*offsets.last().unwrap() as usize, SENTINEL);
        let mut buf = Vec::new();
        let mut first_digest = crate::sha256::Sha256::new();
        let token = |f: usize, v: i8| {
            if v < 0 || v as u32 >= counts[f] {
                err("invalid bin in neutral streaming reference")
            } else {
                Ok((offsets[f] + v as u32) as usize)
            }
        };
        while input.next_i8(chunk_rows, &mut buf)? != 0 {
            // SAFETY: i8 has the same one-byte representation as its raw u8 bits.
            first_digest.update(unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf.len()) });
            for row in buf.chunks_exact(counts.len()) {
                for (f, &v) in row.iter().enumerate() {
                    mapping[token(f, v)?] = 0;
                }
            }
        }
        let first_digest = first_digest.finalize();
        after_first_pass(); // normally a no-op; enables deterministic integrity-failure tests
        let mut groups = 0;
        for id in mapping.iter_mut().filter(|id| **id != SENTINEL) {
            *id = groups;
            groups += 1;
        }
        let words = rows.div_ceil(64);
        let posting_words = words.checked_mul(groups as usize).ok_or_else(|| crate::error::Error("streaming posting allocation size overflow".into()))?;
        let mut postings = Vec::new();
        postings.try_reserve_exact(posting_words).map_err(|_| crate::error::Error("cannot allocate streaming postings".into()))?;
        postings.resize(posting_words, 0u64);
        let mut class_masks = Vec::new();
        class_masks.try_reserve_exact(words).map_err(|_| crate::error::Error("cannot allocate streaming class mask".into()))?;
        class_masks.resize(words, 0u64);
        let mut input = NpyRows::open(path)?;
        if input.rows != rows || input.cols != counts.len() {
            return err("reference changed between passes");
        }
        let mut position = 0;
        let mut second_digest = crate::sha256::Sha256::new();
        while input.next_i8(chunk_rows, &mut buf)? != 0 {
            // SAFETY: i8 has the same one-byte representation as its raw u8 bits.
            second_digest.update(unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf.len()) });
            for row in buf.chunks_exact(counts.len()) {
                let bit = 1 << (position % 64);
                let word = position / 64;
                class_masks[word] |= bit;
                for (f, &v) in row.iter().enumerate() {
                    let id = mapping[token(f, v)?];
                    if id == SENTINEL {
                        return err("reference changed between passes");
                    }
                    postings[id as usize * words + word] |= bit;
                }
                position += 1;
            }
        }
        if position != rows || second_digest.finalize() != first_digest {
            return err("reference contents changed between streaming passes");
        }
        Ok(Self { rows, counts, offsets, mapping, postings, class_masks, classes: 1, words })
    }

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
        check_configs(configs)?;
        let radius = configs.iter().map(|&(_, r)| r).max().unwrap().clamp(0, self.counts.len() as i64) as usize;
        self.histogram(queries, radius)?.votes(configs)
    }

    /// Opt-in k-aware extraction (experimental; [`Self::histogram`] stays the baseline).
    ///
    /// Pass 1 accumulates every block's counter planes for the query and keeps them (`planes x words`
    /// u64, about 22 KB at 30,000 rows). Pass 2 is distance-major: level `d` builds the equality mask
    /// for `valid - d` matches over all blocks, counts it per class and adds it to a running total. It
    /// stops after the first level at which every configuration `(k, r)` is settled, i.e. the running
    /// total has reached `k` (so the tie-inclusive cutoff is at or below `d`) or `d >= min(r, valid)`.
    ///
    /// The result is **vote-sufficient, not a full histogram**: cells above the stopping level are left
    /// zero. Every cell up to each configuration's cutoff is exact, so [`Histogram::votes`] for the same
    /// configurations equals the baseline. The same holds after summing such histograms over disjoint
    /// shards: a shard's running total never exceeds the global one, so each shard stops at or after the
    /// global cutoff of every configuration. Do not reuse the cells for other configurations.
    /// `levels` (when given) receives the number of distance levels evaluated, summed over queries.
    pub fn histogram_kstop<T: Bin>(
        &self,
        queries: MatrixRef<'_, T>,
        configs: &[(i64, i64)],
        levels: Option<&mut u64>,
    ) -> Result<Histogram> {
        check_configs(configs)?;
        validate::query_matrix(queries, self.counts.len())?;
        let features = self.counts.len() as i64;
        let cfg: Vec<(u64, i64)> = configs.iter().map(|&(k, r)| (k as u64, r.clamp(-1, features))).collect();
        let radius = cfg.iter().map(|&(_, r)| r).max().unwrap().max(0) as usize;
        let mut result = Histogram::empty(queries.rows(), self.classes, radius, self.counts.len());
        let width = radius + 1;
        let nplanes = planes_for(self.counts.len());
        let stride = nplanes * LANES;
        let mut planes_buf = vec![0u64; self.words.div_ceil(LANES) * stride];
        let mut per_class = vec![0u64; self.classes];
        let mut selected = Vec::with_capacity(self.counts.len());
        let mut counter = BlockCounter::new(nplanes);
        let mut evaluated = 0u64;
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
            // Pass 1: exact counter planes of every block, kept for the whole query.
            for (b, w) in (0..self.words).step_by(LANES).enumerate() {
                counter.reset();
                // Repeated color IDs are added with their full multiplicity, as in the baseline.
                for &off in &selected { counter.add(load(&self.postings[off..], w, self.words)); }
                let dst = &mut planes_buf[b * stride..(b + 1) * stride];
                for (j, plane) in counter.finish().iter().enumerate() {
                    dst[j * LANES..(j + 1) * LANES].copy_from_slice(plane);
                }
            }
            // Pass 2: distance-major; stop once every configuration's cutoff is known.
            let cells = &mut result.counts[q * self.classes * width..(q + 1) * self.classes * width];
            let mut cum = 0u64;
            for d in 0..=radius.min(valid) {
                let matches = valid - d;
                per_class.fill(0);
                for (b, w) in (0..self.words).step_by(LANES).enumerate() {
                    let src = &planes_buf[b * stride..(b + 1) * stride];
                    for lane in 0..LANES.min(self.words - w) {
                        let mut mask = u64::MAX;
                        for j in 0..nplanes {
                            let plane = src[j * LANES + lane];
                            mask &= if matches & (1 << j) != 0 { plane } else { !plane };
                        }
                        for (c, n) in per_class.iter_mut().enumerate() {
                            *n += (mask & self.class_masks[c * self.words + w + lane]).count_ones() as u64;
                        }
                    }
                }
                for (c, &n) in per_class.iter().enumerate() {
                    cells[c * width + d] = n;
                    cum += n;
                }
                evaluated += 1;
                let settled = |&(k, r): &(u64, i64)| r < 0 || d as i64 >= r.min(valid as i64) || cum >= k;
                if cfg.iter().all(settled) { break; }
            }
        }
        if let Some(levels) = levels { *levels += evaluated; }
        Ok(result)
    }

    /// Votes through [`Self::histogram_kstop`]; must equal [`Self::retrieve_many`] exactly.
    pub fn retrieve_many_kstop<T: Bin>(&self, queries: MatrixRef<'_, T>, configs: &[(i64, i64)]) -> Result<Votes> {
        self.histogram_kstop(queries, configs, None)?.votes(configs)
    }
}

fn check_configs(configs: &[(i64, i64)]) -> Result<()> {
    if configs.is_empty() || configs.iter().any(|&(k, _)| k <= 0 || k > u32::MAX as i64) {
        return err("expected configurations with positive uint32 k");
    }
    Ok(())
}

#[cfg(test)]
mod streaming_tests {
    use super::*;
    use crate::matrix::Matrix;
    use crate::npy::Npy;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct Scratch(PathBuf);
    impl Scratch {
        fn new() -> Self {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("flow-index-ck-stream-{}-{id}", std::process::id()));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
        fn reference(&self, rows: usize, cols: usize, data: &[i8]) -> PathBuf {
            let path = self.0.join("reference.npy");
            crate::npy::write(&path, &Npy { descr: "|i1".into(), shape: vec![rows, cols], bytes: data.iter().map(|&x| x as u8).collect() }).unwrap();
            path
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn data(rows: usize, cols: usize) -> Vec<i8> {
        (0..rows * cols).map(|i| ((i * 17 + i / cols * 3 + 1) % 5) as i8).collect()
    }

    #[test]
    fn streamed_postings_masks_histograms_and_tied_votes_match_materialized() {
        let counts = [5, 5, 5, 5];
        let queries = Matrix::new(5, 4, vec![0i8, 1, 2, 3, -1, 2, -1, 4, 4, 4, 4, 4, -1, -1, -1, -1, 9, 0, 1, -1]).unwrap();
        let cfg = [(1, -1), (10, -1), (17, 3), (u32::MAX as i64, -1)];
        for rows in [0, 1, 63, 64, 65, 127, 128, 129, 257] {
            let values = data(rows, counts.len());
            let reference = Matrix::new(rows, counts.len(), values.clone()).unwrap();
            let labels = vec![0; rows];
            let expected = BitmapKnnIndex::new(reference.view(), &counts, &labels, 1, false).unwrap();
            let scratch = Scratch::new();
            let path = scratch.reference(rows, counts.len(), &values);
            for chunk in [1, 7, 64, 65, 129, usize::MAX] {
                let actual = BitmapKnnIndex::stream_neutral(&path, &counts, chunk).unwrap();
                assert_eq!(actual.rows, expected.rows, "rows={rows}, chunk={chunk}");
                assert_eq!(actual.counts, expected.counts);
                assert_eq!(actual.offsets, expected.offsets);
                assert_eq!(actual.mapping, expected.mapping);
                assert_eq!(actual.postings, expected.postings, "rows={rows}, chunk={chunk}");
                assert_eq!(actual.class_masks, expected.class_masks, "rows={rows}, chunk={chunk}");
                assert_eq!(actual.histogram(queries.view(), counts.len()).unwrap(), expected.histogram(queries.view(), counts.len()).unwrap());
                assert_eq!(actual.retrieve_many_kstop(queries.view(), &cfg).unwrap(), expected.retrieve_many_kstop(queries.view(), &cfg).unwrap());
            }
        }
        let values = [0i8, 0, 0, 0, 0, 0];
        let ref_matrix = Matrix::new(3, 2, values.to_vec()).unwrap();
        let q = Matrix::new(1, 2, vec![0i8, 0]).unwrap();
        let material = BitmapKnnIndex::new(ref_matrix.view(), &[2, 2], &[0, 0, 0], 1, false).unwrap();
        let scratch = Scratch::new();
        let path = scratch.reference(3, 2, &values);
        let streamed = BitmapKnnIndex::stream_neutral(&path, &[2, 2], 2).unwrap();
        assert_eq!(streamed.histogram(q.view(), 2).unwrap().counts, vec![3, 0, 0]);
        assert_eq!(streamed.retrieve_many_kstop(q.view(), &[(1, 2)]).unwrap().data, vec![3]);
        assert_eq!(streamed.retrieve_many_kstop(q.view(), &[(1, 2)]).unwrap(), material.retrieve_many_kstop(q.view(), &[(1, 2)]).unwrap());
    }

    #[test]
    fn streaming_builder_rejects_bad_inputs_and_row_count_overflow_before_allocation() {
        let scratch = Scratch::new();
        let ok = scratch.reference(2, 2, &[0, 1, 1, 0]);
        assert!(BitmapKnnIndex::stream_neutral(&ok, &[2, 2], 0).is_err());
        assert!(BitmapKnnIndex::stream_neutral(&ok, &[2], 1).is_err());
        assert!(BitmapKnnIndex::stream_neutral(&ok, &[16, 2], 1).is_err());
        assert!(BitmapKnnIndex::stream_neutral(&ok, &[0, 2], 1).is_err());
        let missing = scratch.reference(2, 2, &[0, -1, 1, 0]);
        assert!(BitmapKnnIndex::stream_neutral(&missing, &[2, 2], 1).is_err());
        let outside = scratch.reference(2, 2, &[0, 2, 1, 0]);
        assert!(BitmapKnnIndex::stream_neutral(&outside, &[2, 2], 1).is_err());
        let overflow = scratch.0.join("overflow.npy");
        crate::npy::write(&overflow, &Npy { descr: "|i1".into(), shape: vec![(u32::MAX as usize / 2) + 1, 2], bytes: vec![] }).unwrap();
        assert!(BitmapKnnIndex::stream_neutral(&overflow, &[2, 2], 1).is_err());
    }

    #[test]
    fn streaming_builder_detects_reference_changes_between_passes() {
        let scratch = Scratch::new();
        let path = scratch.reference(3, 2, &[0, 0, 1, 1, 0, 1]);
        let changed = path.clone();
        let result = BitmapKnnIndex::stream_neutral_after_first_pass(&path, &[2, 2], 2, move || {
            crate::npy::write(&changed, &Npy { descr: "|i1".into(), shape: vec![3, 2], bytes: vec![1, 1, 0, 0, 1, 0] }).unwrap();
        });
        match result {
            Err(error) => assert!(error.to_string().contains("changed between streaming passes")),
            Ok(_) => panic!("changed input unexpectedly built an index"),
        }
    }

    #[test]
    fn streaming_builder_accepts_supported_i16_npy_dtype() {
        let scratch = Scratch::new();
        let path = scratch.0.join("i16.npy");
        crate::npy::write(&path, &Npy { descr: "<i2".into(), shape: vec![1, 2], bytes: [0i16, 1].into_iter().flat_map(i16::to_le_bytes).collect() }).unwrap();
        // The row reader supports i16 conversion too, which is intentionally compatible if values fit i8.
        assert!(BitmapKnnIndex::stream_neutral(&path, &[2, 2], 1).is_ok());
    }
}

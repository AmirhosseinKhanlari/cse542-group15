//! Conventional and color-class inverted indexes (ports of `InvertedIndex` in `pipeline/flow_retrieval.py`
//! and `BoundedInvertedIndex` in `pipeline/bounded_indexing.py`).
//!
//! Both constructors produce the same CSR layout: `uint32` postings in ascending reference-row order,
//! `posting_offsets`, `feature_offsets`, optional `token_to_color` and the sparse missing-row postings.
//! The query path ([`InvertedIndex::score`]) is shared, as the Python subclass inherits it.

use std::collections::HashMap;

use crate::arrays::{ArrayRef, NamedArray};
use crate::error::{err, Result};
use crate::matrix::{Bin, MatrixRef};
use crate::partition::{refinement_scratch_bytes, summarize_partition, Strategy};
use crate::validate::{self, SENTINEL};

/// Query work counters (Python `flow_retrieval.Work`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Work {
    pub traversals: u64,
    pub entries: u64,
    pub missing_traversals: u64,
    pub missing_entries: u64,
}

#[derive(Debug, Clone)]
pub struct InvertedIndex {
    rows: usize,
    row_count: u32,
    feature_offsets: Vec<u32>,
    token_to_color: Option<Vec<u32>>,
    values: Vec<u32>,
    offsets: Vec<u32>,
    missing: Vec<u32>,
    missing_offsets: Vec<u32>,
}

/// `flow_retrieval._flatten`: concatenated postings and their `uint32` CSR offsets.
fn flatten(lists: &[&[u32]]) -> (Vec<u32>, Vec<u32>) {
    let total: usize = lists.iter().map(|p| p.len()).sum();
    let mut values = Vec::with_capacity(total);
    let mut offsets = Vec::with_capacity(lists.len() + 1);
    offsets.push(0u32);
    for posting in lists {
        values.extend_from_slice(posting);
        offsets.push(values.len() as u32); // total < u32::MAX: reference size is checked
    }
    (values, offsets)
}

impl InvertedIndex {
    /// The original construction: one growable posting list per token, built in one pass over the
    /// reference, color classes found by hashing whole posting lists, then concatenated into CSR.
    pub fn new<T: Bin>(reference: MatrixRef<'_, T>, bin_counts: &[i64], colors: bool) -> Result<Self> {
        let counts = validate::bin_counts(bin_counts)?;
        let complete =
            validate::reference(reference, &counts, "reference bins or encoded posting offsets out of range")?;
        let feature_offsets = validate::feature_offsets(&counts);
        let n_tokens = feature_offsets[counts.len()] as usize;

        let mut lists: Vec<Vec<u32>> = vec![Vec::new(); n_tokens];
        let mut missing_lists: Vec<Vec<u32>> = if complete { Vec::new() } else { vec![Vec::new(); counts.len()] };
        for r in 0..reference.rows() {
            for (f, &v) in reference.row(r).iter().enumerate() {
                let v = v.get();
                if v >= 0 {
                    lists[(feature_offsets[f] + v as u32) as usize].push(r as u32);
                } else {
                    missing_lists[f].push(r as u32);
                }
            }
        }

        let mut token_to_color = None;
        let (values, offsets) = if colors {
            // Whole posting lists are the keys; equality is exact, not digest-only.
            let mut keys: HashMap<&[u32], u32> = HashMap::new();
            let mut unique: Vec<&[u32]> = Vec::new();
            let mut map = vec![SENTINEL; n_tokens];
            for (token, posting) in lists.iter().enumerate() {
                if !posting.is_empty() {
                    let next = unique.len() as u32;
                    let color = *keys.entry(posting.as_slice()).or_insert(next);
                    if color == next {
                        unique.push(posting);
                    }
                    map[token] = color;
                }
            }
            token_to_color = Some(map);
            flatten(&unique)
        } else {
            flatten(&lists.iter().map(Vec::as_slice).collect::<Vec<_>>())
        };
        let (missing, missing_offsets) = flatten(&missing_lists.iter().map(Vec::as_slice).collect::<Vec<_>>());

        Ok(Self {
            rows: reference.rows(),
            row_count: reference.rows() as u32,
            feature_offsets,
            token_to_color,
            values,
            offsets,
            missing,
            missing_offsets,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn is_color(&self) -> bool {
        self.token_to_color.is_some()
    }

    /// Same keys, order, dtypes and shapes as Python `InvertedIndex.arrays()`.
    pub fn arrays(&self) -> Vec<NamedArray<'_>> {
        let mut result: Vec<NamedArray<'_>> = vec![
            ("row_count", vec![], ArrayRef::U32(std::slice::from_ref(&self.row_count))),
            ("feature_offsets", vec![self.feature_offsets.len()], ArrayRef::U32(&self.feature_offsets)),
            ("postings", vec![self.values.len()], ArrayRef::U32(&self.values)),
            ("posting_offsets", vec![self.offsets.len()], ArrayRef::U32(&self.offsets)),
        ];
        if let Some(map) = &self.token_to_color {
            result.push(("token_to_color", vec![map.len()], ArrayRef::U32(map)));
        }
        if !self.missing.is_empty() {
            result.push(("missing", vec![self.missing.len()], ArrayRef::U32(&self.missing)));
            result.push(("missing_offsets", vec![self.missing_offsets.len()], ArrayRef::U32(&self.missing_offsets)));
        }
        result
    }

    /// Maximum agreement fraction per query over references sharing at least one valid feature (NaN if none),
    /// bit-identical to Python, and the same `Work` counters when `work` is given.
    pub fn score<T: Bin>(&self, queries: MatrixRef<'_, T>, mut work: Option<&mut Work>) -> Result<Vec<f64>> {
        let features = self.feature_offsets.len() - 1;
        validate::query_matrix(queries, features)?;
        let mut out = vec![f64::NAN; queries.rows()];
        if self.rows == 0 {
            return Ok(out);
        }
        let mut accumulator = vec![0u16; self.rows];
        let mut denom = if self.missing.is_empty() { Vec::new() } else { vec![0u16; self.rows] };
        let mut ids: Vec<(u32, u16)> = Vec::with_capacity(features);
        let mut colors: Vec<u32> = Vec::with_capacity(features);

        for (i, slot) in out.iter_mut().enumerate() {
            let query = queries.row(i);
            let nvalid = query.iter().filter(|v| v.get() >= 0).count();
            if nvalid == 0 {
                continue;
            }
            ids.clear();
            match &self.token_to_color {
                None => {
                    for (f, &v) in query.iter().enumerate() {
                        let v = v.get();
                        let width = (self.feature_offsets[f + 1] - self.feature_offsets[f]) as i64;
                        if v >= 0 && v < width {
                            let token = (self.feature_offsets[f] + v as u32) as usize;
                            if self.offsets[token] != self.offsets[token + 1] {
                                ids.push((token as u32, 1));
                            }
                        }
                    }
                }
                Some(map) => {
                    // Distinct colors in ascending order with their multiplicities (Python's bincount).
                    colors.clear();
                    for (f, &v) in query.iter().enumerate() {
                        let v = v.get();
                        let width = (self.feature_offsets[f + 1] - self.feature_offsets[f]) as i64;
                        if v >= 0 && v < width {
                            let color = map[(self.feature_offsets[f] + v as u32) as usize];
                            if color != SENTINEL {
                                colors.push(color);
                            }
                        }
                    }
                    colors.sort_unstable();
                    for &color in &colors {
                        match ids.last_mut() {
                            Some((last, weight)) if *last == color => *weight += 1,
                            _ => ids.push((color, 1)),
                        }
                    }
                }
            }

            accumulator.fill(0);
            let mut entries = 0u64;
            for &(id, weight) in &ids {
                let (lo, hi) = (self.offsets[id as usize] as usize, self.offsets[id as usize + 1] as usize);
                for &r in &self.values[lo..hi] {
                    let a = &mut accumulator[r as usize];
                    *a = a.wrapping_add(weight); // NumPy uint16 arithmetic; the sum never exceeds the feature count
                }
                entries += (hi - lo) as u64;
            }
            if let Some(w) = work.as_deref_mut() {
                w.traversals += ids.len() as u64;
                w.entries += entries;
            }

            if self.missing.is_empty() {
                let best = *accumulator.iter().max().expect("rows > 0");
                *slot = best as f64 / nvalid as f64;
            } else {
                denom.fill(nvalid as u16);
                for (f, &v) in query.iter().enumerate() {
                    if v.get() < 0 {
                        continue;
                    }
                    let (a, b) = (self.missing_offsets[f] as usize, self.missing_offsets[f + 1] as usize);
                    if a != b {
                        for &r in &self.missing[a..b] {
                            denom[r as usize] -= 1;
                        }
                        if let Some(w) = work.as_deref_mut() {
                            w.missing_traversals += 1;
                            w.missing_entries += (b - a) as u64;
                        }
                    }
                }
                let mut best = f64::NEG_INFINITY;
                for (&m, &d) in accumulator.iter().zip(&denom) {
                    if d > 0 {
                        best = best.max(m as f64 / d as f64);
                    }
                }
                if best.is_finite() {
                    *slot = best;
                }
            }
        }
        Ok(out)
    }
}

/// Bounded CSR construction with the exact layout and query behavior of [`InvertedIndex`].
///
/// Conventional postings: a counting pass, `uint32` prefix sums, and a fill pass that writes each row
/// straight into its final posting slot. Color postings: a partition-refinement summary (word or direct),
/// one representative token per color, and the same counting/fill passes over the representatives only.
/// Construction scratch depends on the vocabulary and the number of features, not on the reference rows.
#[derive(Debug, Clone)]
pub struct BoundedInvertedIndex {
    index: InvertedIndex,
    build_chunk: usize,
    strategy: Option<Strategy>,
    scratch_bytes: usize,
}

fn csr_offsets(counts: &[u32]) -> Result<(Vec<u32>, u64)> {
    let total: u64 = counts.iter().map(|&c| c as u64).sum();
    if total > u32::MAX as u64 {
        return err("CSR posting offset overflow");
    }
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    let mut running = 0u32;
    offsets.push(0);
    for &c in counts {
        running += c;
        offsets.push(running);
    }
    Ok((offsets, total))
}

/// `bounded_indexing._representatives`: the first nonempty token of each color.
fn representatives(token_class: &[u32], token_count: &[u32]) -> Result<Vec<usize>> {
    let n_colors = token_class.iter().filter(|&&c| c != SENTINEL).map(|&c| c as usize + 1).max().unwrap_or(0);
    let mut reps = vec![usize::MAX; n_colors];
    for (token, (&cls, &count)) in token_class.iter().zip(token_count).enumerate() {
        if cls == SENTINEL || count == 0 {
            continue;
        }
        if reps[cls as usize] == usize::MAX {
            reps[cls as usize] = token;
        }
    }
    if reps.contains(&usize::MAX) {
        return err("missing color representative");
    }
    Ok(reps)
}

impl BoundedInvertedIndex {
    /// `build_chunk` is validated and recorded for interface parity with Python. Python chunks only to
    /// bound NumPy's per-chunk boolean temporaries; this port streams rows into the final arrays and has
    /// no per-chunk temporaries, so the value changes neither the result nor the allocations.
    pub fn new<T: Bin>(
        reference: MatrixRef<'_, T>,
        bin_counts: &[i64],
        colors: bool,
        build_chunk: usize,
        strategy: Strategy,
    ) -> Result<Self> {
        if build_chunk < 1 {
            return err("build_chunk must be positive");
        }
        let counts = validate::bin_counts(bin_counts)?;
        let complete = validate::reference(reference, &counts, "reference bins or missing marker out of range")?;
        let feature_offsets = validate::feature_offsets(&counts);
        let features = counts.len();
        let n_tokens = feature_offsets[features] as usize;
        let rows = reference.rows();

        // Present-token counts and, for colors, the token -> posting-list slot map.
        let mut scratch = 0usize;
        let (token_to_color, present_count, slot_of): (Option<Vec<u32>>, Vec<u32>, Option<Vec<u32>>) = if colors {
            let summary = summarize_partition(reference, &feature_offsets, strategy)?;
            let reps = representatives(&summary.token_class, &summary.token_count)?;
            let present: Vec<u32> = reps.iter().map(|&t| summary.token_count[t]).collect();
            let mut allowed = vec![SENTINEL; n_tokens];
            for (color, &token) in reps.iter().enumerate() {
                allowed[token] = color as u32;
            }
            scratch += refinement_scratch_bytes(n_tokens, features, strategy)
                + reps.len() * std::mem::size_of::<usize>()
                + present.len() * 4
                + allowed.len() * 4;
            (Some(summary.token_class), present, Some(allowed))
        } else {
            let mut present = vec![0u32; n_tokens];
            for r in 0..rows {
                for (f, &v) in reference.row(r).iter().enumerate() {
                    let v = v.get();
                    if v >= 0 {
                        present[(feature_offsets[f] + v as u32) as usize] += 1;
                    }
                }
            }
            scratch += present.len() * 4;
            (None, present, None)
        };
        let (offsets, present_total) = csr_offsets(&present_count)?;
        drop(present_count);

        let mut missing_count = vec![0u32; features];
        if !complete {
            for r in 0..rows {
                for (f, &v) in reference.row(r).iter().enumerate() {
                    if v.get() == -1 {
                        missing_count[f] += 1;
                    }
                }
            }
        }
        let (missing_offsets, missing_total) = csr_offsets(&missing_count)?;
        scratch += missing_count.len() * 4;
        drop(missing_count);
        if present_total + missing_total > u32::MAX as u64 {
            return err("combined posting offset overflow");
        }

        // Fill: rows arrive in ascending order, so every posting list is ascending.
        let mut values = vec![0u32; present_total as usize];
        let mut missing = vec![0u32; missing_total as usize];
        let mut cursor: Vec<usize> = offsets[..offsets.len() - 1].iter().map(|&o| o as usize).collect();
        let mut missing_cursor: Vec<usize> =
            missing_offsets[..features].iter().map(|&o| o as usize).collect();
        scratch += (cursor.len() + missing_cursor.len()) * std::mem::size_of::<usize>();
        for r in 0..rows {
            for (f, &v) in reference.row(r).iter().enumerate() {
                let v = v.get();
                if v < 0 {
                    missing[missing_cursor[f]] = r as u32;
                    missing_cursor[f] += 1;
                    continue;
                }
                let token = (feature_offsets[f] + v as u32) as usize;
                let slot = match &slot_of {
                    None => token,
                    Some(allowed) => match allowed[token] {
                        SENTINEL => continue,
                        color => color as usize,
                    },
                };
                values[cursor[slot]] = r as u32;
                cursor[slot] += 1;
            }
        }

        Ok(Self {
            index: InvertedIndex {
                rows,
                row_count: rows as u32,
                feature_offsets,
                token_to_color,
                values,
                offsets,
                missing,
                missing_offsets,
            },
            build_chunk,
            strategy: if colors { Some(strategy) } else { None },
            scratch_bytes: scratch,
        })
    }

    pub fn index(&self) -> &InvertedIndex {
        &self.index
    }

    pub fn into_index(self) -> InvertedIndex {
        self.index
    }

    pub fn build_chunk(&self) -> usize {
        self.build_chunk
    }

    pub fn strategy(&self) -> Option<Strategy> {
        self.strategy
    }

    /// Total bytes of the temporaries this Rust constructor allocated, excluding the persistent arrays:
    /// an upper bound on its construction scratch peak. Not Python's NumPy estimate, and not a measured RSS.
    pub fn scratch_bytes(&self) -> usize {
        self.scratch_bytes
    }

    pub fn arrays(&self) -> Vec<NamedArray<'_>> {
        self.index.arrays()
    }

    pub fn score<T: Bin>(&self, queries: MatrixRef<'_, T>, work: Option<&mut Work>) -> Result<Vec<f64>> {
        self.index.score(queries, work)
    }
}

//! Exhaustive search (ports of `BruteForce` and `BoundedBruteForce` in `pipeline/flow_retrieval.py`).
//!
//! When every bin count is at most 15 and the reference has no missing cells, rows are packed 16 features
//! per `uint64` (4-bit codes; code 15 marks a missing or unseen query value and never occurs in the
//! reference) and compared with XOR plus a nibble popcount. Otherwise the reference is stored as `int16`
//! by feature and compared feature by feature with a per-pair common-valid denominator.

use crate::arrays::{ArrayRef, NamedArray};
use crate::error::{err, Result};
use crate::matrix::{Bin, MatrixRef};
use crate::validate;

const NIBBLES: u64 = 0x1111_1111_1111_1111;
const QUERY_BLOCK: usize = 32;
const REF_CHUNK: usize = 2048;

/// Number of nonzero 4-bit nibbles of `diff`: the Python `bits`/`pairs` collapse followed by the
/// byte-sum multiply, which equals the popcount of the collapsed nibble bits.
#[inline(always)]
fn nibble_mismatches(diff: u64) -> u32 {
    let bits = diff | (diff >> 1);
    ((bits | (bits >> 2)) & NIBBLES).count_ones()
}

#[inline(always)]
fn code<T: Bin>(v: T, count: u32) -> u64 {
    let v = v.get();
    if v >= 0 && v < count as i64 {
        v as u64
    } else {
        15
    }
}

pub(crate) fn words_for(features: usize) -> usize {
    features.div_ceil(16)
}

/// `flow_retrieval._pack` as written: one full `rows x padded_features` code matrix, a `rows x words`
/// matrix of OR-reduced words, then the transpose to `words x rows`. The original constructor and
/// query path keep these whole-input temporaries; the bounded variant packs straight into its output.
fn pack_whole<T: Bin>(m: MatrixRef<'_, T>, counts: &[u32]) -> Vec<u64> {
    let (rows, features) = (m.rows(), counts.len());
    let words = words_for(features);
    let width = words * 16;
    let mut padded = vec![0u64; rows * width];
    for r in 0..rows {
        for (j, (&v, &c)) in m.row(r).iter().zip(counts).enumerate() {
            padded[r * width + j] = code(v, c);
        }
    }
    let mut row_words = vec![0u64; rows * words];
    for r in 0..rows {
        for w in 0..words {
            let mut word = 0u64;
            for k in 0..16 {
                word |= padded[r * width + w * 16 + k] << (4 * k);
            }
            row_words[r * words + w] = word;
        }
    }
    drop(padded);
    let mut out = vec![0u64; words * rows];
    for r in 0..rows {
        for w in 0..words {
            out[w * rows + r] = row_words[r * words + w];
        }
    }
    out
}

/// Pack one row into `words` codes, writing `out[w * stride]` (straight into a `words x n` layout).
#[inline]
fn pack_row_into<T: Bin>(row: &[T], counts: &[u32], out: &mut [u64], column: usize, stride: usize) {
    for (w, (vals, cnts)) in row.chunks(16).zip(counts.chunks(16)).enumerate() {
        let mut word = 0u64;
        for (k, (&v, &c)) in vals.iter().zip(cnts).enumerate() {
            word |= code(v, c) << (4 * k);
        }
        out[w * stride + column] = word;
    }
}

#[derive(Debug, Clone)]
enum Layout {
    /// `words x rows` packed codes.
    Packed(Vec<u64>),
    /// `features x rows` bins.
    Unpacked(Vec<i16>),
}

fn arrays_of<'a>(counts: &'a [u32], rows: usize, layout: &'a Layout) -> Vec<NamedArray<'a>> {
    let counts_entry: NamedArray<'a> = ("bin_counts", vec![counts.len()], ArrayRef::U32(counts));
    match layout {
        Layout::Packed(data) => {
            vec![counts_entry, ("packed", vec![words_for(counts.len()), rows], ArrayRef::U64(data))]
        }
        Layout::Unpacked(data) => vec![counts_entry, ("bins_by_feature", vec![counts.len(), rows], ArrayRef::I16(data))],
    }
}

fn transpose_bins<T: Bin>(reference: MatrixRef<'_, T>) -> Vec<i16> {
    let (rows, features) = (reference.rows(), reference.cols());
    let mut data = vec![0i16; features * rows];
    for r in 0..rows {
        for (f, &v) in reference.row(r).iter().enumerate() {
            data[f * rows + r] = v.get() as i16; // validated: -1..=32766
        }
    }
    data
}

/// `count / valid` as Python's `np.divide(..., where=valid > 0)` with `-inf` elsewhere.
#[inline(always)]
fn ratio(count: i64, valid: i64) -> f64 {
    if valid > 0 {
        count as f64 / valid as f64
    } else {
        f64::NEG_INFINITY
    }
}

#[inline(always)]
fn finite_or_nan(x: f64) -> f64 {
    if x.is_finite() {
        x
    } else {
        f64::NAN
    }
}

/// Blocked exhaustive search, the original construction and query path.
#[derive(Debug, Clone)]
pub struct BruteForce {
    bin_counts: Vec<u32>,
    rows: usize,
    layout: Layout,
}

impl BruteForce {
    pub fn new<T: Bin>(reference: MatrixRef<'_, T>, bin_counts: &[i64]) -> Result<Self> {
        let counts = validate::bin_counts(bin_counts)?;
        let complete =
            validate::reference(reference, &counts, "reference bins or encoded posting offsets out of range")?;
        let packed = counts.iter().all(|&c| c <= 15) && complete;
        let layout = if packed {
            Layout::Packed(pack_whole(reference, &counts))
        } else {
            Layout::Unpacked(transpose_bins(reference))
        };
        Ok(Self { bin_counts: counts, rows: reference.rows(), layout })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn packed(&self) -> bool {
        matches!(self.layout, Layout::Packed(_))
    }

    pub fn arrays(&self) -> Vec<NamedArray<'_>> {
        arrays_of(&self.bin_counts, self.rows, &self.layout)
    }

    /// Blocks of 32 queries against chunks of 2,048 references; each (block, chunk) allocates its
    /// match matrix, as in Python.
    pub fn score<T: Bin>(&self, queries: MatrixRef<'_, T>) -> Result<Vec<f64>> {
        let features = self.bin_counts.len();
        validate::query_matrix(queries, features)?;
        let nq = queries.rows();
        let mut out = vec![f64::NAN; nq];
        if self.rows == 0 {
            return Ok(out);
        }
        let packed_queries = match self.layout {
            Layout::Packed(_) => pack_whole(queries, &self.bin_counts),
            Layout::Unpacked(_) => Vec::new(),
        };
        let mut i = 0;
        while i < nq {
            let b = QUERY_BLOCK.min(nq - i);
            let valid: Vec<i64> =
                (i..i + b).map(|q| queries.row(q).iter().filter(|v| v.get() >= 0).count() as i64).collect();
            let mut best = vec![f64::NEG_INFINITY; b];
            let mut j = 0;
            while j < self.rows {
                let m = REF_CHUNK.min(self.rows - j);
                match &self.layout {
                    Layout::Packed(data) => {
                        let mut matches = vec![0u16; b * m];
                        for w in 0..words_for(features) {
                            let refs = &data[w * self.rows + j..w * self.rows + j + m];
                            for qi in 0..b {
                                let qw = packed_queries[w * nq + i + qi];
                                for (acc, &rw) in matches[qi * m..(qi + 1) * m].iter_mut().zip(refs) {
                                    *acc += nibble_mismatches(qw ^ rw) as u16;
                                }
                            }
                        }
                        for qi in 0..b {
                            let fewest = *matches[qi * m..(qi + 1) * m].iter().min().expect("m > 0");
                            best[qi] = best[qi].max(ratio(features as i64 - fewest as i64, valid[qi]));
                        }
                    }
                    Layout::Unpacked(data) => {
                        let mut matches = vec![0u16; b * m];
                        let mut common = vec![0u16; b * m];
                        unpacked_chunk(queries, i, b, data, self.rows, j, m, &mut matches, &mut common);
                        for qi in 0..b {
                            best[qi] = best[qi].max(best_ratio(&matches[qi * m..(qi + 1) * m], &common[qi * m..(qi + 1) * m]));
                        }
                    }
                }
                j += m;
            }
            for qi in 0..b {
                out[i + qi] = finite_or_nan(best[qi]);
            }
            i += b;
        }
        Ok(out)
    }
}

/// Accumulate matches and common-valid counts of queries `i..i+b` against reference rows `j..j+m`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn unpacked_chunk<T: Bin>(
    queries: MatrixRef<'_, T>,
    i: usize,
    b: usize,
    data: &[i16],
    rows: usize,
    j: usize,
    m: usize,
    matches: &mut [u16],
    common: &mut [u16],
) {
    for f in 0..queries.cols() {
        let refs = &data[f * rows + j..f * rows + j + m];
        for qi in 0..b {
            let v = queries.row(i + qi)[f].get();
            if v < 0 {
                continue;
            }
            let row_matches = &mut matches[qi * m..(qi + 1) * m];
            let row_common = &mut common[qi * m..(qi + 1) * m];
            for ((mt, cm), &rv) in row_matches.iter_mut().zip(row_common.iter_mut()).zip(refs) {
                let valid = (rv >= 0) as u16;
                *cm += valid;
                *mt += valid & ((v == rv as i64) as u16);
            }
        }
    }
}

/// `flow_retrieval._best` for one query: max of matches/common where common > 0, else -inf.
#[inline]
fn best_ratio(matches: &[u16], common: &[u16]) -> f64 {
    let mut best = f64::NEG_INFINITY;
    for (&mt, &cm) in matches.iter().zip(common) {
        if cm > 0 {
            best = best.max(mt as f64 / cm as f64);
        }
    }
    best
}

/// Mismatch accumulator element: `u8` when the feature count fits (as Python), else `u16`.
pub(crate) trait Acc: Copy + Ord + Default + Send + Sync + 'static {
    fn add(self, x: u32) -> Self;
    fn wide(self) -> i64;
}

/// Pack a query block into the `words x b` layout read by [`packed_mismatch_tile`].
pub(crate) fn pack_query_block<T: Bin>(block: MatrixRef<'_, T>, counts: &[u32], qbuf: &mut [u64]) {
    let b = block.rows();
    for qi in 0..b {
        pack_row_into(block.row(qi), counts, qbuf, qi, b);
    }
}

/// The shared packed kernel: raw nibble mismatches of `b` packed queries (`qbuf`, `words x b`) against
/// `m` reference columns starting at column `start` of `data` (`words x ld`, row stride `ld`), written to
/// `tile[qi * m + r]`. Missing and unseen query codes always differ; padding nibbles never differ.
///
/// One pass per packed word over a contiguous run of reference words keeps the inner loop a
/// vectorizable XOR / nibble-collapse / popcount / add over `m` elements.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn packed_mismatch_tile<A: Acc>(
    qbuf: &[u64],
    b: usize,
    words: usize,
    data: &[u64],
    ld: usize,
    start: usize,
    m: usize,
    tile: &mut [A],
) {
    let tile = &mut tile[..b * m];
    tile.fill(A::default());
    for w in 0..words {
        let refs = &data[w * ld + start..w * ld + start + m];
        for qi in 0..b {
            let qw = qbuf[w * b + qi];
            for (a, &rw) in tile[qi * m..(qi + 1) * m].iter_mut().zip(refs) {
                *a = a.add(nibble_mismatches(qw ^ rw)); // each term <= 16
            }
        }
    }
}

impl Acc for u8 {
    #[inline(always)]
    fn add(self, x: u32) -> Self {
        self.wrapping_add(x as u8)
    }
    #[inline(always)]
    fn wide(self) -> i64 {
        self as i64
    }
}

impl Acc for u16 {
    #[inline(always)]
    fn add(self, x: u32) -> Self {
        self.wrapping_add(x as u16)
    }
    #[inline(always)]
    fn wide(self) -> i64 {
        self as i64
    }
}

#[derive(Debug, Clone)]
enum Buffers {
    /// Packed query block (`words x query_block`) and the mismatch accumulator.
    PackedU8(Vec<u64>, Vec<u8>),
    PackedU16(Vec<u64>, Vec<u16>),
    /// Matches and common-valid counts.
    Unpacked(Vec<u16>, Vec<u16>),
}

impl Buffers {
    fn bytes(&self) -> usize {
        match self {
            Buffers::PackedU8(q, a) => q.len() * 8 + a.len(),
            Buffers::PackedU16(q, a) => q.len() * 8 + a.len() * 2,
            Buffers::Unpacked(m, c) => (m.len() + c.len()) * 2,
        }
    }
}

/// Memory-bounded variant: same layout and bit-identical scores. Packs each reference row straight into
/// the final array, packs one query block at a time, reuses preallocated `query_block x ref_chunk` buffers
/// and keeps a running minimum mismatch count per query.
#[derive(Debug, Clone)]
pub struct BoundedBruteForce {
    bin_counts: Vec<u32>,
    rows: usize,
    layout: Layout,
    query_block: usize,
    ref_chunk: usize,
    build_chunk: usize,
    buffers: Option<Buffers>,
}

impl BoundedBruteForce {
    /// Reopen the original `words x rows` packed representation produced by the streaming builder.
    pub(crate) fn from_packed_parts(
        bin_counts: Vec<u32>, rows: usize, data: Vec<u64>, query_block: usize, ref_chunk: usize,
    ) -> Result<Self> {
        let expected = words_for(bin_counts.len()).checked_mul(rows);
        if query_block == 0 || ref_chunk == 0 || bin_counts.is_empty()
            || bin_counts.iter().any(|&count| count == 0 || count > 15)
            || expected != Some(data.len())
        {
            return err("invalid streamed packed index dimensions");
        }
        Ok(Self { bin_counts, rows, layout: Layout::Packed(data), query_block, ref_chunk, build_chunk: 0, buffers: None })
    }

    /// Python's defaults are `query_block=32, ref_chunk=2048, build_chunk=4096`. `build_chunk` is
    /// validated and recorded; rows are packed directly, so it does not change allocations here.
    pub fn new<T: Bin>(
        reference: MatrixRef<'_, T>,
        bin_counts: &[i64],
        query_block: usize,
        ref_chunk: usize,
        build_chunk: usize,
    ) -> Result<Self> {
        if query_block.min(ref_chunk).min(build_chunk) < 1 {
            return err("block and chunk sizes must be positive");
        }
        let counts = validate::bin_counts(bin_counts)?;
        let complete =
            validate::reference(reference, &counts, "reference bins or encoded posting offsets out of range")?;
        let rows = reference.rows();
        let packed = counts.iter().all(|&c| c <= 15) && complete;
        let layout = if packed {
            let mut data = vec![0u64; words_for(counts.len()) * rows];
            for r in 0..rows {
                pack_row_into(reference.row(r), &counts, &mut data, r, rows);
            }
            Layout::Packed(data)
        } else {
            Layout::Unpacked(transpose_bins(reference))
        };
        Ok(Self { bin_counts: counts, rows, layout, query_block, ref_chunk, build_chunk, buffers: None })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn packed(&self) -> bool {
        matches!(self.layout, Layout::Packed(_))
    }

    pub fn build_chunk(&self) -> usize {
        self.build_chunk
    }

    pub fn query_block(&self) -> usize {
        self.query_block
    }

    pub fn ref_chunk(&self) -> usize {
        self.ref_chunk
    }

    pub fn bin_counts(&self) -> &[u32] {
        &self.bin_counts
    }

    /// The `words x rows` packed codes, when the layout is packed.
    pub(crate) fn packed_data(&self) -> Option<&[u64]> {
        match &self.layout {
            Layout::Packed(data) => Some(data),
            Layout::Unpacked(_) => None,
        }
    }

    pub fn arrays(&self) -> Vec<NamedArray<'_>> {
        arrays_of(&self.bin_counts, self.rows, &self.layout)
    }

    /// Bytes of the reusable query buffers (allocated by the first query), like Python's
    /// `scratch_bytes()`; this port needs fewer buffers, so the value is smaller than Python's.
    pub fn scratch_bytes(&self) -> usize {
        self.buffers.as_ref().map_or(0, Buffers::bytes)
    }

    fn ensure_buffers(&mut self) {
        if self.buffers.is_some() {
            return;
        }
        let size = self.query_block * self.ref_chunk.min(self.rows.max(1));
        let features = self.bin_counts.len();
        self.buffers = Some(match self.layout {
            Layout::Packed(_) => {
                let q = vec![0u64; words_for(features) * self.query_block];
                if features <= u8::MAX as usize {
                    Buffers::PackedU8(q, vec![0; size])
                } else {
                    Buffers::PackedU16(q, vec![0; size])
                }
            }
            Layout::Unpacked(_) => Buffers::Unpacked(vec![0; size], vec![0; size]),
        });
    }

    pub fn score<T: Bin>(&mut self, queries: MatrixRef<'_, T>) -> Result<Vec<f64>> {
        let features = self.bin_counts.len();
        validate::query_matrix(queries, features)?;
        let nq = queries.rows();
        let mut out = vec![f64::NAN; nq];
        if self.rows == 0 {
            return Ok(out);
        }
        self.ensure_buffers();
        let mut buffers = self.buffers.take().expect("allocated");
        let mut i = 0;
        while i < nq {
            let b = self.query_block.min(nq - i);
            let block = queries.slice_rows(i, i + b);
            match (&self.layout, &mut buffers) {
                (Layout::Packed(data), Buffers::PackedU8(qbuf, acc)) => {
                    self.packed_block(block, data, qbuf, acc, &mut out[i..i + b])
                }
                (Layout::Packed(data), Buffers::PackedU16(qbuf, acc)) => {
                    self.packed_block(block, data, qbuf, acc, &mut out[i..i + b])
                }
                (Layout::Unpacked(data), Buffers::Unpacked(matches, common)) => {
                    self.unpacked_block(block, data, matches, common, &mut out[i..i + b])
                }
                _ => unreachable!("buffers match the layout"),
            }
            i += b;
        }
        self.buffers = Some(buffers);
        Ok(out)
    }

    fn packed_block<T: Bin, A: Acc>(
        &self,
        block: MatrixRef<'_, T>,
        data: &[u64],
        qbuf: &mut [u64],
        acc: &mut [A],
        out: &mut [f64],
    ) {
        let (b, features) = (block.rows(), self.bin_counts.len());
        let words = words_for(features);
        pack_query_block(block, &self.bin_counts, qbuf);
        let mut fewest = vec![i64::MAX; b];
        let mut j = 0;
        while j < self.rows {
            let m = self.ref_chunk.min(self.rows - j);
            let mismatches = &mut acc[..b * m];
            packed_mismatch_tile(qbuf, b, words, data, self.rows, j, m, mismatches);
            for qi in 0..b {
                let local = mismatches[qi * m..(qi + 1) * m].iter().min().expect("m > 0").wide();
                fewest[qi] = fewest[qi].min(local);
            }
            j += m;
        }
        // The denominator is fixed per query, so the fewest mismatches gives the maximum score exactly.
        for qi in 0..b {
            let valid = block.row(qi).iter().filter(|v| v.get() >= 0).count() as i64;
            out[qi] = finite_or_nan(ratio(features as i64 - fewest[qi], valid));
        }
    }

    fn unpacked_block<T: Bin>(
        &self,
        block: MatrixRef<'_, T>,
        data: &[i16],
        matches_buf: &mut [u16],
        common_buf: &mut [u16],
        out: &mut [f64],
    ) {
        let b = block.rows();
        let mut best = vec![f64::NEG_INFINITY; b];
        let mut j = 0;
        while j < self.rows {
            let m = self.ref_chunk.min(self.rows - j);
            let (matches, common) = (&mut matches_buf[..b * m], &mut common_buf[..b * m]);
            matches.fill(0);
            common.fill(0);
            unpacked_chunk(block, 0, b, data, self.rows, j, m, matches, common);
            for qi in 0..b {
                best[qi] = best[qi].max(best_ratio(&matches[qi * m..(qi + 1) * m], &common[qi * m..(qi + 1) * m]));
            }
            j += m;
        }
        for qi in 0..b {
            out[qi] = finite_or_nan(best[qi]);
        }
    }
}

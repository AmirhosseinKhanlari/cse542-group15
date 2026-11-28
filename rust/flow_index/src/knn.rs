//! Exact, tie-inclusive kNN class votes over packed mismatch distances
//! (port of `pipeline/class_distance_knn.py`, `experiment/bitmap-knn` @ 09d1243).
//!
//! For a query with `V` valid (non-missing) features, the distance to a reference row is the number of
//! valid features whose bins differ; out-of-vocabulary query bins are valid and never match. For each
//! `(k, radius)` configuration: keep rows with distance `<= radius`, take the k-th smallest distance
//! (or the largest when fewer than `k` are eligible) and count **every** row at or below it per class,
//! including all boundary ties. Queries with no valid feature get zero votes.
//!
//! Two arms consume the same streamed tiles of the shared packed kernel
//! ([`crate::brute::packed_mismatch_tile`]); neither materializes a query-by-reference matrix:
//!
//! * [`Method::Histogram`]: exact per-query `(class, distance)` cell counts up to the largest radius.
//! * [`Method::Partition`]: at most `K` labeled records plus the omitted votes at the current boundary,
//!   maintained with native partial selection (`select_nth_unstable`) on a bounded candidate buffer.
//!
//! Both reuse one scan for every requested configuration and merge exactly across disjoint shards.

use std::time::Instant;

use crate::arrays::{resident_bytes, NamedArray};
use crate::brute::{pack_query_block, packed_mismatch_tile, words_for, Acc, BoundedBruteForce};
use crate::error::{err, Error, Result};
use crate::knn_wire::Frame;
use crate::matrix::{Bin, MatrixRef};
use crate::validate;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    Histogram,
    Partition,
}

impl Method {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "histogram" => Ok(Method::Histogram),
            "partition" => Ok(Method::Partition),
            _ => err(format!("unknown kNN method: {name} (histogram or partition)")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Method::Histogram => "histogram",
            Method::Partition => "partition",
        }
    }
}

/// Timings (nanoseconds) and serialized-reply accounting, as Python `RetrievalStats`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RetrievalStats {
    pub distance_ns: u64,
    pub aggregation_ns: u64,
    pub extraction_ns: u64,
    pub encode_ns: u64,
    pub decode_ns: u64,
    pub merge_ns: u64,
    pub wire_bytes: u64,
    pub messages: u64,
    pub largest_message_bytes: u64,
}

fn elapsed(start: Instant) -> u64 {
    start.elapsed().as_nanos() as u64
}

// ------------------------------------------------------------------------------------------- shards

/// A basic row slice `start..stop` with positive `step` (Python `slice(start, stop, step)` with
/// non-negative bounds; bounds past the reference are clamped as by `slice.indices`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shard {
    pub start: usize,
    pub stop: usize,
    pub step: usize,
}

impl Shard {
    pub fn new(start: usize, stop: usize, step: usize) -> Result<Self> {
        if step == 0 {
            return err("slice step cannot be zero");
        }
        Ok(Self { start, stop, step })
    }

    /// `(first row, row count, step)` after clamping to `rows`.
    fn resolve(&self, rows: usize) -> (usize, usize, usize) {
        let (a, b) = (self.start.min(rows), self.stop.min(rows));
        let n = if b > a { (b - a).div_ceil(self.step) } else { 0 };
        (a, n, self.step)
    }
}

fn positive(n: u64, name: &str) -> Result<u64> {
    if n == 0 || n > u32::MAX as u64 {
        return err(format!("{name} must be a positive uint32"));
    }
    Ok(n)
}

pub fn contiguous_shards(rows: usize, count: usize) -> Result<Vec<Shard>> {
    let count = positive(count as u64, "shards")? as usize;
    let (n, extra) = (rows / count, rows % count);
    let edges: Vec<usize> = (0..=count).map(|s| s * n + s.min(extra)).collect();
    edges.windows(2).map(|w| Shard::new(w[0], w[1], 1)).collect()
}

pub fn interleaved_shards(rows: usize, count: usize) -> Result<Vec<Shard>> {
    let count = positive(count as u64, "shards")? as usize;
    (0..count).map(|s| Shard::new(s, rows, count)).collect()
}

/// Python `_partition`: a once-only cover by basic slices with one common stride, in any arrival order.
fn validate_partition(shards: &[Shard], rows: usize) -> Result<()> {
    if shards.is_empty() {
        return err("expected a partition of basic slices");
    }
    let mut spans = Vec::new();
    let mut stride = None;
    for s in shards {
        let (a, n, step) = s.resolve(rows);
        if n == 0 {
            continue;
        }
        if stride.is_some_and(|x| x != step) {
            return err("shards must have a common positive stride");
        }
        stride = Some(step);
        spans.push((a % step, a / step, n));
    }
    spans.sort_unstable();
    let (mut lane, mut next, mut total) = (usize::MAX, 0usize, 0usize);
    for (l, start, n) in spans {
        if l != lane {
            lane = l;
            next = 0;
        }
        if start != next {
            return err("overlapping or missing shard rows");
        }
        next = start + n;
        total += n;
    }
    if total != rows {
        return err("incomplete shard coverage");
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------- labels

trait Label: Copy + Send + Sync + 'static {
    fn idx(self) -> usize;
}

macro_rules! label {
    ($($t:ty),*) => {$(
        impl Label for $t {
            #[inline(always)]
            fn idx(self) -> usize { self as usize }
        }
    )*};
}
label!(u8, u16, u32);

/// Reference labels in the narrowest unsigned type that holds every class ID.
#[derive(Debug, Clone)]
enum LabelStore {
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl LabelStore {
    fn bytes(&self) -> usize {
        match self {
            LabelStore::U8(v) => v.len(),
            LabelStore::U16(v) => v.len() * 2,
            LabelStore::U32(v) => v.len() * 4,
        }
    }

    fn get(&self, i: usize) -> u32 {
        match self {
            LabelStore::U8(v) => v[i] as u32,
            LabelStore::U16(v) => v[i] as u32,
            LabelStore::U32(v) => v[i],
        }
    }
}

/// Python `_labels`: one non-negative integer class per reference row; `classes` defaults to max + 1.
fn validate_labels(labels: &[i64], rows: usize, classes: Option<u64>) -> Result<(LabelStore, usize)> {
    if labels.len() != rows || labels.iter().any(|&y| y < 0) {
        return err("expected one non-negative integer class per reference row");
    }
    let needed = labels.iter().max().map_or(1, |&m| m as u128 + 1);
    let c = match classes {
        Some(c) => c as u128,
        None => needed,
    };
    if c == 0 || c > u32::MAX as u128 {
        return err("classes must be a positive uint32");
    }
    if needed > c {
        return err("label outside the shared class vocabulary");
    }
    let store = if c <= 1 << 8 {
        LabelStore::U8(labels.iter().map(|&y| y as u8).collect())
    } else if c <= 1 << 16 {
        LabelStore::U16(labels.iter().map(|&y| y as u16).collect())
    } else {
        LabelStore::U32(labels.iter().map(|&y| y as u32).collect())
    };
    Ok((store, c as usize))
}

// ------------------------------------------------------------------------------------------- top-k

#[inline(always)]
fn key(d: u32, y: u32) -> u64 {
    (d as u64) << 32 | y as u64
}

#[inline(always)]
fn dist(key: u64) -> u32 {
    (key >> 32) as u32
}

#[inline(always)]
fn class(key: u64) -> usize {
    key as u32 as usize
}

/// Sufficient summary of one query's nearest labeled rows (Python `TopK`): at most `k` records and the
/// votes of omitted rows **at** the current boundary. When full (`len == k`) it holds every row strictly
/// below `limit`; retained ties plus `overflow` are all rows at `limit`. Otherwise it holds every row
/// within `radius` and no overflow.
///
/// While streaming, candidates below the boundary are appended to a buffer of at most `k + max(k, 64)`
/// records; when it fills, `select_nth_unstable` keeps the `k` nearest and counts the discarded ties at
/// the new boundary. This amortizes one linear-time selection over at least `max(k, 64)` candidates, the
/// native counterpart of Python's per-tile `argpartition`. Which tied records survive is unspecified;
/// retained votes plus overflow are invariant.
#[derive(Debug, Clone)]
pub struct TopK {
    k: u32,
    radius: i64,
    keys: Vec<u64>,
    overflow: Vec<u64>,
    full: bool,
    limit: u32,
    extra: usize,
}

impl TopK {
    pub fn new(k: u32, radius: i64, classes: usize) -> Result<Self> {
        if k == 0 {
            return err("k must be a positive uint32");
        }
        if radius > u32::MAX as i64 {
            return err("radius too large");
        }
        Ok(Self { k, radius, keys: Vec::new(), overflow: vec![0; classes], full: false, limit: 0, extra: (k as usize).max(64) })
    }

    fn reset(&mut self) {
        self.keys.clear();
        self.overflow.fill(0);
        self.full = false;
        self.limit = 0;
    }

    /// Python `TopK(k, radius, distances, labels, overflow)`: full exactly when `k` records are present.
    pub fn from_parts(k: u32, radius: i64, d: &[u32], y: &[u32], overflow: Vec<u64>) -> Result<Self> {
        Self::from_keys(k, radius, d.iter().zip(y).map(|(&d, &y)| key(d, y)).collect(), overflow)
    }

    /// [`TopK::from_parts`] from packed `(distance << 32) | class` keys.
    pub(crate) fn from_keys(k: u32, radius: i64, keys: Vec<u64>, overflow: Vec<u64>) -> Result<Self> {
        let mut top = TopK::new(k, radius, overflow.len())?;
        if keys.len() > k as usize || keys.iter().any(|&x| class(x) >= overflow.len()) {
            return err("invalid neighbor records");
        }
        top.overflow = overflow;
        top.keys = keys;
        if top.keys.len() == k as usize {
            top.full = true;
            top.limit = top.keys.iter().map(|&x| dist(x)).max().unwrap_or(0);
        }
        Ok(top)
    }

    /// Buffer length that triggers a selection: `k` retained plus `extra` candidates.
    fn threshold(&self) -> usize {
        (self.k as usize).saturating_add(self.extra)
    }

    /// Test hook: select after `extra` (>= 1) buffered candidates instead of `max(k, 64)`; `1` selects on
    /// every excess candidate. Results never depend on it.
    #[doc(hidden)]
    pub fn with_extra(mut self, extra: usize) -> Self {
        self.extra = extra.max(1);
        self
    }

    #[inline(always)]
    pub fn push(&mut self, d: u32, y: u32) {
        if self.full {
            if d > self.limit {
                return;
            }
            if d == self.limit {
                self.overflow[y as usize] += 1;
                return;
            }
        } else if d as i64 > self.radius {
            return;
        }
        self.keys.push(key(d, y));
        if self.keys.len() >= self.threshold() {
            self.shrink();
        }
    }

    /// Keep the `k` nearest candidates (`len > k`); count the discarded ties at the new boundary.
    fn shrink(&mut self) {
        let k = self.k as usize;
        self.keys.select_nth_unstable(k - 1);
        let limit = dist(self.keys[k - 1]);
        if self.full && limit < self.limit {
            self.overflow.fill(0);
        }
        for &rest in &self.keys[k..] {
            if dist(rest) == limit {
                self.overflow[class(rest)] += 1;
            }
        }
        self.keys.truncate(k);
        self.full = true;
        self.limit = limit;
    }

    /// Restore the summary invariant after streaming.
    pub fn finalize(&mut self) {
        let k = self.k as usize;
        if self.keys.len() > k {
            self.shrink();
        } else if !self.full && self.keys.len() == k {
            self.full = true;
            self.limit = self.keys.iter().map(|&x| dist(x)).max().unwrap_or(0);
        }
    }

    /// Python `TopK.update`: add records, then restore the invariant.
    pub fn update(&mut self, d: &[u32], y: &[u32]) {
        for (&d, &y) in d.iter().zip(y) {
            self.push(d, y);
        }
        self.finalize();
    }

    /// Python `TopK.merge`: a full shard's omitted boundary votes count only if its boundary survives.
    pub fn merge(&mut self, other: &TopK) -> Result<()> {
        if (self.k, self.radius, self.overflow.len()) != (other.k, other.radius, other.overflow.len()) {
            return err("neighbor schemas differ");
        }
        for &x in &other.keys {
            self.push(dist(x), class(x) as u32);
        }
        self.finalize();
        if self.limit() == other.limit() {
            for (a, &b) in self.overflow.iter_mut().zip(&other.overflow) {
                *a += b;
            }
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Retained `(distance, class)` records, in unspecified order.
    pub fn records(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.keys.iter().map(|&x| (dist(x), class(x) as u32))
    }

    pub fn overflow(&self) -> &[u64] {
        &self.overflow
    }

    /// Python `TopK.limit`: the boundary when full, else the radius.
    pub fn limit(&self) -> i64 {
        if self.full {
            self.limit as i64
        } else {
            self.radius
        }
    }

    /// Python `TopK.counts` for any covered `(k, radius)`.
    pub fn counts(&self, k: u64, radius: i64) -> Result<Vec<i64>> {
        if k == 0 || k > self.k as u64 || radius > self.radius {
            return err("configuration not covered by this neighbor summary");
        }
        let mut out = vec![0i64; self.overflow.len()];
        if k == self.k as u64 && radius == self.radius {
            for (_, y) in self.records() {
                out[y as usize] += 1;
            }
            for (o, &v) in out.iter_mut().zip(&self.overflow) {
                *o += v as i64;
            }
            return Ok(out);
        }
        let mut t = radius.min(self.limit());
        if (k as usize) < self.keys.len() {
            let mut d: Vec<u32> = self.records().map(|(d, _)| d).collect();
            let (_, kth, _) = d.select_nth_unstable(k as usize - 1);
            t = t.min(*kth as i64);
        }
        for (d, y) in self.records() {
            if d as i64 <= t {
                out[y as usize] += 1;
            }
        }
        if t == self.limit() {
            for (o, &v) in out.iter_mut().zip(&self.overflow) {
                *o += v as i64;
            }
        }
        Ok(out)
    }

    /// Python `TopK._write_grid`: one sort of the retained records, then a sweep over the cutoffs.
    /// `write(a, class, votes)` receives every configuration's votes.
    fn write_grid(&mut self, configs: &[(u64, i64)], votes: &mut [i64], mut write: impl FnMut(usize, &[i64])) {
        let classes = self.overflow.len();
        votes.fill(0);
        if configs.len() == 1 {
            for (_, y) in self.records() {
                votes[y as usize] += 1;
            }
            for (o, &v) in votes.iter_mut().zip(&self.overflow) {
                *o += v as i64;
            }
            write(0, &votes[..classes]);
            return;
        }
        self.keys.sort_unstable();
        let mut cuts: Vec<(usize, usize)> = configs
            .iter()
            .enumerate()
            .map(|(a, &(k, r))| {
                let t = if (k as usize) <= self.keys.len() { r.min(dist(self.keys[k as usize - 1]) as i64) } else { r };
                (self.keys.partition_point(|&x| (dist(x) as i64) <= t), a)
            })
            .collect();
        cuts.sort_unstable();
        let mut prev = 0;
        for (stop, a) in cuts {
            if stop > prev {
                for &x in &self.keys[prev..stop] {
                    votes[class(x)] += 1;
                }
                if stop == self.keys.len() {
                    for (o, &v) in votes.iter_mut().zip(&self.overflow) {
                        *o += v as i64;
                    }
                }
                prev = stop;
            }
            write(a, &votes[..classes]);
        }
    }
}

// --------------------------------------------------------------------------------------- histograms

/// Python `_write_grid` / `knn_counts` for one query's `classes x width` cells: per-class prefix sums,
/// then the first distance whose total reaches `k`, capped at the radius.
fn hist_grid<C: Copy + Into<u64>>(
    cells: &[C],
    classes: usize,
    width: usize,
    configs: &[(u64, i64)],
    prefix: &mut Vec<u64>,
    mut write: impl FnMut(usize, usize, i64),
) {
    prefix.clear();
    prefix.resize(classes * width + width, 0);
    let (cum, ranks) = prefix.split_at_mut(classes * width);
    for c in 0..classes {
        let mut run = 0u64;
        for d in 0..width {
            run += cells[c * width + d].into();
            cum[c * width + d] = run;
            ranks[d] += run;
        }
    }
    for (a, &(k, r)) in configs.iter().enumerate() {
        if r < 0 {
            continue; // zeros
        }
        let first = ranks.partition_point(|&x| x < k);
        let t = (r as usize).min(first);
        for c in 0..classes {
            write(a, c, cum[c * width + t] as i64);
        }
    }
}

/// Explicit per-query `(class, distance)` counts (Python `ClassDistanceHistogram`); `counts` is
/// `queries x classes x (max_distance + 1)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Histogram {
    pub queries: usize,
    pub classes: usize,
    pub max_distance: usize,
    pub features: usize,
    pub counts: Vec<u64>,
}

impl Histogram {
    pub fn empty(queries: usize, classes: usize, max_distance: usize, features: usize) -> Self {
        Self { queries, classes, max_distance, features, counts: vec![0; queries * classes * (max_distance + 1)] }
    }

    fn check_configs(&self, configs: &[(i64, i64)]) -> Result<Vec<(u64, i64)>> {
        configs
            .iter()
            .map(|&(k, r)| {
                let k = positive(k.max(0) as u64, "k")?;
                let r = r.min(self.features as i64);
                if r > self.max_distance as i64 {
                    return err("requested radius not covered by this histogram");
                }
                Ok((k, r))
            })
            .collect()
    }

    /// Python `knn_counts(k, radius)`: `queries x classes` votes.
    pub fn knn_counts(&self, k: i64, radius: i64) -> Result<Vec<i64>> {
        Ok(self.votes(&[(k, radius)])?.data)
    }

    /// Votes for every configuration from one histogram (`[configuration, query, class]`).
    pub fn votes(&self, configs: &[(i64, i64)]) -> Result<Votes> {
        let cfg = self.check_configs(configs)?;
        let width = self.max_distance + 1;
        let mut out = Votes::zeros(cfg.len(), self.queries, self.classes);
        let mut prefix = Vec::new();
        for q in 0..self.queries {
            let cells = &self.counts[q * self.classes * width..(q + 1) * self.classes * width];
            hist_grid(cells, self.classes, width, &cfg, &mut prefix, |a, c, v| *out.at(a, q, c) = v);
        }
        Ok(out)
    }

    /// Exact merge of a disjoint shard's histogram (Python `add`).
    pub fn add(&mut self, other: &Histogram) -> Result<()> {
        if (self.queries, self.classes, self.max_distance, self.features)
            != (other.queries, other.classes, other.max_distance, other.features)
        {
            return err("histogram schemas differ");
        }
        let expected = self.max_distance.checked_add(1)
            .and_then(|width| width.checked_mul(self.classes))
            .and_then(|cells| cells.checked_mul(self.queries));
        if expected != Some(self.counts.len()) || expected != Some(other.counts.len()) {
            return err("histogram storage does not match dimensions");
        }
        if self.counts.iter().zip(&other.counts).any(|(&a, &b)| a.checked_add(b).is_none()) {
            return err("histogram count overflow");
        }
        for (a, &b) in self.counts.iter_mut().zip(&other.counts) {
            *a += b;
        }
        Ok(())
    }
}

pub fn merge_histograms(histograms: impl IntoIterator<Item = Histogram>) -> Result<Histogram> {
    let mut it = histograms.into_iter();
    let mut out = it.next().ok_or_else(|| Error("no histograms to merge".into()))?;
    for local in it {
        out.add(&local)?;
    }
    Ok(out)
}

/// `[configuration, query, class]` int64 votes, as Python `retrieve_many` returns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Votes {
    pub configs: usize,
    pub queries: usize,
    pub classes: usize,
    pub data: Vec<i64>,
}

impl Votes {
    fn zeros(configs: usize, queries: usize, classes: usize) -> Self {
        Self { configs, queries, classes, data: vec![0; configs * queries * classes] }
    }

    #[inline]
    pub fn at(&mut self, config: usize, query: usize, class: usize) -> &mut i64 {
        &mut self.data[(config * self.queries + query) * self.classes + class]
    }
}

// --------------------------------------------------------------------------------------- the index

/// Reusable per-call buffers. Everything here is bounded by the query block, reference tile, `K`,
/// classes and radius; nothing grows with the reference or the query batch.
#[derive(Debug, Default, Clone)]
struct Scratch {
    qbuf: Vec<u64>,
    tile8: Vec<u8>,
    tile16: Vec<u16>,
    gather: Vec<u64>,
    gather_labels: Vec<u32>,
    valid: Vec<usize>,
    hist: Vec<u32>,
    tops: Vec<TopK>,
    prefix: Vec<u64>,
    votes: Vec<i64>,
}

impl Scratch {
    fn bytes(&self) -> usize {
        self.qbuf.capacity() * 8
            + self.tile8.capacity()
            + self.tile16.capacity() * 2
            + self.gather.capacity() * 8
            + self.gather_labels.capacity() * 4
            + self.valid.capacity() * 8
            + self.hist.capacity() * 4
            + self.tops.iter().map(|t| t.keys.capacity() * 8 + t.overflow.capacity() * 8).sum::<usize>()
            + self.prefix.capacity() * 8
            + self.votes.capacity() * 8
    }
}

/// Packed, complete reference plus aligned labels (Python `PackedMismatchScanner` with labels validated
/// once at construction instead of on every call).
#[derive(Debug, Clone)]
pub struct KnnIndex {
    scanner: BoundedBruteForce,
    labels: LabelStore,
    classes: usize,
    scratch: Scratch,
    selection_extra: Option<usize>,
}

impl KnnIndex {
    /// `classes = None` takes `max(label) + 1`, as Python. Python's defaults are
    /// `query_block=32, ref_chunk=2048, build_chunk=4096`.
    #[allow(clippy::too_many_arguments)]
    pub fn new<T: Bin>(
        reference: MatrixRef<'_, T>,
        bin_counts: &[i64],
        labels: &[i64],
        classes: Option<u64>,
        query_block: usize,
        ref_chunk: usize,
        build_chunk: usize,
    ) -> Result<Self> {
        let scanner = BoundedBruteForce::new(reference, bin_counts, query_block, ref_chunk, build_chunk)?;
        if !scanner.packed() {
            return err("packed comparison requires complete references and at most 15 bins per feature");
        }
        let (labels, classes) = validate_labels(labels, scanner.rows(), classes)?;
        Ok(Self { scanner, labels, classes, scratch: Scratch::default(), selection_extra: None })
    }

    /// Reopen the original 4-bit packed-row layout built by the bounded streaming E-A1 path.
    /// Labels are persisted as u8; the certified E-A1 workload uses one class.
    pub(crate) fn from_packed_parts(
        counts: Vec<u32>, rows: usize, data: Vec<u64>, labels: Vec<u8>, classes: usize,
        query_block: usize, ref_chunk: usize,
    ) -> Result<Self> {
        if classes == 0 || classes > 256 || labels.len() != rows
            || labels.iter().any(|&label| label as usize >= classes)
        {
            return err("invalid labels or class count in streamed packed index");
        }
        let scanner = BoundedBruteForce::from_packed_parts(counts, rows, data, query_block, ref_chunk)?;
        Ok(Self { scanner, labels: LabelStore::U8(labels), classes, scratch: Scratch::default(), selection_extra: None })
    }

    /// Test hook for [`TopK::with_extra`] on every partition summary this index creates.
    #[doc(hidden)]
    pub fn set_selection_extra(&mut self, extra: Option<usize>) {
        self.selection_extra = extra;
        self.scratch.tops.clear();
    }

    pub fn rows(&self) -> usize {
        self.scanner.rows()
    }

    pub fn classes(&self) -> usize {
        self.classes
    }

    pub fn features(&self) -> usize {
        self.scanner.bin_counts().len()
    }

    /// The packed reference layout (identical to `BoundedBruteForce::arrays()`).
    pub fn arrays(&self) -> Vec<NamedArray<'_>> {
        self.scanner.arrays()
    }

    /// Bytes of the stored labels (narrowest unsigned type for the class vocabulary).
    pub fn label_bytes(&self) -> usize {
        self.labels.bytes()
    }

    /// Logical persistent bytes: packed reference arrays plus labels.
    pub fn persistent_bytes(&self) -> usize {
        resident_bytes(&self.arrays()) + self.label_bytes()
    }

    /// Capacity of the reusable retrieval buffers after the calls so far (all query-side scratch the
    /// index retains between calls; per-call decode buffers in sharded runs are not included).
    pub fn scratch_bytes(&self) -> usize {
        self.scratch.bytes()
    }

    fn configs(&self, configs: &[(i64, i64)]) -> Result<Vec<(u64, i64)>> {
        let width = self.features() as i64;
        let cfg: Vec<(u64, i64)> = configs
            .iter()
            .map(|&(k, r)| Ok((positive(k.max(0) as u64, "k")?, r.min(width).max(-1))))
            .collect::<Result<_>>()?;
        if cfg.is_empty() {
            return err("expected a retrieval method and at least one configuration");
        }
        Ok(cfg)
    }

    /// One scan per query block for every configuration; `shards = None` scans directly, otherwise the
    /// shards are scanned in the given (arrival) order, each local summary is serialized with
    /// [`Frame`], decoded and merged, as Python's serial simulator does. Returns
    /// `[configuration, query, class]` votes.
    pub fn retrieve_many<T: Bin>(
        &mut self,
        queries: MatrixRef<'_, T>,
        configs: &[(i64, i64)],
        method: Method,
        shards: Option<&[Shard]>,
        stats: &mut RetrievalStats,
    ) -> Result<Votes> {
        let cfg = self.configs(configs)?;
        if let Some(parts) = shards {
            validate_partition(parts, self.rows())?;
        }
        validate::query_matrix(queries, self.features())?;
        let k = cfg.iter().map(|c| c.0).max().expect("nonempty") as u32;
        let r = cfg.iter().map(|c| c.1).max().expect("nonempty");
        let mut out = Votes::zeros(cfg.len(), queries.rows(), self.classes);
        if r < 0 {
            return Ok(out);
        }
        let full = [Shard { start: 0, stop: self.rows(), step: 1 }];
        let qb = self.scanner.query_block();
        let mut i = 0;
        while i < queries.rows() {
            let block = queries.slice_rows(i, i + qb);
            match shards {
                None => {
                    self.scan(block, &full[0], method, k, r, stats);
                    let start = Instant::now();
                    self.extract_local(&cfg, method, r, block.rows(), i, &mut out);
                    stats.extraction_ns += elapsed(start);
                }
                Some(parts) => self.reduce(block, parts, &cfg, method, k, r, i, &mut out, stats)?,
            }
            i += block.rows();
        }
        Ok(out)
    }

    /// Explicit histogram materialization (Python `build_histogram`); `max_distance = None` covers every
    /// distance. The returned `queries x classes x (limit + 1)` array is output, not bounded scratch.
    pub fn histogram<T: Bin>(&mut self, queries: MatrixRef<'_, T>, max_distance: Option<i64>) -> Result<Histogram> {
        let full = [Shard { start: 0, stop: self.rows(), step: 1 }];
        self.histogram_of(queries, max_distance, &full[0])
    }

    /// Finalized partition summaries for one physical index, one per query in order.
    ///
    /// This is the local TOP1 producer used by the distributed worker. It uses the same
    /// [`Method::Partition`] scan and selection as [`KnnIndex::retrieve_many`], but returns the
    /// reusable `TopK` summary instead of reducing it to votes. `radius` is clamped to the feature
    /// width; callers that only have negative radii should request radius zero and discard votes.
    pub fn partition_summaries<T: Bin>(&mut self, queries: MatrixRef<'_, T>, k: u32, radius: i64) -> Result<Vec<TopK>> {
        if k == 0 {
            return err("partition summary k must be positive");
        }
        if radius < 0 {
            return err("partition summary radius must be non-negative");
        }
        validate::query_matrix(queries, self.features())?;
        let r = radius.min(self.features() as i64);
        let full = [Shard { start: 0, stop: self.rows(), step: 1 }];
        let mut out = Vec::with_capacity(queries.rows());
        let qb = self.scanner.query_block();
        let mut stats = RetrievalStats::default();
        let mut i = 0;
        while i < queries.rows() {
            let block = queries.slice_rows(i, i + qb);
            self.scan(block, &full[0], Method::Partition, k, r, &mut stats);
            out.extend(self.scratch.tops[..block.rows()].iter().cloned());
            i += block.rows();
        }
        Ok(out)
    }

    /// Python `build_shard_histograms`: one local histogram per shard, in the given order.
    pub fn shard_histograms<T: Bin>(
        &mut self,
        queries: MatrixRef<'_, T>,
        shards: &[Shard],
        max_distance: Option<i64>,
    ) -> Result<Vec<Histogram>> {
        validate_partition(shards, self.rows())?;
        shards.iter().map(|s| self.histogram_of(queries, max_distance, s)).collect()
    }

    fn histogram_of<T: Bin>(&mut self, queries: MatrixRef<'_, T>, max_distance: Option<i64>, shard: &Shard) -> Result<Histogram> {
        validate::query_matrix(queries, self.features())?;
        let features = self.features();
        let limit = max_distance.map_or(features as i64, |m| m.min(features as i64));
        if limit < 0 {
            return err("negative histogram limit");
        }
        let limit = limit as usize;
        let mut hist = Histogram::empty(queries.rows(), self.classes, limit, features);
        let cells = self.classes * (limit + 1);
        let mut stats = RetrievalStats::default();
        let qb = self.scanner.query_block();
        let mut i = 0;
        while i < queries.rows() {
            let block = queries.slice_rows(i, i + qb);
            self.scan(block, shard, Method::Histogram, 1, limit as i64, &mut stats);
            for (dst, &src) in hist.counts[i * cells..(i + block.rows()) * cells].iter_mut().zip(&self.scratch.hist) {
                *dst = src as u64;
            }
            i += block.rows();
        }
        Ok(hist)
    }

    /// Scan one query block against one shard into `scratch.hist` or `scratch.tops`.
    fn scan<T: Bin>(&mut self, block: MatrixRef<'_, T>, shard: &Shard, method: Method, k: u32, r: i64, stats: &mut RetrievalStats) {
        let (b, features) = (block.rows(), self.features());
        let cells = self.classes * (r as usize + 1);
        let s = &mut self.scratch;
        s.valid.clear();
        s.valid.extend((0..b).map(|q| block.row(q).iter().filter(|v| v.get() >= 0).count()));
        match method {
            Method::Histogram => {
                s.hist.clear();
                s.hist.resize(b * cells, 0);
            }
            Method::Partition => {
                let classes = self.classes;
                if s.tops.first().is_some_and(|t| (t.k, t.radius, t.overflow.len()) != (k, r, classes)) {
                    s.tops.clear();
                }
                while s.tops.len() < b {
                    let top = TopK::new(k, r, classes).expect("validated");
                    s.tops.push(match self.selection_extra {
                        Some(extra) => top.with_extra(extra),
                        None => top,
                    });
                }
                s.tops[..b].iter_mut().for_each(TopK::reset);
            }
        }
        if features <= u8::MAX as usize {
            let mut tile = std::mem::take(&mut self.scratch.tile8);
            self.scan_tiles(block, shard, method, r, &mut tile, stats);
            self.scratch.tile8 = tile;
        } else {
            let mut tile = std::mem::take(&mut self.scratch.tile16);
            self.scan_tiles(block, shard, method, r, &mut tile, stats);
            self.scratch.tile16 = tile;
        }
        if method == Method::Partition {
            self.scratch.tops[..b].iter_mut().for_each(TopK::finalize);
        }
    }

    fn scan_tiles<T: Bin, A: Acc>(
        &mut self,
        block: MatrixRef<'_, T>,
        shard: &Shard,
        method: Method,
        r: i64,
        tile: &mut Vec<A>,
        stats: &mut RetrievalStats,
    ) {
        let rows = self.scanner.rows();
        let (start, n, step) = shard.resolve(rows);
        if n == 0 {
            return;
        }
        let b = block.rows();
        let counts = self.scanner.bin_counts();
        let features = counts.len();
        let words = words_for(features);
        let chunk = self.scanner.ref_chunk();
        let data = self.scanner.packed_data().expect("packed");
        let s = &mut self.scratch;
        s.qbuf.resize(words * b, 0);
        let packing = Instant::now();
        pack_query_block(block, counts, &mut s.qbuf);
        stats.distance_ns += elapsed(packing);
        tile.resize(b * chunk.min(n), A::default());
        let mut j = 0;
        while j < n {
            let m = chunk.min(n - j);
            let started = Instant::now();
            if step == 1 {
                packed_mismatch_tile(&s.qbuf, b, words, data, rows, start + j, m, tile);
            } else {
                // Strided shard: gather this tile's columns so the kernel still streams contiguous words.
                s.gather.resize(words * m, 0);
                for w in 0..words {
                    for t in 0..m {
                        s.gather[w * m + t] = data[w * rows + start + (j + t) * step];
                    }
                }
                packed_mismatch_tile(&s.qbuf, b, words, &s.gather, m, 0, m, tile);
            }
            stats.distance_ns += elapsed(started);
            let started = Instant::now();
            if step == 1 {
                let range = start + j..start + j + m;
                match &self.labels {
                    LabelStore::U8(y) => consume(tile, &y[range], m, features, method, r, self.classes, s),
                    LabelStore::U16(y) => consume(tile, &y[range], m, features, method, r, self.classes, s),
                    LabelStore::U32(y) => consume(tile, &y[range], m, features, method, r, self.classes, s),
                }
            } else {
                let mut labels = std::mem::take(&mut s.gather_labels);
                labels.clear();
                labels.extend((0..m).map(|t| self.labels.get(start + (j + t) * step)));
                consume(tile, &labels, m, features, method, r, self.classes, s);
                s.gather_labels = labels;
            }
            stats.aggregation_ns += elapsed(started);
            j += m;
        }
    }

    /// Votes from the local summary in scratch for queries `i..i+b`.
    fn extract_local(&mut self, cfg: &[(u64, i64)], method: Method, r: i64, b: usize, i: usize, out: &mut Votes) {
        let classes = self.classes;
        let s = &mut self.scratch;
        match method {
            Method::Histogram => {
                let width = r as usize + 1;
                for qi in 0..b {
                    let cells = &s.hist[qi * classes * width..(qi + 1) * classes * width];
                    hist_grid(cells, classes, width, cfg, &mut s.prefix, |a, c, v| *out.at(a, i + qi, c) = v);
                }
            }
            Method::Partition => {
                s.votes.resize(classes, 0);
                for qi in 0..b {
                    s.tops[qi].write_grid(cfg, &mut s.votes, |a, v| {
                        for (c, &x) in v.iter().enumerate() {
                            *out.at(a, i + qi, c) = x;
                        }
                    });
                }
            }
        }
    }

    /// Python `_reduce_shards` for one query block: scan, encode, decode and merge each shard in order.
    #[allow(clippy::too_many_arguments)]
    fn reduce<T: Bin>(
        &mut self,
        block: MatrixRef<'_, T>,
        shards: &[Shard],
        cfg: &[(u64, i64)],
        method: Method,
        k: u32,
        r: i64,
        i: usize,
        out: &mut Votes,
        stats: &mut RetrievalStats,
    ) -> Result<()> {
        let b = block.rows();
        let classes = self.classes;
        let mut total_hist: Option<Vec<u64>> = None;
        let mut total_tops: Option<Vec<TopK>> = None;
        for shard in shards {
            self.scan(block, shard, method, k, r, stats);
            let (_, n, _) = shard.resolve(self.rows());
            let frame = Frame {
                queries: b as u32,
                classes: classes as u32,
                rows: n as u32,
                k: if method == Method::Histogram { 0 } else { k },
                radius: r as i32,
            };
            let started = Instant::now();
            let packet = match method {
                Method::Histogram => frame.pack_hist(&self.scratch.hist)?,
                Method::Partition => frame.pack_top(&self.scratch.tops[..b])?,
            };
            stats.encode_ns += elapsed(started);
            stats.wire_bytes += packet.len() as u64;
            stats.largest_message_bytes = stats.largest_message_bytes.max(packet.len() as u64);
            stats.messages += 1;
            let started = Instant::now();
            match method {
                Method::Histogram => {
                    let incoming = frame.unpack_hist(&packet)?;
                    stats.decode_ns += elapsed(started);
                    let started = Instant::now();
                    match &mut total_hist {
                        None => total_hist = Some(incoming),
                        Some(t) => t.iter_mut().zip(&incoming).for_each(|(a, &x)| *a += x),
                    }
                    stats.merge_ns += elapsed(started);
                }
                Method::Partition => {
                    let incoming = frame.unpack_top(&packet)?;
                    stats.decode_ns += elapsed(started);
                    let started = Instant::now();
                    match &mut total_tops {
                        None => total_tops = Some(incoming),
                        Some(t) => {
                            for (dest, src) in t.iter_mut().zip(&incoming) {
                                dest.merge(src)?;
                            }
                        }
                    }
                    stats.merge_ns += elapsed(started);
                }
            }
        }
        let started = Instant::now();
        let s = &mut self.scratch;
        if let Some(total) = total_hist {
            let width = r as usize + 1;
            for qi in 0..b {
                let cells = &total[qi * classes * width..(qi + 1) * classes * width];
                hist_grid(cells, classes, width, cfg, &mut s.prefix, |a, c, v| *out.at(a, i + qi, c) = v);
            }
        }
        if let Some(mut total) = total_tops {
            s.votes.resize(classes, 0);
            for (qi, top) in total.iter_mut().enumerate() {
                top.write_grid(cfg, &mut s.votes, |a, v| {
                    for (c, &x) in v.iter().enumerate() {
                        *out.at(a, i + qi, c) = x;
                    }
                });
            }
        }
        stats.extraction_ns += elapsed(started);
        Ok(())
    }
}

/// Consume one `b x m` raw-mismatch tile: distance = raw mismatches minus the query's missing features
/// (missing query nibbles always differ). Queries with no valid feature contribute nothing.
#[allow(clippy::too_many_arguments)]
#[inline]
fn consume<A: Acc, L: Label>(
    tile: &[A],
    labels: &[L],
    m: usize,
    features: usize,
    method: Method,
    r: i64,
    classes: usize,
    s: &mut Scratch,
) {
    let width = r as usize + 1;
    for (qi, &v) in s.valid.iter().enumerate() {
        if v == 0 {
            continue;
        }
        let miss = features - v;
        let row = &tile[qi * m..(qi + 1) * m];
        match method {
            Method::Histogram => {
                let h = &mut s.hist[qi * classes * width..(qi + 1) * classes * width];
                if r as usize >= v {
                    for (&a, &y) in row.iter().zip(labels) {
                        h[y.idx() * width + (a.wide() as usize - miss)] += 1;
                    }
                } else {
                    for (&a, &y) in row.iter().zip(labels) {
                        let d = a.wide() as usize - miss;
                        if d < width {
                            h[y.idx() * width + d] += 1;
                        }
                    }
                }
            }
            Method::Partition => {
                let top = &mut s.tops[qi];
                for (&a, &y) in row.iter().zip(labels) {
                    top.push((a.wide() as usize - miss) as u32, y.idx() as u32);
                }
            }
        }
    }
}

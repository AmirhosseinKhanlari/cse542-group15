//! Little-endian in-process wire format for one reference shard and one ordered query block
//! (port of `pipeline/knn_wire.py`, `experiment/bitmap-knn` @ 09d1243).
//!
//! Histogram frames are byte-identical to Python. Top-K frames have identical lengths and decode to the
//! same vote counts; which tied records a selection retains, and their order, may differ between
//! implementations (Python's `argpartition` makes no promise either), so their bytes may differ.
//!
//! Fixed-width fields are written and read in bulk with the width chosen once per run of values.

use crate::error::{err, Error, Result};
use crate::knn::TopK;

pub const HEADER_SIZE: usize = 24;

/// Smallest of 1, 2, 4 or 8 bytes that encodes `maximum` (Python `uint_for(...).itemsize`).
pub fn uint_for(maximum: i128) -> Result<usize> {
    for size in [1usize, 2, 4, 8] {
        if maximum < 1i128 << (size * 8) {
            return Ok(size);
        }
    }
    err("wire field too large")
}

#[inline]
fn put(buf: &mut Vec<u8>, value: u64, size: usize) {
    buf.extend_from_slice(&value.to_le_bytes()[..size]);
}

/// Append every value of `values` as `size`-byte little-endian integers.
#[inline]
fn put_all(buf: &mut Vec<u8>, values: impl Iterator<Item = u64>, size: usize) {
    match size {
        1 => buf.extend(values.map(|v| v as u8)),
        2 => values.for_each(|v| buf.extend_from_slice(&(v as u16).to_le_bytes())),
        4 => values.for_each(|v| buf.extend_from_slice(&(v as u32).to_le_bytes())),
        _ => values.for_each(|v| buf.extend_from_slice(&v.to_le_bytes())),
    }
}

fn get(packet: &[u8], pos: usize, size: usize, what: &str) -> Result<u64> {
    let bytes = packet.get(pos..pos + size).ok_or_else(|| Error(format!("truncated {what}")))?;
    let mut word = [0u8; 8];
    word[..size].copy_from_slice(bytes);
    Ok(u64::from_le_bytes(word))
}

/// `n` consecutive `size`-byte values starting at `pos`, bounds-checked once.
fn get_all<'a>(packet: &'a [u8], pos: usize, n: usize, size: usize, what: &str) -> Result<impl Iterator<Item = u64> + 'a> {
    let bytes = packet.get(pos..pos + n * size).ok_or_else(|| Error(format!("truncated {what}")))?;
    Ok(bytes.chunks_exact(size).map(move |c| match size {
        1 => c[0] as u64,
        2 => u16::from_le_bytes([c[0], c[1]]) as u64,
        4 => u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u64,
        _ => u64::from_le_bytes(c.try_into().expect("8 bytes")),
    }))
}

/// One shard reply's schema. `k == 0` marks a histogram frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Frame {
    pub queries: u32,
    pub classes: u32,
    pub rows: u32,
    pub k: u32,
    pub radius: i32,
}

impl Frame {
    /// `<4sIIIIi`: format/version, queries, classes, local rows, `k` (0 for histograms), radius.
    pub fn header(&self) -> [u8; HEADER_SIZE] {
        let mut h = [0u8; HEADER_SIZE];
        h[..4].copy_from_slice(if self.k != 0 { b"TOP1" } else { b"HST1" });
        h[4..8].copy_from_slice(&self.queries.to_le_bytes());
        h[8..12].copy_from_slice(&self.classes.to_le_bytes());
        h[12..16].copy_from_slice(&self.rows.to_le_bytes());
        h[16..20].copy_from_slice(&self.k.to_le_bytes());
        h[20..24].copy_from_slice(&self.radius.to_le_bytes());
        h
    }

    fn check(&self, packet: &[u8]) -> Result<()> {
        if packet.get(..HEADER_SIZE) != Some(&self.header()[..]) {
            return err("unexpected shard summary header");
        }
        Ok(())
    }

    fn cells(&self) -> usize {
        self.classes as usize * (self.radius.max(0) as usize + 1)
    }

    /// Per query: a dense/sparse tag, then all cells or the occupied cell IDs and their counts.
    /// `counts` is `queries x classes x (radius + 1)`, class-major per query.
    pub fn pack_hist(&self, counts: &[u32]) -> Result<Vec<u8>> {
        let cells = self.cells();
        if counts.len() != self.queries as usize * cells {
            return err("histogram shape does not match its frame");
        }
        let count = uint_for(self.rows as i128)?;
        let cell = uint_for(cells as i128 - 1)?;
        let length = uint_for(cells as i128)?;
        let mut buf = Vec::with_capacity(HEADER_SIZE + self.queries as usize * (1 + cells * count));
        buf.extend_from_slice(&self.header());
        for row in counts.chunks_exact(cells.max(1)) {
            let nnz = row.iter().filter(|&&c| c != 0).count();
            let sparse = length + nnz * (cell + count) < cells * count;
            buf.push(sparse as u8);
            if sparse {
                put(&mut buf, nnz as u64, length);
                let occupied = row.iter().enumerate().filter(|(_, &c)| c != 0);
                put_all(&mut buf, occupied.clone().map(|(i, _)| i as u64), cell);
                put_all(&mut buf, occupied.map(|(_, &c)| c as u64), count);
            } else {
                put_all(&mut buf, row.iter().map(|&c| c as u64), count);
            }
        }
        Ok(buf)
    }

    pub fn unpack_hist(&self, packet: &[u8]) -> Result<Vec<u64>> {
        self.check(packet)?;
        let cells = self.cells();
        let count = uint_for(self.rows as i128)?;
        let cell = uint_for(cells as i128 - 1)?;
        let length = uint_for(cells as i128)?;
        let mut out = vec![0u64; self.queries as usize * cells];
        let mut pos = HEADER_SIZE;
        for row in out.chunks_exact_mut(cells.max(1)) {
            match packet.get(pos) {
                Some(0) => {
                    for (slot, v) in row.iter_mut().zip(get_all(packet, pos + 1, cells, count, "dense histogram")?) {
                        *slot = v;
                    }
                    pos += 1 + cells * count;
                }
                Some(1) => {
                    let n = get(packet, pos + 1, length, "sparse histogram length")? as usize;
                    pos += 1 + length;
                    let ids = get_all(packet, pos, n, cell, "sparse histogram offsets")?;
                    let values = get_all(packet, pos + n * cell, n, count, "sparse histogram counts")?;
                    let mut previous: Option<u64> = None;
                    for (id, v) in ids.zip(values) {
                        if id >= cells as u64 || previous.is_some_and(|p| id <= p) {
                            return err("bad sparse histogram offsets");
                        }
                        previous = Some(id);
                        row[id as usize] = v;
                    }
                    pos += n * (cell + count);
                }
                _ => return err("invalid histogram encoding"),
            }
            if row.iter().sum::<u64>() > self.rows as u64 {
                return err("histogram exceeds shard population");
            }
        }
        if pos != packet.len() {
            return err("invalid histogram frame length");
        }
        Ok(out)
    }

    /// Per query: the retained-record count, then either raw `(distance, class)` symbols with optional
    /// boundary overflow counts, or (tag 2) the strict records, the cutoff and total boundary votes.
    pub fn pack_top(&self, summaries: &[TopK]) -> Result<Vec<u8>> {
        let classes = self.classes as u64;
        let length = uint_for(self.k.min(self.rows) as i128)?;
        let symbol = uint_for(((self.radius as i128 + 1) * classes as i128 - 1).max(0))?;
        let count = uint_for(self.rows as i128)?;
        let boundary = uint_for(self.radius as i128)?;
        let records: usize = summaries.iter().map(TopK::len).sum();
        let mut buf = Vec::with_capacity(
            HEADER_SIZE + summaries.len() * (length * 2 + 1 + boundary + self.classes as usize * count) + records * symbol,
        );
        buf.extend_from_slice(&self.header());
        let mut tied_votes = vec![0u64; self.classes as usize];
        for top in summaries {
            let n = top.len();
            put(&mut buf, n as u64, length);
            let limit = top.limit();
            let mut tag = 0;
            if n == self.k as usize {
                tag = top.overflow().iter().any(|&c| c != 0) as usize;
                let tied = top.records().filter(|&(d, _)| d as i64 == limit).count();
                let strict = n - tied;
                let grouped = length + boundary + strict * symbol + self.classes as usize * count;
                if grouped < n * symbol + tag * self.classes as usize * count {
                    tag = 2;
                }
                buf.push(tag as u8);
                if tag == 2 {
                    put(&mut buf, strict as u64, length);
                    put(&mut buf, limit as u64, boundary);
                }
            }
            if tag == 2 {
                tied_votes.copy_from_slice(top.overflow());
                for (d, y) in top.records() {
                    if d as i64 == limit {
                        tied_votes[y as usize] += 1;
                    }
                }
                let strict = top.records().filter(|&(d, _)| d as i64 != limit);
                put_all(&mut buf, strict.map(|(d, y)| d as u64 * classes + y as u64), symbol);
                put_all(&mut buf, tied_votes.iter().copied(), count);
            } else {
                put_all(&mut buf, top.records().map(|(d, y)| d as u64 * classes + y as u64), symbol);
                if tag == 1 {
                    put_all(&mut buf, top.overflow().iter().copied(), count);
                }
            }
        }
        Ok(buf)
    }

    pub fn unpack_top(&self, packet: &[u8]) -> Result<Vec<TopK>> {
        self.check(packet)?;
        let classes = self.classes as u64;
        let mut pos = HEADER_SIZE;
        let capacity = self.k.min(self.rows) as usize;
        let length = uint_for(capacity as i128)?;
        let max_symbol = (self.radius as i128 + 1) * classes as i128 - 1;
        let symbol = uint_for(max_symbol.max(0))?;
        let count = uint_for(self.rows as i128)?;
        let width = uint_for(self.radius as i128)?;
        let mut result = Vec::with_capacity(self.queries as usize);
        for _ in 0..self.queries {
            if pos + length > packet.len() {
                return err("missing record count");
            }
            let n = get(packet, pos, length, "record count")? as usize;
            pos += length;
            if n > capacity {
                return err("too many retained records");
            }
            let (mut tag, mut records, mut t) = (0u8, n, 0u64);
            if n == self.k as usize {
                match packet.get(pos) {
                    Some(&v) if v <= 2 => tag = v,
                    _ => return err("invalid boundary tag"),
                }
                pos += 1;
                if tag == 2 {
                    records = get(packet, pos, length, "grouped record count")? as usize;
                    pos += length;
                    t = get(packet, pos, width, "grouped cutoff")?;
                    pos += width;
                    if records >= n || t as i128 > self.radius as i128 {
                        return err("invalid grouped boundary");
                    }
                }
            }
            let mut keys = Vec::with_capacity(n);
            let mut max_d = None::<u64>;
            for token in get_all(packet, pos, records, symbol, "neighbor records")? {
                if token as i128 > max_symbol {
                    return err("record outside requested radius");
                }
                let (d, y) = (token / classes, token % classes);
                max_d = Some(max_d.map_or(d, |m| m.max(d)));
                keys.push(d << 32 | y);
            }
            pos += symbol * records;
            let mut overflow = vec![0u64; self.classes as usize];
            if tag != 0 {
                for (slot, v) in overflow.iter_mut().zip(get_all(packet, pos, self.classes as usize, count, "boundary counts")?) {
                    *slot = v;
                }
                pos += count * self.classes as usize;
                let total: u64 = overflow.iter().sum();
                if records as u64 + total > self.rows as u64 {
                    return err("boundary counts exceed shard population");
                }
                if tag == 2 {
                    // Reconstitute k representatives; never expand the possibly huge tied set.
                    let need = (n - records) as u64;
                    if total < need || max_d.is_some_and(|d| d >= t) {
                        return err("inconsistent grouped ties");
                    }
                    let mut taken = 0u64;
                    for (c, slot) in overflow.iter_mut().enumerate() {
                        let kept = (*slot).min(need - taken);
                        keys.extend(std::iter::repeat_n(t << 32 | c as u64, kept as usize));
                        *slot -= kept;
                        taken += kept;
                    }
                }
            }
            result.push(TopK::from_keys(self.k, self.radius as i64, keys, overflow)?);
        }
        if pos != packet.len() {
            return err("trailing bytes in neighbor summary");
        }
        Ok(result)
    }
}

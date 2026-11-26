//! Bit-sliced counters over packed row bitmaps: counter bit `j` of row `r` is bit `r % 64` of plane `j`.
//!
//! This is the reusable accumulation kernel of the bitmap index (and of a later bitmap histogram kNN):
//! [`BlockCounter`] sums any number of 0/1 row bitmaps for one block of [`LANES`] consecutive words
//! (`64 * LANES` reference rows) into exact counter planes. The planes then feed a reduction — the
//! bit-plane maximum ([`block_max`]) or per-row decoding ([`decode_lane`]) here; equality masks
//! intersected with class masks for a histogram later.
//!
//! Additions are carry-save: a pending input per level is combined with the next input at that level
//! by one full adder (sum stays, carry moves up a level), so `n` additions cost about `n` full adders
//! (5 word operations per lane) instead of `n` ripple-carry chains through every plane (`2P`
//! operations). [`BlockCounter::finish`] ripples the few pending words in. The sequence of levels
//! depends only on how many inputs were added, never on the data, so every block of a query takes the
//! same branches. All state is a small fixed array (registers or L1), with no heap scratch.

/// Words per block (1,024 rows). Element-wise loops over `[u64; 16]` compile to 8 SSE2 or 4 AVX2 operations
/// per step. Measured at 30,000 rows (synthetic workload, this crate's benchmark): 16 words beat 4 and 8 by
/// about 1.7x and 1.13x, and 32 words by about 1.1x; see `docs/developer/rust-knn-bitmap.md`.
pub const LANES: usize = 16;
/// Planes for up to 65,535 summed bitmaps (the feature limit).
pub const MAX_PLANES: usize = 16;

pub type Lanes = [u64; LANES];

/// `max(1, bit_length(max_count))` planes hold every count up to `max_count` (Python `_nplanes`).
pub fn planes_for(max_count: usize) -> usize {
    (usize::BITS - max_count.leading_zeros()).max(1) as usize
}

/// Load `LANES` words of a bitmap row starting at word `w`, zero-filling past `words`.
#[inline(always)]
pub fn load(row: &[u64], w: usize, words: usize) -> Lanes {
    if w + LANES <= words {
        row[w..w + LANES].try_into().expect("LANES words")
    } else {
        let mut x = [0u64; LANES];
        x[..words - w].copy_from_slice(&row[w..words]);
        x
    }
}

/// Rows of the block starting at word `w` that exist (masks the final partial word and absent lanes).
#[inline(always)]
pub fn valid_rows(w: usize, rows: usize) -> Lanes {
    let mut mask = [0u64; LANES];
    for (i, m) in mask.iter_mut().enumerate() {
        let start = (w + i) * 64;
        *m = if start + 64 <= rows {
            u64::MAX
        } else if start < rows {
            (1u64 << (rows - start)) - 1
        } else {
            0
        };
    }
    mask
}

/// Carry-save bit-sliced counter for one block. Holds counts up to `2^planes - 1`; the caller must not
/// add more bitmaps than that (the index adds at most one per query feature).
#[derive(Clone)]
pub struct BlockCounter {
    planes: [Lanes; MAX_PLANES],
    pending: [Lanes; MAX_PLANES],
    has: u32,
    nplanes: usize,
}

impl BlockCounter {
    pub fn new(nplanes: usize) -> Self {
        assert!((1..=MAX_PLANES).contains(&nplanes), "1..=16 counter planes");
        Self { planes: [[0; LANES]; MAX_PLANES], pending: [[0; LANES]; MAX_PLANES], has: 0, nplanes }
    }

    /// Start a new block (only the used planes are cleared).
    #[inline(always)]
    pub fn reset(&mut self) {
        for p in &mut self.planes[..self.nplanes] {
            *p = [0; LANES];
        }
        self.has = 0;
    }

    /// Add one 0/1 bitmap block to every lane's counters.
    #[inline(always)]
    pub fn add(&mut self, mut x: Lanes) {
        let mut level = 0;
        loop {
            let bit = 1u32 << level;
            if self.has & bit == 0 {
                self.pending[level] = x;
                self.has |= bit;
                return;
            }
            // Full adder: plane + pending + x = sum (stays at this level) + 2 * carry.
            let (plane, pend) = (&mut self.planes[level], &self.pending[level]);
            let mut carry = [0u64; LANES];
            for i in 0..LANES {
                let (a, b, c) = (plane[i], pend[i], x[i]);
                let u = a ^ b;
                plane[i] = u ^ c;
                carry[i] = (a & b) | (u & c);
            }
            self.has &= !bit;
            x = carry;
            level += 1;
        }
    }

    /// Ripple the pending inputs in and return the exact counter planes.
    #[inline(always)]
    pub fn finish(&mut self) -> &[Lanes] {
        while self.has != 0 {
            let level = self.has.trailing_zeros() as usize;
            self.has &= self.has - 1;
            let mut carry = self.pending[level];
            for plane in &mut self.planes[level..self.nplanes] {
                for i in 0..LANES {
                    let t = plane[i] & carry[i];
                    plane[i] ^= carry[i];
                    carry[i] = t;
                }
            }
        }
        &self.planes[..self.nplanes]
    }
}

/// Largest count among the rows selected by `active`, without decoding any row: from the most
/// significant plane down, keep the candidates that have the bit whenever any candidate has it.
/// Returns 0 when no row is active.
#[inline(always)]
pub fn block_max(planes: &[Lanes], mut active: Lanes) -> u32 {
    let mut max = 0u32;
    for (j, plane) in planes.iter().enumerate().rev() {
        let mut t = [0u64; LANES];
        let mut any = 0u64;
        for i in 0..LANES {
            t[i] = active[i] & plane[i];
            any |= t[i];
        }
        if any != 0 {
            max |= 1 << j;
            active = t;
        }
    }
    max
}

/// Decode the 64 counters of one lane (one word of rows).
#[inline]
pub fn decode_lane(planes: &[Lanes], lane: usize, out: &mut [u32; 64]) {
    *out = [0; 64];
    for (j, plane) in planes.iter().enumerate() {
        let word = plane[lane];
        for (bit, value) in out.iter_mut().enumerate() {
            *value |= (((word >> bit) & 1) as u32) << j;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn carry_save_counts_equal_scalar_sums() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for inputs in 0..=70usize {
            let nplanes = planes_for(inputs);
            let mut counter = BlockCounter::new(nplanes);
            let bitmaps: Vec<Lanes> = (0..inputs)
                .map(|_| {
                    let mut x = [0u64; LANES];
                    for (i, w) in x.iter_mut().enumerate().take(LANES - 1) {
                        *w = match i % 3 {
                            0 => next(),
                            1 => next() & next(),
                            _ => next() | next(),
                        };
                    }
                    x // the last lane stays empty
                })
                .collect();
            for _ in 0..2 {
                counter.reset();
                for &x in &bitmaps {
                    counter.add(x);
                }
                let planes = counter.finish().to_vec();
                let mut expected_max = 0;
                for lane in 0..LANES {
                    let mut decoded = [0u32; 64];
                    decode_lane(&planes, lane, &mut decoded);
                    for (bit, &value) in decoded.iter().enumerate() {
                        let truth = bitmaps.iter().filter(|x| (x[lane] >> bit) & 1 == 1).count() as u32;
                        assert_eq!(value, truth, "{inputs} inputs, lane {lane}, bit {bit}");
                        expected_max = expected_max.max(truth);
                    }
                }
                assert_eq!(block_max(&planes, [u64::MAX; LANES]), expected_max);
                assert_eq!(block_max(&planes, [0; LANES]), 0);
            }
        }
    }

    #[test]
    fn row_masks_cover_partial_words() {
        let mut expected = [0u64; LANES];
        expected[..2].fill(u64::MAX);
        expected[2] = 0b11;
        assert_eq!(valid_rows(0, 130), expected);
        let mut second = [0u64; LANES];
        second[0] = u64::MAX;
        assert_eq!(valid_rows(LANES, (LANES + 1) * 64), second);
        assert_eq!(planes_for(57), 6);
        assert_eq!(planes_for(0), 1);
        assert_eq!(planes_for(65535), 16);
    }
}

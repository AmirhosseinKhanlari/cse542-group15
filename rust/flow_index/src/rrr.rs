//! RRR-style succinct bit vector (Raman, Raman & Rao 2002), with the block layout of
//! `sdsl::rrr_vector<63>`: the bit vector is cut into 63-bit blocks; each block stores its class (popcount,
//! 6 bits) and an offset (its rank among all 63-bit blocks of that class, `ceil(log2(C(63, c)))` bits).
//! Every `SAMPLE` blocks a pointer into the offset stream is sampled, so decoding can start at any block.
//!
//! This is generic succinct bit-vector compression. It is **not** Mantis; Mantis stores its color classes in
//! `sdsl::rrr_vector<63>`, and `compressed_knn` reuses that class-table design on top of this module.
//!
//! Lossless by construction: blocks are ranked in colexicographic order of their set-bit positions, a bijection
//! onto `0..C(63, c)`. Blocks with more than 31 ones are ranked through their complement (same count of
//! patterns), so decoding walks at most 31 set bits. No rank/select directory is kept: retrieval only needs
//! sequential decoding (`Cursor`) and 64-bit random access (`get_word`, Mantis's `get_int(offset, 64)`).

use std::sync::OnceLock;

pub const BLOCK: usize = 63;
/// Blocks per offset-pointer sample.
pub const SAMPLE: usize = 32;
const CLASS_BITS: usize = 6;

fn binomials() -> &'static [[u64; 64]; 64] {
    static TABLE: OnceLock<[[u64; 64]; 64]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [[0u64; 64]; 64];
        for n in 0..64 {
            t[n][0] = 1;
            for k in 1..=n {
                t[n][k] = t[n - 1][k - 1] + if k <= n - 1 { t[n - 1][k] } else { 0 };
            }
        }
        t
    })
}

fn offset_widths() -> &'static [u8; 64] {
    static W: OnceLock<[u8; 64]> = OnceLock::new();
    W.get_or_init(|| {
        let mut w = [0u8; 64];
        for c in 0..=BLOCK {
            let n = binomials()[BLOCK][c];
            w[c] = if n <= 1 { 0 } else { (64 - (n - 1).leading_zeros()) as u8 };
        }
        w
    })
}

/// Bits used by the offset of a block with `c` ones.
#[inline]
pub fn offset_width(c: u32) -> u32 {
    offset_widths()[c as usize] as u32
}

/// Colex rank of a 63-bit block among blocks with the same popcount (complement-ranked when dense).
pub fn encode_block(x: u64) -> (u32, u64) {
    debug_assert!(x >> BLOCK == 0);
    let c = x.count_ones();
    let (mut bits, ones) = if c > 31 { (!x & ((1u64 << BLOCK) - 1), BLOCK as u32 - c) } else { (x, c) };
    let t = binomials();
    let mut rank = 0u64;
    let mut j = 1usize;
    while bits != 0 {
        let p = bits.trailing_zeros() as usize;
        rank += t[p][j];
        bits &= bits - 1;
        j += 1;
    }
    debug_assert_eq!(j - 1, ones as usize);
    (c, rank)
}

/// Inverse of [`encode_block`].
pub fn decode_block(c: u32, mut rank: u64) -> u64 {
    let dense = c > 31;
    let ones = if dense { BLOCK as u32 - c } else { c } as usize;
    let t = binomials();
    let mut x = 0u64;
    let mut hi = BLOCK; // positions searched in [j - 1, hi)
    for j in (1..=ones).rev() {
        // Largest p in [j - 1, hi) with C(p, j) <= rank.
        let (mut lo, mut up) = (j - 1, hi);
        while up - lo > 1 {
            let mid = (lo + up) / 2;
            if t[mid][j] <= rank { lo = mid } else { up = mid }
        }
        x |= 1u64 << lo;
        rank -= t[lo][j];
        hi = lo;
    }
    if dense { !x & ((1u64 << BLOCK) - 1) } else { x }
}

/// Little-endian bit stream over `u64` words.
#[derive(Default)]
pub struct BitWriter {
    /// Words not yet drained (the first one is absolute word `drained`).
    pub words: Vec<u64>,
    /// Total bits written (absolute).
    pub bits: u64,
    /// Words already handed out by [`BitWriter::drain_full_words`].
    pub drained: u64,
}

impl BitWriter {
    #[inline]
    pub fn write(&mut self, value: u64, n: u32) {
        if n == 0 {
            return;
        }
        let off = (self.bits % 64) as u32;
        if off == 0 {
            self.words.push(value);
        } else {
            *self.words.last_mut().unwrap() |= value << off;
            if off + n > 64 {
                self.words.push(value >> (64 - off));
            }
        }
        self.bits += n as u64;
    }

    /// Hand over the complete words written so far (for streaming to disk), keeping the partial last word.
    pub fn drain_full_words(&mut self) -> Vec<u64> {
        let full = (self.bits / 64 - self.drained) as usize; // complete words still held locally
        let out: Vec<u64> = self.words.drain(..full).collect();
        self.drained += full as u64;
        out
    }
}

#[inline]
pub fn read_bits(words: &[u64], pos: u64, n: u32) -> u64 {
    if n == 0 {
        return 0;
    }
    let (w, off) = ((pos / 64) as usize, (pos % 64) as u32);
    let mut v = words[w] >> off;
    if off + n > 64 {
        v |= words[w + 1] << (64 - off);
    }
    if n == 64 { v } else { v & ((1u64 << n) - 1) }
}

/// Streaming RRR encoder; blocks are appended in order. Classes and offsets are separate bit streams.
#[derive(Default)]
pub struct Encoder {
    pub classes: BitWriter,
    pub offsets: BitWriter,
    pub samples: Vec<u64>,
    pub blocks: u64,
}

impl Encoder {
    #[inline]
    pub fn push_block(&mut self, x: u64) {
        if self.blocks % SAMPLE as u64 == 0 {
            self.samples.push(self.offsets.bits);
        }
        let (c, rank) = encode_block(x);
        self.classes.write(c as u64, CLASS_BITS as u32);
        self.offsets.write(rank, offset_width(c));
        self.blocks += 1;
    }

    /// Append `bits` bits from little-endian words; `bits` must be a multiple of 63.
    pub fn push_bits(&mut self, words: &[u64], bits: usize) {
        assert!(bits % BLOCK == 0, "segment length must be a multiple of 63 bits");
        for b in 0..bits / BLOCK {
            self.push_block(read_bits(words, (b * BLOCK) as u64, BLOCK as u32));
        }
    }
}

/// Borrowed view of an encoded RRR vector (heap or memory-mapped).
#[derive(Clone, Copy)]
pub struct RrrView<'a> {
    pub classes: &'a [u64],
    pub offsets: &'a [u64],
    pub samples: &'a [u64],
    pub blocks: u64,
}

impl<'a> RrrView<'a> {
    #[inline]
    pub fn class(&self, block: u64) -> u32 {
        read_bits(self.classes, block * CLASS_BITS as u64, CLASS_BITS as u32) as u32
    }

    /// Offset-stream position of `block` (sample plus the widths of the blocks after it).
    pub fn offset_pos(&self, block: u64) -> u64 {
        let s = block / SAMPLE as u64;
        let mut pos = self.samples[s as usize];
        for b in s * SAMPLE as u64..block {
            pos += offset_width(self.class(b)) as u64;
        }
        pos
    }

    pub fn block(&self, block: u64) -> u64 {
        let c = self.class(block);
        decode_block(c, read_bits(self.offsets, self.offset_pos(block), offset_width(c)))
    }

    /// The 64 bits starting at bit `pos` (Mantis: `eqclasses[..].get_int(offset, 64)`), zero past the end.
    pub fn get_word(&self, pos: u64) -> u64 {
        let b = pos / BLOCK as u64;
        let r = (pos % BLOCK as u64) as u32;
        let first = if b < self.blocks { self.block(b) } else { 0 };
        let second = if b + 1 < self.blocks { self.block(b + 1) } else { 0 };
        let lo = first >> r;
        let hi = if r == 0 { second << (BLOCK as u32) } else { second << (BLOCK as u32 - r) };
        lo | hi
    }

    pub fn cursor(&self, start_block: u64) -> Cursor<'a> {
        Cursor { view: *self, block: start_block, pos: self.offset_pos(start_block), acc: 0, have: 0 }
    }

    /// Logical bytes of the three arrays.
    pub fn bytes(&self) -> usize {
        8 * (self.classes.len() + self.offsets.len() + self.samples.len())
    }
}

/// Sequential decoder producing 64-bit words from a block-aligned start.
pub struct Cursor<'a> {
    view: RrrView<'a>,
    block: u64,
    pos: u64,
    acc: u128,
    have: u32,
}

impl<'a> Cursor<'a> {
    #[inline]
    pub fn next_word(&mut self) -> u64 {
        while self.have < 64 {
            let c = self.view.class(self.block);
            let w = offset_width(c);
            let x = decode_block(c, read_bits(self.view.offsets, self.pos, w));
            self.pos += w as u64;
            self.block += 1;
            self.acc |= (x as u128) << self.have;
            self.have += BLOCK as u32;
        }
        let out = self.acc as u64;
        self.acc >>= 64;
        self.have -= 64;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    #[test]
    fn blocks_round_trip_at_every_popcount() {
        let mut rng = Rng(0x1234_5678);
        let mask = (1u64 << BLOCK) - 1;
        for c in 0..=BLOCK as u32 {
            for _ in 0..200 {
                // Random block with exactly c ones.
                let mut x = 0u64;
                while x.count_ones() < c {
                    x |= 1u64 << (rng.next() % BLOCK as u64);
                }
                let (cc, rank) = encode_block(x & mask);
                assert_eq!(cc, c);
                assert!(rank < binomials()[BLOCK][c as usize]);
                assert!(offset_width(c) == 64 || rank >> offset_width(c) == 0);
                assert_eq!(decode_block(cc, rank), x);
            }
        }
        assert_eq!(decode_block(0, 0), 0);
        assert_eq!(decode_block(63, 0), mask);
    }

    #[test]
    fn repeated_drains_keep_the_stream_intact() {
        let mut rng = Rng(9);
        let mut w = BitWriter::default();
        let (mut expect, mut got) = (BitWriter::default(), Vec::new());
        for round in 0..50 {
            for _ in 0..(round * 7 + 3) {
                let n = (rng.next() % 64) as u32;
                let v = if n == 0 { 0 } else { rng.next() & (u64::MAX >> (64 - n)) };
                w.write(v, n);
                expect.write(v, n);
            }
            got.extend(w.drain_full_words());
        }
        got.extend(w.words.iter().copied());
        assert_eq!(got, expect.words);
    }

    #[test]
    fn ranks_are_a_bijection_for_small_classes() {
        // All blocks with 2 ones: ranks must be exactly 0..C(63, 2).
        let mut seen = vec![false; binomials()[BLOCK][2] as usize];
        for a in 0..BLOCK {
            for b in a + 1..BLOCK {
                let (_, r) = encode_block((1u64 << a) | (1u64 << b));
                assert!(!seen[r as usize]);
                seen[r as usize] = true;
            }
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn vectors_round_trip_sequentially_and_by_random_access() {
        let mut rng = Rng(42);
        for &(words, density) in &[(1usize, 0.5), (63, 0.0), (63, 1.0), (126, 0.03), (630, 0.5), (1008, 0.9), (2016, 0.1)] {
            let data: Vec<u64> = (0..words)
                .map(|_| (0..64).fold(0u64, |acc, i| acc | (((rng.next() % 1000) < (density * 1000.0) as u64) as u64) << i))
                .collect();
            let bits = (words * 64).div_ceil(BLOCK) * BLOCK;
            let mut padded = data.clone();
            padded.resize(bits.div_ceil(64) + 1, 0);
            let mut enc = Encoder::default();
            enc.push_bits(&padded, bits);
            let classes = enc.classes.words.clone();
            let offsets = { let mut o = enc.offsets.words.clone(); o.push(0); o };
            let view = RrrView { classes: &classes, offsets: &offsets, samples: &enc.samples, blocks: enc.blocks };
            let mut cur = view.cursor(0);
            for (i, &w) in data.iter().enumerate() {
                assert_eq!(cur.next_word(), w, "word {i}");
                assert_eq!(view.get_word(i as u64 * 64), w, "random word {i}");
            }
            for pos in [1u64, 7, 62, 63, 64, 65, 125, 126, 127] {
                if pos + 64 <= (words * 64) as u64 {
                    let expect = (data[(pos / 64) as usize] >> (pos % 64))
                        | if pos % 64 == 0 { 0 } else { data[(pos / 64) as usize + 1] << (64 - pos % 64) };
                    assert_eq!(view.get_word(pos), expect, "unaligned {pos}");
                }
            }
        }
    }
}

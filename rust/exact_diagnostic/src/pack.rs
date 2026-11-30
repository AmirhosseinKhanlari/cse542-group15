//! Four-bit packing and the nibble-mismatch kernel, matching `pipeline/flow_retrieval.py`.

/// The diagnostic supports the certified 57-feature workload and any smaller matrix in tests.
pub const MAX_FEATURES: usize = 64;

/// Nibbles with a set low bit, one per 4-bit lane.
const NIBBLES: u64 = 0x1111_1111_1111_1111;

/// Number of nonzero 4-bit nibbles of `diff`. This is the Python `bits`/`pairs` collapse followed by
/// the byte-sum multiply, i.e. a popcount of the collapsed nibble bits.
#[inline(always)]
pub fn nibble_mismatches(diff: u64) -> u32 {
    let bits = diff | (diff >> 1);
    ((bits | (bits >> 2)) & NIBBLES).count_ones()
}

/// Four packed words: 16 features per word, 4 bits per feature.
pub type Packed = [u64; 4];

/// Number of 64-bit words needed for `features` features.
#[inline(always)]
pub fn words_for(features: usize) -> usize {
    features.div_ceil(16)
}

/// A feature value's 4-bit code. Missing and out-of-vocabulary values become 15, which never occurs
/// in a complete reference whose bin counts are at most 15.
#[inline(always)]
fn code(value: i16, count: u32) -> u64 {
    if value >= 0 && (value as u32) < count {
        value as u64
    } else {
        15
    }
}

/// Pack one row using `order` as the feature permutation.
pub fn pack_row(row: &[i16], counts: &[u32], order: &[u16]) -> Packed {
    let mut out = [0u64; 4];
    for (j, &feature) in order.iter().enumerate() {
        let f = feature as usize;
        out[j / 16] |= code(row[f], counts[f]) << (4 * (j % 16));
    }
    out
}

/// Pack one query and return the number of query-valid features (`value >= 0`).
pub fn pack_query(row: &[i16], counts: &[u32], order: &[u16]) -> (Packed, usize) {
    let mut out = [0u64; 4];
    let mut valid = 0usize;
    for (j, &feature) in order.iter().enumerate() {
        let f = feature as usize;
        let value = row[f];
        if value >= 0 {
            valid += 1;
        }
        out[j / 16] |= code(value, counts[f]) << (4 * (j % 16));
    }
    (out, valid)
}

/// NEON nibble-mismatch count for four packed words (two words per vector operation).
///
/// `vcntq_u8` counts set bits per byte; the collapse leaves exactly one bit per mismatching nibble,
/// so the byte sum is the number of mismatching nibbles. The result is identical to four calls to
/// [`nibble_mismatches`].
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub unsafe fn nibble_mismatches_neon(a: &Packed, b: &Packed) -> u32 {
    use std::arch::aarch64::*;
    let mut total = 0u32;
    let mut w = 0usize;
    while w < 4 {
        let va = unsafe { vld1q_u64(a.as_ptr().add(w)) };
        let vb = unsafe { vld1q_u64(b.as_ptr().add(w)) };
        let diff = veorq_u64(va, vb);
        let mut bits = vorrq_u64(diff, vshrq_n_u64::<1>(diff));
        bits = vorrq_u64(bits, vshrq_n_u64::<2>(bits));
        bits = vandq_u64(bits, vdupq_n_u64(NIBBLES));
        total += vaddvq_u8(vcntq_u8(vreinterpretq_u8_u64(bits))) as u32;
        w += 2;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nibble_count_matches_manual() {
        assert_eq!(nibble_mismatches(0), 0);
        assert_eq!(nibble_mismatches(0x1), 1);
        assert_eq!(nibble_mismatches(0x11), 2);
        assert_eq!(nibble_mismatches(0x1000_0000_0000_0001), 2);
        assert_eq!(nibble_mismatches(u64::MAX), 16);
    }

    #[test]
    fn packing_uses_the_permutation() {
        let counts = [3u32, 3, 3];
        let order = [2u16, 0, 1];
        let row = [1i16, 2, 0];
        let packed = pack_row(&row, &counts, &order);
        assert_eq!(packed[0], 0 | (1 << 4) | (2 << 8));
    }

    #[test]
    fn missing_and_oov_are_fifteen() {
        let counts = [3u32, 3];
        let order = [0u16, 1];
        assert_eq!(pack_row(&[-1, 9], &counts, &order)[0], 0xff);
        let (packed, valid) = pack_query(&[-1, 9], &counts, &order);
        assert_eq!(packed[0], 0xff);
        assert_eq!(valid, 1);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_matches_scalar() {
        let a = [0x0123_4567_89ab_cdefu64, 0xfedc_ba98_7654_3210, 0, 0x1111_2222_3333_4444];
        let b = [0x0f1e_2d3c_4b5a_6978u64, 0x1234_5678_9abc_def0, 0, 0x4444_3333_2222_1111];
        let scalar: u32 = a.iter().zip(&b).map(|(&x, &y)| nibble_mismatches(x ^ y)).sum();
        assert_eq!(unsafe { nibble_mismatches_neon(&a, &b) }, scalar);
    }
}

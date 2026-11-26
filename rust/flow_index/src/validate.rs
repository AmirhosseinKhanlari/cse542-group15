//! Input checks shared by the constructors; messages follow the Python `ValueError`s.

use crate::error::{err, Result};
use crate::matrix::{Bin, MatrixRef};

pub(crate) const SENTINEL: u32 = u32::MAX;
pub(crate) const MSG_MATRIX: &str = "expected a fixed-width integer bin matrix (missing = -1)";

/// `flow_retrieval._reference` / `bounded_indexing._counts`: 1-D, 1..=65535 features, each in 1..=32767 bins.
pub(crate) fn bin_counts(counts: &[i64]) -> Result<Vec<u32>> {
    if counts.is_empty()
        || counts.len() > u16::MAX as usize
        || counts.iter().any(|&c| c <= 0 || c > i16::MAX as i64)
    {
        return err("invalid feature bin counts");
    }
    let result: Vec<u32> = counts.iter().map(|&c| c as u32).collect();
    if result.iter().map(|&c| c as u64).sum::<u64>() > u32::MAX as u64 {
        return err("vocabulary offset overflow");
    }
    Ok(result)
}

/// `np.r_[0, np.cumsum(counts, dtype=uint32)]`.
pub(crate) fn feature_offsets(counts: &[u32]) -> Vec<u32> {
    let mut offsets = Vec::with_capacity(counts.len() + 1);
    let mut total = 0u32;
    offsets.push(0);
    for &c in counts {
        total += c; // cannot overflow: bin_counts checks the sum
        offsets.push(total);
    }
    offsets
}

/// `flow_retrieval._matrix`: fixed width, every value >= -1. Query values may exceed the bin domain.
pub(crate) fn query_matrix<T: Bin>(q: MatrixRef<'_, T>, width: usize) -> Result<()> {
    if q.cols() != width || q.data().iter().any(|v| v.get() < -1) {
        return err(MSG_MATRIX);
    }
    Ok(())
}

/// Reference checks of `_reference` (original constructors) and of the bounded constructors' chunked pass:
/// fixed width, size < uint32 max, every value in `-1..count`. Streams over the rows; allocates nothing.
/// Returns whether the reference is complete (no missing cells).
pub(crate) fn reference<T: Bin>(reference: MatrixRef<'_, T>, counts: &[u32], out_of_range: &str) -> Result<bool> {
    if reference.cols() != counts.len() {
        return err(MSG_MATRIX);
    }
    if reference.size() as u64 >= u32::MAX as u64 {
        return err(out_of_range.to_string());
    }
    let mut complete = true;
    for r in 0..reference.rows() {
        for (&v, &c) in reference.row(r).iter().zip(counts) {
            let v = v.get();
            if v < -1 {
                return err(MSG_MATRIX);
            }
            if v >= c as i64 {
                return err(out_of_range.to_string());
            }
            complete &= v >= 0;
        }
    }
    Ok(complete)
}

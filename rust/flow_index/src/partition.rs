//! Exact partition-refinement summaries for color-class postings (port of `pipeline/partition_refinement.py`).
//!
//! Two tokens (feature, bin) belong to the same class exactly when their posting lists (the reference
//! rows containing them) are identical. Both strategies refine one partition of the vocabulary as rows
//! arrive and end with [`canonical_summary`], so their output is identical to the dictionary-based
//! color grouping of the original `InvertedIndex(colors=True)`.

use std::collections::HashMap;

use crate::error::{err, Result};
use crate::matrix::{Bin, MatrixRef};
use crate::validate::SENTINEL;

/// Per-token class IDs (canonical; `u32::MAX` for tokens that never occur) and occurrence counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartitionSummary {
    pub token_class: Vec<u32>,
    pub token_count: Vec<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strategy {
    Word,
    Direct,
}

impl Strategy {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "word" => Ok(Strategy::Word),
            "direct" => Ok(Strategy::Direct),
            _ => err(format!("unknown refinement strategy: {name}")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Strategy::Word => "word",
            Strategy::Direct => "direct",
        }
    }
}

/// Checks the layout and returns `(features, n_tokens)`. The constructors validate the reference first;
/// these public functions also reject bins outside a feature's domain instead of indexing past it.
/// As in Python, any negative value is treated as missing.
fn layout<T: Bin>(reference: MatrixRef<'_, T>, feature_offsets: &[u32]) -> Result<(usize, usize)> {
    if feature_offsets.is_empty() || feature_offsets.windows(2).any(|w| w[0] > w[1]) {
        return err("invalid feature offsets");
    }
    let features = feature_offsets.len() - 1;
    if reference.cols() != features {
        return err("reference width does not match the feature offsets");
    }
    for r in 0..reference.rows() {
        for (f, &v) in reference.row(r).iter().enumerate() {
            if v.get() >= (feature_offsets[f + 1] - feature_offsets[f]) as i64 {
                return err("reference bins out of range");
            }
        }
    }
    Ok((features, feature_offsets[features] as usize))
}

/// Class-ID map for canonicalization: dense when every source ID is below the vocabulary size
/// (always true for refinement output), otherwise a hash map, as Python's dict handles any ID.
enum Labels {
    Dense(Vec<u32>),
    Sparse(HashMap<u32, u32>),
}

impl Labels {
    fn new(sources: &[u32], count: &[u32]) -> Self {
        let n = sources.len();
        if sources.iter().zip(count).all(|(&s, &c)| c == 0 || (s as usize) < n) {
            Labels::Dense(vec![SENTINEL; n])
        } else {
            Labels::Sparse(HashMap::new())
        }
    }

    #[inline]
    fn label(&mut self, source: u32, next_id: &mut u32) -> u32 {
        let slot = match self {
            Labels::Dense(map) => &mut map[source as usize],
            Labels::Sparse(map) => map.entry(source).or_insert(SENTINEL),
        };
        if *slot == SENTINEL {
            *slot = *next_id;
            *next_id += 1;
        }
        *slot
    }
}

/// Assign canonical nonempty class IDs by first token order; empty tokens get the sentinel.
pub fn canonical_summary(token_class: &[u32], token_count: &[u32]) -> Result<PartitionSummary> {
    if token_class.len() != token_count.len() {
        return err("token_class and token_count have different lengths");
    }
    let mut classes = vec![SENTINEL; token_count.len()];
    let mut labels = Labels::new(token_class, token_count);
    let mut next_id = 0u32;
    for t in 0..token_count.len() {
        if token_count[t] != 0 {
            classes[t] = labels.label(token_class[t], &mut next_id);
        }
    }
    Ok(PartitionSummary { token_class: classes, token_count: token_count.to_vec() })
}

/// `canonical_summary` for the refinement output, moving the count vector instead of copying it.
fn canonical_owned(token_class: Vec<u32>, token_count: Vec<u32>) -> PartitionSummary {
    let mut classes = vec![SENTINEL; token_count.len()];
    let mut labels = Labels::new(&token_class, &token_count);
    let mut next_id = 0u32;
    for t in 0..token_count.len() {
        if token_count[t] != 0 {
            classes[t] = labels.label(token_class[t], &mut next_id);
        }
    }
    PartitionSummary { token_class: classes, token_count }
}

/// One-row-at-a-time refinement with separate count, split, reassign and reset passes.
pub fn refine_partition_direct<T: Bin>(reference: MatrixRef<'_, T>, feature_offsets: &[u32]) -> Result<PartitionSummary> {
    let (features, n_tokens) = layout(reference, feature_offsets)?;
    let mut token_class = vec![0u32; n_tokens];
    let mut class_size = vec![0u32; n_tokens.max(1)];
    class_size[0] = n_tokens as u32;
    let mut token_count = vec![0u32; n_tokens];
    let mut present_count = vec![0u32; n_tokens];
    let mut touched = vec![0u32; n_tokens];
    let mut split_new = vec![SENTINEL; n_tokens];
    let mut present_tokens = vec![0u32; features];
    let mut next_class = 1usize;

    for r in 0..reference.rows() {
        let row = reference.row(r);
        let mut present_len = 0;
        for (f, &v) in row.iter().enumerate() {
            let value = v.get();
            if value >= 0 {
                present_tokens[present_len] = feature_offsets[f] + value as u32;
                present_len += 1;
            }
        }

        let mut touched_len = 0;
        for &token in &present_tokens[..present_len] {
            let token = token as usize;
            token_count[token] += 1;
            let cls = token_class[token] as usize;
            if present_count[cls] == 0 {
                touched[touched_len] = cls as u32;
                touched_len += 1;
            }
            present_count[cls] += 1;
        }

        for &cls in &touched[..touched_len] {
            let cls = cls as usize;
            let present = present_count[cls];
            if present < class_size[cls] {
                if next_class >= n_tokens {
                    return err("partition class overflow");
                }
                let new = next_class;
                next_class += 1;
                split_new[cls] = new as u32;
                class_size[new] = present;
                class_size[cls] -= present;
            }
        }

        for &token in &present_tokens[..present_len] {
            let token = token as usize;
            let new = split_new[token_class[token] as usize];
            if new != SENTINEL {
                token_class[token] = new;
            }
        }

        for &cls in &touched[..touched_len] {
            present_count[cls as usize] = 0;
            split_new[cls as usize] = SENTINEL;
        }
    }

    Ok(canonical_owned(token_class, token_count))
}

/// Block-parallel refinement over exact `word_bits`-row membership masks and prior class pairs.
///
/// Per block: one mask per token (bit `i` set when row `start + i` contains the token), a popcount for
/// the occurrence counts, then a sort of all tokens by `(previous class, mask)` (the order of Python's
/// stable `np.lexsort((pair_mask, pair_class))`). Within a class, the first mask group keeps the class
/// (the zero-mask group when there is one, since it sorts first) and every other group gets a new class.
pub fn refine_partition_word<T: Bin>(
    reference: MatrixRef<'_, T>,
    feature_offsets: &[u32],
    word_bits: u32,
) -> Result<PartitionSummary> {
    if !(1..=64).contains(&word_bits) {
        return err("word_bits must be between 1 and 64");
    }
    let word_bits = word_bits as usize;
    let (_, n_tokens) = layout(reference, feature_offsets)?;
    let rows = reference.rows();
    let mut token_class = vec![0u32; n_tokens];
    // Maintained like the Python implementation, which also never reads it back in this strategy.
    let mut class_size = vec![0u32; n_tokens.max(1)];
    class_size[0] = n_tokens as u32;
    let mut token_count = vec![0u32; n_tokens];
    let mut masks = vec![0u64; n_tokens];
    let mut pair_class = vec![0u32; n_tokens];
    let mut pair_mask = vec![0u64; n_tokens];
    let mut order: Vec<u32> = vec![0; n_tokens];
    let mut next_class = 1usize;

    let mut start = 0;
    while start < rows {
        let end = (start + word_bits).min(rows);
        masks.fill(0);
        for r in start..end {
            let bit = 1u64 << (r - start);
            for (f, &v) in reference.row(r).iter().enumerate() {
                let value = v.get();
                if value >= 0 {
                    masks[(feature_offsets[f] + value as u32) as usize] |= bit;
                }
            }
        }

        for (count, &mask) in token_count.iter_mut().zip(&masks) {
            *count += mask.count_ones();
        }
        pair_class.copy_from_slice(&token_class);
        pair_mask.copy_from_slice(&masks);
        for (i, slot) in order.iter_mut().enumerate() {
            *slot = i as u32;
        }
        order.sort_unstable_by_key(|&t| (pair_class[t as usize], pair_mask[t as usize], t));

        let mut i = 0;
        while i < n_tokens {
            let cls = pair_class[order[i] as usize];
            // End of this class's run in the sorted order.
            let mut k = i;
            while k < n_tokens && pair_class[order[k] as usize] == cls {
                k += 1;
            }
            // Masks are sorted within the class, so it has more than one group iff first != last.
            if pair_mask[order[i] as usize] != pair_mask[order[k - 1] as usize] {
                let mut begin = i;
                let mut first = true;
                while begin < k {
                    let mask = pair_mask[order[begin] as usize];
                    let mut stop = begin + 1;
                    while stop < k && pair_mask[order[stop] as usize] == mask {
                        stop += 1;
                    }
                    if first {
                        class_size[cls as usize] = (stop - begin) as u32;
                        first = false;
                    } else {
                        if next_class >= n_tokens {
                            return err("partition class overflow");
                        }
                        let new = next_class as u32;
                        next_class += 1;
                        for &t in &order[begin..stop] {
                            token_class[t as usize] = new;
                        }
                        class_size[new as usize] = (stop - begin) as u32;
                    }
                    begin = stop;
                }
            }
            i = k;
        }
        start = end;
    }

    Ok(canonical_owned(token_class, token_count))
}

pub fn summarize_partition<T: Bin>(
    reference: MatrixRef<'_, T>,
    feature_offsets: &[u32],
    strategy: Strategy,
) -> Result<PartitionSummary> {
    match strategy {
        Strategy::Word => refine_partition_word(reference, feature_offsets, 64),
        Strategy::Direct => refine_partition_direct(reference, feature_offsets),
    }
}

/// Merge summaries of disjoint reference shards: exact pairs of local class IDs, counts added.
pub fn merge_summaries(left: &PartitionSummary, right: &PartitionSummary) -> Result<PartitionSummary> {
    if left.token_class.len() != right.token_class.len() || left.token_count.len() != right.token_count.len() {
        return err("partition summaries have different vocabulary sizes");
    }
    if left.token_class.len() != left.token_count.len() {
        return err("token_class and token_count have different lengths");
    }
    let mut count = Vec::with_capacity(left.token_count.len());
    for (&a, &b) in left.token_count.iter().zip(&right.token_count) {
        match a.checked_add(b) {
            Some(c) => count.push(c),
            None => return err("partition occurrence-count overflow"),
        }
    }
    let mut classes = vec![SENTINEL; count.len()];
    let mut mapping: HashMap<(u32, u32), u32> = HashMap::new();
    let mut next_id = 0u32;
    for t in 0..count.len() {
        if count[t] == 0 {
            continue;
        }
        let key = (left.token_class[t], right.token_class[t]);
        let label = *mapping.entry(key).or_insert_with(|| {
            next_id += 1;
            next_id - 1
        });
        classes[t] = label;
    }
    Ok(PartitionSummary { token_class: classes, token_count: count })
}

/// Bytes of the temporaries the refinement allocates (persistent outputs excluded), for
/// `BoundedInvertedIndex::scratch_bytes`. `canonical` adds the dense canonicalization map.
pub(crate) fn refinement_scratch_bytes(n_tokens: usize, features: usize, strategy: Strategy) -> usize {
    let class_size = 4 * n_tokens.max(1);
    let canonical = 4 * n_tokens;
    match strategy {
        // token_class, token_count, present_count, touched, split_new; present_tokens.
        Strategy::Direct => 5 * 4 * n_tokens + class_size + 4 * features + canonical,
        // token_class, token_count, pair_class, order (u32); masks, pair_mask (u64).
        Strategy::Word => 4 * 4 * n_tokens + 2 * 8 * n_tokens + class_size + canonical,
    }
}

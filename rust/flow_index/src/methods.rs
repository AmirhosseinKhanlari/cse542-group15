//! The benchmark's arms by name: the seven original arms and `bitmap-opt`, with the harness defaults (`experiments/brute_memory_benchmark.py::make`).

use crate::arrays::NamedArray;
use crate::bitmap::BitmapIndex;
use crate::brute::{BoundedBruteForce, BruteForce};
use crate::error::{err, Result};
use crate::inverted::{BoundedInvertedIndex, InvertedIndex, Work};
use crate::matrix::{Bin, MatrixRef};
use crate::partition::Strategy;

pub const METHODS: [&str; 8] = [
    "brute",
    "bounded",
    "inverted",
    "color",
    "bounded-inverted",
    "bounded-color-word",
    "bounded-color-direct",
    "bitmap-opt",
];

/// Block and chunk sizes; `None` takes the harness default (`DEFAULT_BOUNDED` / `DEFAULT_INDEX`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Params {
    pub query_block: Option<usize>,
    pub ref_chunk: Option<usize>,
    pub build_chunk: Option<usize>,
    /// `bitmap-opt` only (Python `DEFAULT_BITMAP`: 256).
    pub query_word_chunk: Option<usize>,
}

pub enum AnyIndex {
    Brute(BruteForce),
    Bounded(BoundedBruteForce),
    Inverted(InvertedIndex),
    BoundedInverted(BoundedInvertedIndex),
    Bitmap(BitmapIndex),
}

impl AnyIndex {
    pub fn build<T: Bin>(method: &str, reference: MatrixRef<'_, T>, counts: &[i64], p: Params) -> Result<Self> {
        let build_chunk = p.build_chunk.unwrap_or(4096);
        Ok(match method {
            "brute" => AnyIndex::Brute(BruteForce::new(reference, counts)?),
            "bounded" => AnyIndex::Bounded(BoundedBruteForce::new(
                reference,
                counts,
                p.query_block.unwrap_or(32),
                p.ref_chunk.unwrap_or(2048),
                build_chunk,
            )?),
            "inverted" => AnyIndex::Inverted(InvertedIndex::new(reference, counts, false)?),
            "color" => AnyIndex::Inverted(InvertedIndex::new(reference, counts, true)?),
            "bounded-inverted" => AnyIndex::BoundedInverted(BoundedInvertedIndex::new(
                reference,
                counts,
                false,
                build_chunk,
                Strategy::Word,
            )?),
            "bounded-color-word" | "bounded-color-direct" => {
                let strategy = Strategy::parse(method.rsplit('-').next().expect("suffix"))?;
                AnyIndex::BoundedInverted(BoundedInvertedIndex::new(reference, counts, true, build_chunk, strategy)?)
            }
            "bitmap-opt" => AnyIndex::Bitmap(BitmapIndex::new(reference, counts, build_chunk, p.query_word_chunk.unwrap_or(256))?),
            _ => return err(format!("unknown method: {method}")),
        })
    }

    /// Whether `score` fills [`Work`] counters (the inverted layouts).
    pub fn counts_work(&self) -> bool {
        matches!(self, AnyIndex::Inverted(_) | AnyIndex::BoundedInverted(_) | AnyIndex::Bitmap(_))
    }

    pub fn score<T: Bin>(&mut self, queries: MatrixRef<'_, T>, work: Option<&mut Work>) -> Result<Vec<f64>> {
        match self {
            AnyIndex::Brute(x) => x.score(queries),
            AnyIndex::Bounded(x) => x.score(queries),
            AnyIndex::Inverted(x) => x.score(queries, work),
            AnyIndex::BoundedInverted(x) => x.score(queries, work),
            AnyIndex::Bitmap(x) => x.score(queries, work),
        }
    }

    pub fn arrays(&self) -> Vec<NamedArray<'_>> {
        match self {
            AnyIndex::Brute(x) => x.arrays(),
            AnyIndex::Bounded(x) => x.arrays(),
            AnyIndex::Inverted(x) => x.arrays(),
            AnyIndex::BoundedInverted(x) => x.arrays(),
            AnyIndex::Bitmap(x) => x.arrays(),
        }
    }

    /// Rust scratch bytes for the bounded arms (see each type's `scratch_bytes`), `None` otherwise.
    pub fn scratch_bytes(&self) -> Option<usize> {
        match self {
            AnyIndex::Bounded(x) => Some(x.scratch_bytes()),
            AnyIndex::BoundedInverted(x) => Some(x.scratch_bytes()),
            AnyIndex::Bitmap(x) => Some(x.construction_scratch_bytes()),
            _ => None,
        }
    }
}

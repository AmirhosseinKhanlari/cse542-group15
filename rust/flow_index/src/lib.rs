//! Rust port of the exact flow-retrieval indexes in `pipeline/flow_retrieval.py`,
//! `pipeline/bounded_indexing.py` and `pipeline/partition_refinement.py`.
//!
//! Every implementation reproduces its Python counterpart exactly: the same persistent arrays
//! (keys, dtypes, shapes, values), bit-identical `float64` scores including NaN positions, the same
//! canonical color IDs and occurrence counts, and the same inverted-index work counters. Parity is
//! checked byte for byte against fixtures exported from Python (see `docs/developer/rust-port.md`).
//!
//! Single-threaded and dependency-free; no SIMD intrinsics.

pub mod arrays;
pub mod bitmap;
pub mod bitmap_knn;
pub mod bitsliced;
pub mod brute;
pub mod distributed;
pub mod error;
pub mod inverted;
pub mod knn;
pub mod knn_wire;
pub mod mantis;
pub mod matrix;
pub mod methods;
pub mod npy;
pub mod parity;
pub mod partition;
pub mod packed_stream;
pub mod rrr;
pub mod sha256;
pub mod stream;
mod validate;
pub mod weighted_knn;

pub use arrays::{resident_bytes, ArrayRef, NamedArray};
pub use bitmap::BitmapIndex;
pub use bitmap_knn::BitmapKnnIndex;
pub use brute::{BoundedBruteForce, BruteForce};
pub use error::{Error, Result};
pub use inverted::{BoundedInvertedIndex, InvertedIndex, Work};
pub use knn::{
    contiguous_shards, interleaved_shards, merge_histograms, Histogram, KnnIndex, Method, RetrievalStats, Shard, TopK, Votes,
};
pub use matrix::{Bin, Matrix, MatrixRef};
pub use methods::{AnyIndex, Params, METHODS};
pub use weighted_knn::{Layout as WeightedLayout, WeightedKnnIndex};
pub use partition::{
    canonical_summary, merge_summaries, refine_partition_direct, refine_partition_word, summarize_partition,
    PartitionSummary, Strategy,
};

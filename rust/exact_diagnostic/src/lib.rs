//! Exact-retrieval diagnostics for the categorical feature-bin metric.
//!
//! This crate deliberately contains no LSH, bitmap, color-class, Mantis or MST code. It exists to
//! establish how fast an exact scan can be made before deciding whether approximate retrieval is
//! worth implementing. The metric is the one in `pipeline/flow_retrieval.py`: for a query `q` and
//! reference row `x`, `score = matches / jointly-valid features`, with `-1` meaning missing.
//!
//! The packed fast path requires a complete reference whose bin counts are at most 15, and at most
//! 64 features (four 16-nibble words). Both hold for the certified workload (57 features, 2–10
//! bins). Out-of-vocabulary query values and missing query values are encoded as nibble 15, which
//! never occurs in a complete reference; the score denominator is the number of query-valid
//! features, exactly as in the Python implementation.

pub mod index;
pub mod pack;

pub use index::{BuildOptions, ExactIndex, Order, TopK};
pub use pack::{nibble_mismatches, pack_query, pack_row, words_for, MAX_FEATURES};

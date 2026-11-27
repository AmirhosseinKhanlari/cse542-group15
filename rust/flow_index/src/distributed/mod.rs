//! Native distributed kNN integration.
//!
//! The four retrieval algorithms are unchanged. This module adds physical staging, a small TCP
//! protocol, one persistent worker per shard, and a coordinator that merges summaries rather than
//! summing local votes.

pub mod manifest;
pub mod protocol;
pub mod service;
pub mod staging;

pub use manifest::{Manifest, ShardRecord, FORMAT, PROTOCOL_VERSION};
pub use protocol::{Envelope, Kind, Limits, HEADER_SIZE, MAGIC, VERSION};
pub use staging::{stage, StageOptions, PERMUTATION_ALGORITHM};
pub use service::{run_coordinator, run_direct, run_worker, Backend, CoordinatorOptions, CoordinatorReport, DirectOptions, WorkerOptions};

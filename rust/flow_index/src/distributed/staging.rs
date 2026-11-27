//! Deterministic physical shard staging.
//!
//! Positions are shuffled once with a recorded seed, then split by balanced floor ranges. Each shard
//! receives only its selected reference rows, aligned labels and original position IDs; the source
//! full matrix is never retained in a worker.

use std::fs;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::arrays::ArrayRef;
use crate::error::{err, Error, Result};
use crate::npy::{self, Npy};
use crate::sha256;
use crate::with_matrix;

use super::manifest::{Manifest, ShardRecord, FORMAT, PROTOCOL_VERSION};

pub const PERMUTATION_ALGORITHM: &str = "splitmix64-fisher-yates-v1";

#[derive(Debug, Clone)]
pub struct StageOptions {
    pub reference: PathBuf,
    pub labels: PathBuf,
    pub counts: PathBuf,
    pub queries: Option<PathBuf>,
    pub out: PathBuf,
    pub workers: usize,
    pub seed: u64,
    pub copies: usize,
    pub run_id: Option<u64>,
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        debug_assert!(n > 0);
        let threshold = n.wrapping_neg() % n;
        loop {
            let value = self.next();
            if value >= threshold {
                return value % n;
            }
        }
    }
}

fn permutation(rows: usize, seed: u64) -> Vec<u64> {
    let mut ids: Vec<_> = (0..rows as u64).collect();
    let mut rng = SplitMix64(seed);
    for i in (1..rows).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        ids.swap(i, j);
    }
    ids
}

fn partition(ids: &[u64], id: usize, workers: usize) -> &[u64] {
    let boundary = |i| (i as u128 * ids.len() as u128 / workers as u128) as usize;
    &ids[boundary(id)..boundary(id + 1)]
}

fn positions_bytes(ids: &[u64]) -> Vec<u8> {
    npy::to_bytes(&Npy::from_array(&[ids.len()], ArrayRef::U64(ids)))
}

/// Replay only the public position IDs. No feature or label files are opened.
pub(super) fn verify_coverage(manifest: &Manifest) -> Result<()> {
    if manifest.permutation_algorithm != PERMUTATION_ALGORITHM {
        return err("unknown permutation algorithm");
    }
    let ids = permutation(manifest.total_rows, manifest.seed);
    if hash_positions(&ids) != manifest.permutation_sha256 {
        return err("permutation hash mismatch");
    }
    for shard in &manifest.shards {
        let expected = partition(&ids, shard.id, manifest.workers);
        if expected.len() != shard.rows || sha256::hex(&positions_bytes(expected)) != shard.positions_sha256 {
            return err(format!("shard {} does not cover its assigned positions", shard.id));
        }
    }
    Ok(())
}

fn hash_positions(positions: &[u64]) -> String {
    let mut bytes = Vec::with_capacity(positions.len() * 8);
    for &position in positions {
        bytes.extend_from_slice(&position.to_le_bytes());
    }
    sha256::hex(&bytes)
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    if path.exists() {
        return err(format!("{} already exists; refusing to overwrite", path.display()));
    }
    fs::write(path, bytes).map_err(|e| Error(format!("{}: {e}", path.display())))
}

fn write_selected(path: &Path, source: &Npy, rows: &[u64]) -> Result<String> {
    let mut shape = source.shape.clone();
    shape[0] = rows.len();
    let mut file = BufWriter::new(fs::File::create_new(path)?);
    file.write_all(&npy::header(&source.descr, &shape))?;
    // Materialize at most ~1 MiB of feature data, even for many copies.
    let stride = source.itemsize()? * source.shape.get(1).copied().unwrap_or(1);
    for chunk in rows.chunks(((1 << 20) / stride).max(1)) {
        file.write_all(&source.slice_rows(chunk)?.bytes)?;
    }
    file.flush()?;
    sha256::file(path)
}

/// Stage one physical partition and return its manifest. The destination must not exist.
pub fn stage(options: &StageOptions) -> Result<Manifest> {
    if options.workers == 0 || options.workers > u32::MAX as usize {
        return err("workers must be a positive uint32");
    }
    if options.copies == 0 {
        return err("copies must be positive");
    }
    if options.out.exists() {
        return err(format!("{} already exists; refusing to overwrite", options.out.display()));
    }

    let reference_npy = npy::read(&options.reference)?;
    let labels_npy = npy::read(&options.labels)?;
    let counts_npy = npy::read(&options.counts)?;
    let reference = reference_npy.to_matrix()?;
    let counts = counts_npy.to_i64()?;
    let labels = labels_npy.to_i64()?;
    let (source_rows, features) = with_matrix!(&reference, |m| (m.rows(), m.cols()));
    if labels_npy.shape != [source_rows] || counts_npy.shape != [features] {
        return err("labels length does not equal reference rows");
    }
    let bins = crate::validate::bin_counts(&counts)?;
    if !with_matrix!(&reference, |m| crate::validate::reference(m, &bins, "invalid reference bins"))? {
        return err("reference must be complete");
    }
    drop(reference);
    if labels.iter().any(|&y| y < 0) {
        return err("labels must be non-negative integers");
    }
    let classes = labels.iter().max().map_or(1u64, |&m| m as u64 + 1);
    if classes == 0 || classes > u32::MAX as u64 {
        return err("class vocabulary must be a positive uint32");
    }
    let total_rows = source_rows
        .checked_mul(options.copies)
        .ok_or_else(|| Error("source_rows * copies overflows".into()))?;
    if total_rows > u32::MAX as usize {
        return err("staged total rows exceed the protocol's uint32 shard counts");
    }

    let permutation = permutation(total_rows, options.seed);
    let permutation_sha256 = hash_positions(&permutation);
    let run_id = options.run_id.unwrap_or_else(|| {
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos() as u64
    });

    let queries = match &options.queries {
        Some(path) => {
            let query_npy = npy::read(path)?;
            if query_npy.shape.len() != 2 || query_npy.shape[1] != features {
                return err("queries must be a 2-D matrix with reference columns");
            }
            let query_matrix = query_npy.to_matrix()?;
            with_matrix!(&query_matrix, |m| crate::validate::query_matrix(m, features))?;
            Some(npy::to_bytes(&query_npy))
        }
        None => None,
    };

    fs::create_dir(&options.out).map_err(|e| Error(format!("{}: {e}", options.out.display())))?;
    let counts_bytes = npy::to_bytes(&counts_npy);
    let counts_sha256 = sha256::hex(&counts_bytes);
    let mut shards = Vec::with_capacity(options.workers);
    let source_rows_u64 = source_rows as u64;
    for id in 0..options.workers {
        let positions = partition(&permutation, id, options.workers);
        let base_rows: Vec<u64> = positions.iter().map(|&p| p % source_rows_u64.max(1)).collect();
        let positions_bytes = positions_bytes(positions);
        let dir = options.out.join(format!("worker-{id:04}"));
        fs::create_dir(&dir).map_err(|e| Error(format!("{}: {e}", dir.display())))?;
        let reference_sha256 = write_selected(&dir.join("reference.npy"), &reference_npy, &base_rows)?;
        let labels_sha256 = write_selected(&dir.join("labels.npy"), &labels_npy, &base_rows)?;
        write_new(&dir.join("counts.npy"), &counts_bytes)?;
        write_new(&dir.join("positions.npy"), &positions_bytes)?;

        let mut class_counts = vec![0u64; classes as usize];
        for &base in &base_rows {
            let label = labels[base as usize] as usize;
            class_counts[label] += 1;
        }
        shards.push(ShardRecord {
            id,
            rows: positions.len(),
            reference_sha256,
            labels_sha256,
            positions_sha256: sha256::hex(&positions_bytes),
            class_counts,
        });
    }

    let query_sha256 = match &queries {
        Some(bytes) => {
            write_new(&options.out.join("queries.npy"), bytes)?;
            Some(sha256::hex(bytes))
        }
        None => None,
    };
    let manifest = Manifest {
        format: FORMAT.into(),
        protocol: PROTOCOL_VERSION,
        run_id,
        workers: options.workers,
        seed: options.seed,
        permutation_algorithm: PERMUTATION_ALGORITHM.into(),
        permutation_sha256,
        source_rows,
        copies: options.copies,
        total_rows,
        features,
        classes: classes as usize,
        counts_sha256,
        source_reference_sha256: sha256::file(&options.reference)?,
        source_labels_sha256: sha256::file(&options.labels)?,
        query_sha256,
        shards,
    };
    manifest.write(options.out.join("manifest.txt"))?;
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arrays::ArrayRef;
    use crate::npy::{self, Npy};

    fn temp(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("flow-stage-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        path
    }

    #[test]
    fn balanced_coverage_alignment_and_empty_shards() {
        let root = temp("stage");
        fs::create_dir_all(&root).unwrap();
        let reference = Npy::from_array(&[5, 3], ArrayRef::I16(&[0, 1, 2, 1, 0, 2, 2, 2, 1, 0, 0, 0, 1, 1, 1]));
        let labels = Npy::from_array(&[5], ArrayRef::U16(&[0, 1, 0, 1, 0]));
        let counts = Npy::from_array(&[3], ArrayRef::I64(&[3, 3, 3]));
        let queries = Npy::from_array(&[2, 3], ArrayRef::I16(&[0, 1, 2, -1, 1, 0]));
        for (name, npy) in [("reference", &reference), ("labels", &labels), ("counts", &counts), ("queries", &queries)] {
            npy::write(root.join(format!("{name}.npy")), npy).unwrap();
        }
        let out = root.join("stage");
        let manifest = stage(&StageOptions {
            reference: root.join("reference.npy"),
            labels: root.join("labels.npy"),
            counts: root.join("counts.npy"),
            queries: Some(root.join("queries.npy")),
            out: out.clone(),
            workers: 16,
            seed: 7,
            copies: 2,
            run_id: Some(9),
        })
        .unwrap();
        assert_eq!(manifest.total_rows, 10);
        assert_eq!(manifest.shards.iter().map(|s| s.rows).sum::<usize>(), 10);
        assert!(manifest.shards.iter().any(|s| s.rows == 0));
        let mut seen = vec![0u8; 10];
        for shard in &manifest.shards {
            let positions = npy::read(out.join(format!("worker-{:04}/positions.npy", shard.id))).unwrap().to_i64().unwrap();
            assert_eq!(positions.len(), shard.rows);
            for position in positions {
                seen[position as usize] += 1;
            }
        }
        assert!(seen.iter().all(|&x| x == 1));
        verify_coverage(&manifest).unwrap();
        let mut corrupt = manifest.clone();
        corrupt.shards.swap(0, 1);
        corrupt.shards[0].positions_sha256 = "0".repeat(64);
        assert!(verify_coverage(&corrupt).is_err());
        assert_eq!(Manifest::read(out.join("manifest.txt")).unwrap(), manifest);
        let _ = fs::remove_dir_all(root);
    }
}

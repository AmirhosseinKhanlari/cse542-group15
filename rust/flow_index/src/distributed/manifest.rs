//! Versioned startup manifest shared by staging, workers and the coordinator.
//!
//! The format is deliberately plain `key value` text: it has no dependency on serde, is easy to
//! inspect over SSH, and is validated before any index is built or any socket is accepted.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use crate::error::{err, Error, Result};

pub const FORMAT: &str = "flow-distributed-manifest-v1";
pub const PROTOCOL_VERSION: u16 = 1;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardRecord {
    pub id: usize,
    pub rows: usize,
    pub reference_sha256: String,
    pub labels_sha256: String,
    pub positions_sha256: String,
    pub class_counts: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    pub format: String,
    pub protocol: u16,
    pub run_id: u64,
    pub workers: usize,
    pub seed: u64,
    pub permutation_algorithm: String,
    pub permutation_sha256: String,
    pub source_rows: usize,
    pub copies: usize,
    pub total_rows: usize,
    pub features: usize,
    pub classes: usize,
    pub counts_sha256: String,
    pub source_reference_sha256: String,
    pub source_labels_sha256: String,
    pub query_sha256: Option<String>,
    pub shards: Vec<ShardRecord>,
}

#[derive(Default)]
struct PartialShard {
    rows: Option<usize>,
    reference_sha256: Option<String>,
    labels_sha256: Option<String>,
    positions_sha256: Option<String>,
    class_counts: Option<Vec<u64>>,
}

fn parse_number<T: std::str::FromStr>(key: &str, value: &str) -> Result<T> {
    value.parse().map_err(|_| Error(format!("manifest {key} is not a valid number: {value}")))
}

fn required<'a>(map: &'a BTreeMap<String, String>, key: &str) -> Result<&'a str> {
    map.get(key).map(String::as_str).ok_or_else(|| Error(format!("manifest lacks {key}")))
}

fn sha256_field(map: &BTreeMap<String, String>, key: &str) -> Result<String> {
    let value = required(map, key)?;
    if value.len() != 64 || !value.bytes().all(|b| b.is_ascii_hexdigit()) {
        return err(format!("manifest {key} is not a 64-character SHA-256 hex string"));
    }
    Ok(value.to_ascii_lowercase())
}

impl Manifest {
    pub fn from_text(text: &str) -> Result<Self> {
        let mut map = BTreeMap::new();
        for (line_no, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (key, value) = line
                .split_once(char::is_whitespace)
                .ok_or_else(|| Error(format!("manifest line {} has no value", line_no + 1)))?;
            let value = value.trim();
            if value.is_empty() {
                return err(format!("manifest line {} has an empty value", line_no + 1));
            }
            if map.insert(key.to_string(), value.to_string()).is_some() {
                return err(format!("manifest repeats {key}"));
            }
        }

        let format = required(&map, "format")?.to_string();
        if format != FORMAT {
            return err(format!("unsupported manifest format {format}"));
        }
        let protocol = parse_number::<u16>("protocol", required(&map, "protocol")?)?;
        if protocol != PROTOCOL_VERSION {
            return err(format!("unsupported manifest protocol {protocol}"));
        }
        let workers = parse_number::<usize>("workers", required(&map, "workers")?)?;
        let mut partial: BTreeMap<usize, PartialShard> = BTreeMap::new();
        for (key, value) in &map {
            let Some(rest) = key.strip_prefix("shard.") else { continue };
            let Some((id, field)) = rest.split_once('.') else {
                return err(format!("malformed shard key {key}"));
            };
            let id = parse_number::<usize>(key, id)?;
            let slot = partial.entry(id).or_default();
            match field {
                "rows" => slot.rows = Some(parse_number(key, value)?),
                "reference_sha256" => slot.reference_sha256 = Some(value.clone()),
                "labels_sha256" => slot.labels_sha256 = Some(value.clone()),
                "positions_sha256" => slot.positions_sha256 = Some(value.clone()),
                "class_counts" => {
                    let counts = value
                        .split(',')
                        .map(|x| parse_number::<u64>(key, x.trim()))
                        .collect::<Result<Vec<_>>>()?;
                    slot.class_counts = Some(counts);
                }
                other => return err(format!("unknown shard field {other}")),
            }
        }

        if partial.len() != workers { return err("manifest membership does not match workers"); }
        let mut shards = Vec::with_capacity(workers);
        for id in 0..workers {
            let p = partial.remove(&id).ok_or_else(|| Error(format!("manifest lacks shard {id}")))?;
            let rows = p.rows.ok_or_else(|| Error(format!("shard {id} lacks rows")))?;
            let record = ShardRecord {
                id,
                rows,
                reference_sha256: p
                    .reference_sha256
                    .ok_or_else(|| Error(format!("shard {id} lacks reference_sha256")))?,
                labels_sha256: p
                    .labels_sha256
                    .ok_or_else(|| Error(format!("shard {id} lacks labels_sha256")))?,
                positions_sha256: p
                    .positions_sha256
                    .ok_or_else(|| Error(format!("shard {id} lacks positions_sha256")))?,
                class_counts: p
                    .class_counts
                    .ok_or_else(|| Error(format!("shard {id} lacks class_counts")))?,
            };
            shards.push(record);
        }
        if let Some(extra) = partial.keys().next() {
            return err(format!("manifest has shard {extra} outside workers={workers}"));
        }

        let manifest = Self {
            format,
            protocol,
            run_id: parse_number("run_id", required(&map, "run_id")?)?,
            workers,
            seed: parse_number("seed", required(&map, "seed")?)?,
            permutation_algorithm: required(&map, "permutation_algorithm")?.to_string(),
            permutation_sha256: sha256_field(&map, "permutation_sha256")?,
            source_rows: parse_number("source_rows", required(&map, "source_rows")?)?,
            copies: parse_number("copies", required(&map, "copies")?)?,
            total_rows: parse_number("total_rows", required(&map, "total_rows")?)?,
            features: parse_number("features", required(&map, "features")?)?,
            classes: parse_number("classes", required(&map, "classes")?)?,
            counts_sha256: sha256_field(&map, "counts_sha256")?,
            source_reference_sha256: sha256_field(&map, "source_reference_sha256")?,
            source_labels_sha256: sha256_field(&map, "source_labels_sha256")?,
            query_sha256: match map.get("query_sha256") {
                Some(value) => {
                    if value.len() != 64 || !value.bytes().all(|b| b.is_ascii_hexdigit()) {
                        return err("manifest query_sha256 is not a 64-character SHA-256 hex string");
                    }
                    Some(value.to_ascii_lowercase())
                }
                None => None,
            },
            shards,
        };
        manifest.validate()?;
        Ok(manifest)
    }

    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = fs::read_to_string(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        Self::from_text(&text).map_err(|e| Error(format!("{}: {e}", path.display())))
    }

    pub fn validate(&self) -> Result<()> {
        if self.format != FORMAT || self.protocol != PROTOCOL_VERSION {
            return err("manifest format or protocol mismatch");
        }
        if self.workers == 0 || self.workers > u32::MAX as usize {
            return err("manifest workers must be a positive uint32");
        }
        if self.features == 0 || self.features > u16::MAX as usize {
            return err("manifest features must be in 1..=65535");
        }
        if self.classes == 0 || self.classes > u32::MAX as usize {
            return err("manifest classes must be a positive uint32");
        }
        if self.copies == 0 {
            return err("manifest copies must be positive");
        }
        let total = self
            .source_rows
            .checked_mul(self.copies)
            .ok_or_else(|| Error("manifest total_rows overflows".into()))?;
        if total > u32::MAX as usize || total != self.total_rows {
            return err("manifest total_rows does not equal source_rows * copies");
        }
        if self.shards.len() != self.workers {
            return err("manifest shard count does not equal workers");
        }
        let mut ids = BTreeSet::new();
        let mut rows = 0usize;
        for (index, shard) in self.shards.iter().enumerate() {
            if shard.id != index || !ids.insert(shard.id) {
                return err("manifest shard ids must be exactly 0..workers");
            }
            if shard.class_counts.len() != self.classes {
                return err(format!("shard {} class_counts length does not equal classes", shard.id));
            }
            let counted = shard.class_counts.iter().try_fold(0u64, |a, &b| a.checked_add(b)).ok_or_else(|| Error("shard class count overflow".into()))?;
            if counted != shard.rows as u64 {
                return err(format!("shard {} class_counts do not sum to rows", shard.id));
            }
            rows = rows.checked_add(shard.rows).ok_or_else(|| Error("manifest rows overflow".into()))?;
            for hash in [&shard.reference_sha256, &shard.labels_sha256, &shard.positions_sha256] {
                if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return err(format!("shard {} has an invalid SHA-256", shard.id));
                }
            }
        }
        if rows != self.total_rows {
            return err("manifest shard rows do not sum to total_rows");
        }
        Ok(())
    }

    pub fn shard(&self, id: usize) -> Result<&ShardRecord> {
        self.shards.get(id).ok_or_else(|| Error(format!("shard id {id} outside 0..{}", self.workers)))
    }

    pub fn to_text(&self) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        writeln!(out, "format {FORMAT}").unwrap();
        writeln!(out, "protocol {}", self.protocol).unwrap();
        writeln!(out, "run_id {}", self.run_id).unwrap();
        writeln!(out, "workers {}", self.workers).unwrap();
        writeln!(out, "seed {}", self.seed).unwrap();
        writeln!(out, "permutation_algorithm {}", self.permutation_algorithm).unwrap();
        writeln!(out, "permutation_sha256 {}", self.permutation_sha256).unwrap();
        writeln!(out, "source_rows {}", self.source_rows).unwrap();
        writeln!(out, "copies {}", self.copies).unwrap();
        writeln!(out, "total_rows {}", self.total_rows).unwrap();
        writeln!(out, "features {}", self.features).unwrap();
        writeln!(out, "classes {}", self.classes).unwrap();
        writeln!(out, "counts_sha256 {}", self.counts_sha256).unwrap();
        writeln!(out, "source_reference_sha256 {}", self.source_reference_sha256).unwrap();
        writeln!(out, "source_labels_sha256 {}", self.source_labels_sha256).unwrap();
        if let Some(query) = &self.query_sha256 {
            writeln!(out, "query_sha256 {query}").unwrap();
        }
        for shard in &self.shards {
            writeln!(out, "shard.{}.rows {}", shard.id, shard.rows).unwrap();
            writeln!(out, "shard.{}.reference_sha256 {}", shard.id, shard.reference_sha256).unwrap();
            writeln!(out, "shard.{}.labels_sha256 {}", shard.id, shard.labels_sha256).unwrap();
            writeln!(out, "shard.{}.positions_sha256 {}", shard.id, shard.positions_sha256).unwrap();
            writeln!(
                out,
                "shard.{}.class_counts {}",
                shard.id,
                shard.class_counts.iter().map(u64::to_string).collect::<Vec<_>>().join(",")
            )
            .unwrap();
        }
        out
    }

    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        self.validate()?;
        let path = path.as_ref();
        if path.exists() {
            return err(format!("{} already exists; refusing to overwrite", path.display()));
        }
        fs::write(path, self.to_text()).map_err(|e| Error(format!("{}: {e}", path.display())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manifest() -> Manifest {
        Manifest {
            format: FORMAT.into(),
            protocol: PROTOCOL_VERSION,
            run_id: 7,
            workers: 2,
            seed: 11,
            permutation_algorithm: "splitmix64-fisher-yates-v1".into(),
            permutation_sha256: "a".repeat(64),
            source_rows: 5,
            copies: 1,
            total_rows: 5,
            features: 3,
            classes: 2,
            counts_sha256: "b".repeat(64),
            source_reference_sha256: "c".repeat(64),
            source_labels_sha256: "d".repeat(64),
            query_sha256: Some("e".repeat(64)),
            shards: vec![
                ShardRecord {
                    id: 0,
                    rows: 3,
                    reference_sha256: "1".repeat(64),
                    labels_sha256: "2".repeat(64),
                    positions_sha256: "3".repeat(64),
                    class_counts: vec![2, 1],
                },
                ShardRecord {
                    id: 1,
                    rows: 2,
                    reference_sha256: "4".repeat(64),
                    labels_sha256: "5".repeat(64),
                    positions_sha256: "6".repeat(64),
                    class_counts: vec![1, 1],
                },
            ],
        }
    }

    #[test]
    fn roundtrip_and_rejections() {
        let m = manifest();
        assert_eq!(Manifest::from_text(&m.to_text()).unwrap(), m);
        let mut bad = m.clone();
        bad.shards[0].class_counts[0] = 3;
        assert!(bad.validate().is_err());
        let mut bad = m;
        bad.total_rows = 4;
        assert!(bad.validate().is_err());
    }
}

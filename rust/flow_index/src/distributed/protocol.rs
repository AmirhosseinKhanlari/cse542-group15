//! Small versioned, length-prefixed TCP envelope.
//!
//! The hot path uses one persistent connection per worker. Every frame is bounded before its
//! payload is allocated; malformed, stale, duplicate or incomplete frames are rejected rather than
//! retried or partially merged.

use std::io::{Read, Write};

use crate::error::{err, Error, Result};

pub const MAGIC: [u8; 4] = *b"FIDX";
pub const VERSION: u16 = 1;
pub const HEADER_SIZE: usize = 40;
pub const MAX_CONFIGS: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    Ready = 1,
    Query = 2,
    Summary = 3,
    Error = 4,
    Shutdown = 5,
}

impl Kind {
    fn parse(value: u8) -> Result<Self> {
        match value {
            1 => Ok(Kind::Ready),
            2 => Ok(Kind::Query),
            3 => Ok(Kind::Summary),
            4 => Ok(Kind::Error),
            5 => Ok(Kind::Shutdown),
            _ => err(format!("unknown envelope kind {value}")),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Envelope {
    pub kind: Kind,
    pub run_id: u64,
    pub shard_id: u32,
    pub workers: u32,
    pub batch_id: u64,
    pub item_count: u32,
    pub payload: Vec<u8>,
}

impl Envelope {
    pub fn new(kind: Kind, run_id: u64, shard_id: u32, workers: u32, batch_id: u64, item_count: u32, payload: Vec<u8>) -> Self {
        Self { kind, run_id, shard_id, workers, batch_id, item_count, payload }
    }

    pub fn header(&self) -> Result<[u8; HEADER_SIZE]> {
        let mut h = [0u8; HEADER_SIZE];
        h[..4].copy_from_slice(&MAGIC);
        h[4..6].copy_from_slice(&VERSION.to_le_bytes());
        h[6] = self.kind as u8;
        h[7] = 0; // flags/reserved
        h[8..16].copy_from_slice(&self.run_id.to_le_bytes());
        h[16..20].copy_from_slice(&self.shard_id.to_le_bytes());
        h[20..24].copy_from_slice(&self.workers.to_le_bytes());
        h[24..32].copy_from_slice(&self.batch_id.to_le_bytes());
        h[32..36].copy_from_slice(&self.item_count.to_le_bytes());
        let len = u32::try_from(self.payload.len()).map_err(|_| Error("payload exceeds uint32".into()))?;
        h[36..40].copy_from_slice(&len.to_le_bytes());
        Ok(h)
    }

    #[cfg(test)]
    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_SIZE + self.payload.len());
        out.extend_from_slice(&self.header().unwrap());
        out.extend_from_slice(&self.payload);
        out
    }

    fn decode_header(h: &[u8; HEADER_SIZE]) -> Result<Self> {
        if h[..4] != MAGIC {
            return err("bad envelope magic");
        }
        if u16::from_le_bytes([h[4], h[5]]) != VERSION {
            return err("unsupported envelope version");
        }
        if h[7] != 0 {
            return err("nonzero envelope flags");
        }
        Ok(Self {
            kind: Kind::parse(h[6])?,
            run_id: u64::from_le_bytes(h[8..16].try_into().expect("8 bytes")),
            shard_id: u32::from_le_bytes(h[16..20].try_into().expect("4 bytes")),
            workers: u32::from_le_bytes(h[20..24].try_into().expect("4 bytes")),
            batch_id: u64::from_le_bytes(h[24..32].try_into().expect("8 bytes")),
            item_count: u32::from_le_bytes(h[32..36].try_into().expect("4 bytes")),
            payload: Vec::new(),
        })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub max_payload: usize,
    pub max_batch: usize,
    pub max_frame: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self { max_payload: 64 << 20, max_batch: 4096, max_frame: 32 << 20 }
    }
}

pub fn read_envelope<R: Read>(reader: &mut R, limits: Limits) -> Result<Envelope> {
    let mut header = [0u8; HEADER_SIZE];
    reader.read_exact(&mut header).map_err(|e| Error(format!("reading envelope header: {e}")))?;
    let mut envelope = Envelope::decode_header(&header)?;
    let length = u32::from_le_bytes(header[36..40].try_into().expect("4 bytes")) as usize;
    if length > limits.max_payload {
        return err(format!("envelope payload {length} exceeds limit {}", limits.max_payload));
    }
    envelope.payload.resize(length, 0);
    reader.read_exact(&mut envelope.payload).map_err(|e| Error(format!("reading envelope payload: {e}")))?;
    Ok(envelope)
}

pub fn write_envelope<W: Write>(writer: &mut W, envelope: &Envelope) -> Result<()> {
    write_for_shard(writer, envelope, envelope.shard_id)
}

/// Borrow the identical query bytes on each link; only the destination differs.
pub(super) fn write_for_shard<W: Write>(writer: &mut W, envelope: &Envelope, shard: u32) -> Result<()> {
    let mut header = envelope.header()?;
    header[16..20].copy_from_slice(&shard.to_le_bytes());
    writer.write_all(&header).map_err(|e| Error(format!("writing envelope header: {e}")))?;
    writer.write_all(&envelope.payload).map_err(|e| Error(format!("writing envelope payload: {e}")))?;
    writer.flush().map_err(|e| Error(format!("flushing envelope: {e}")))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryPayload {
    pub configs: Vec<(i64, i64)>,
    pub npy: Vec<u8>,
}

pub fn encode_query(configs: &[(i64, i64)], npy: &[u8]) -> Result<Vec<u8>> {
    if configs.is_empty() || configs.len() > MAX_CONFIGS {
        return err("query payload needs 1..=4096 configurations");
    }
    let mut out = Vec::with_capacity(4 + configs.len() * 16 + 4 + npy.len());
    out.extend_from_slice(&(configs.len() as u32).to_le_bytes());
    for &(k, radius) in configs {
        out.extend_from_slice(&k.to_le_bytes());
        out.extend_from_slice(&radius.to_le_bytes());
    }
    let length = u32::try_from(npy.len()).map_err(|_| Error("query npy payload too large".into()))?;
    out.extend_from_slice(&length.to_le_bytes());
    out.extend_from_slice(npy);
    Ok(out)
}

pub fn decode_query(payload: &[u8], limits: Limits) -> Result<QueryPayload> {
    let mut pos = 0usize;
    let count = read_u32(payload, &mut pos, "configuration count")? as usize;
    if count == 0 || count > MAX_CONFIGS {
        return err("query configuration count outside 1..=4096");
    }
    let mut configs = Vec::with_capacity(count);
    for _ in 0..count {
        let k = read_i64(payload, &mut pos, "configuration k")?;
        let radius = read_i64(payload, &mut pos, "configuration radius")?;
        if k <= 0 || k > u32::MAX as i64 {
            return err("configuration k must be a positive uint32");
        }
        configs.push((k, radius));
    }
    let length = read_u32(payload, &mut pos, "query npy length")? as usize;
    if length > limits.max_payload || pos.checked_add(length) != Some(payload.len()) {
        return err("invalid query npy length or trailing bytes");
    }
    Ok(QueryPayload { configs, npy: payload[pos..].to_vec() })
}

pub fn encode_summary(frame: &[u8], metrics: &str) -> Result<Vec<u8>> {
    let frame_len = u32::try_from(frame.len()).map_err(|_| Error("summary frame too large".into()))?;
    let metrics_len = u32::try_from(metrics.len()).map_err(|_| Error("summary metrics too large".into()))?;
    let mut out = Vec::with_capacity(8 + frame.len() + metrics.len());
    out.extend_from_slice(&frame_len.to_le_bytes());
    out.extend_from_slice(frame);
    out.extend_from_slice(&metrics_len.to_le_bytes());
    out.extend_from_slice(metrics.as_bytes());
    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SummaryPayload {
    pub frame: Vec<u8>,
    pub metrics: String,
}

pub fn decode_summary(payload: &[u8], limits: Limits) -> Result<SummaryPayload> {
    let mut pos = 0usize;
    let frame_len = read_u32(payload, &mut pos, "summary frame length")? as usize;
    if frame_len > limits.max_frame || frame_len > payload.len() - pos {
        return err("summary frame exceeds its negotiated limit");
    }
    let frame = payload[pos..pos + frame_len].to_vec();
    pos += frame_len;
    let metrics_len = read_u32(payload, &mut pos, "summary metrics length")? as usize;
    if pos.checked_add(metrics_len) != Some(payload.len()) {
        return err("invalid summary metrics length or trailing bytes");
    }
    let metrics = std::str::from_utf8(&payload[pos..])
        .map_err(|_| Error("summary metrics are not UTF-8".into()))?
        .to_string();
    Ok(SummaryPayload { frame, metrics })
}

fn read_u32(payload: &[u8], pos: &mut usize, what: &str) -> Result<u32> {
    let end = pos.checked_add(4).ok_or_else(|| Error(format!("{what} overflow")))?;
    let bytes = payload.get(*pos..end).ok_or_else(|| Error(format!("truncated {what}")))?;
    *pos = end;
    Ok(u32::from_le_bytes(bytes.try_into().expect("4 bytes")))
}

fn read_i64(payload: &[u8], pos: &mut usize, what: &str) -> Result<i64> {
    let end = pos.checked_add(8).ok_or_else(|| Error(format!("{what} overflow")))?;
    let bytes = payload.get(*pos..end).ok_or_else(|| Error(format!("truncated {what}")))?;
    *pos = end;
    Ok(i64::from_le_bytes(bytes.try_into().expect("8 bytes")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn envelope_roundtrip_and_limits() {
        let envelope = Envelope::new(Kind::Query, 7, 2, 4, 9, 3, vec![1, 2, 3]);
        let bytes = envelope.encode();
        let decoded = read_envelope(&mut Cursor::new(bytes.clone()), Limits::default()).unwrap();
        assert_eq!(decoded, envelope);
        let mut bad = bytes;
        bad[0] = b'X';
        assert!(read_envelope(&mut Cursor::new(bad), Limits::default()).is_err());
        let tight = Limits { max_payload: 2, ..Limits::default() };
        assert!(read_envelope(&mut Cursor::new(envelope.encode()), tight).is_err());
        assert!(read_envelope(&mut Cursor::new(&envelope.encode()[..10]), Limits::default()).is_err());
    }

    #[test]
    fn query_and_summary_roundtrip() {
        let payload = encode_query(&[(1, 5), (1000, 57)], b"npy").unwrap();
        let q = decode_query(&payload, Limits::default()).unwrap();
        assert_eq!(q.configs, vec![(1, 5), (1000, 57)]);
        assert_eq!(q.npy, b"npy");
        assert!(decode_query(&payload[..payload.len() - 1], Limits::default()).is_err());

        let summary = encode_summary(b"frame", "build_ns 1\n").unwrap();
        let s = decode_summary(&summary, Limits::default()).unwrap();
        assert_eq!(s.frame, b"frame");
        assert_eq!(s.metrics, "build_ns 1\n");
        assert!(decode_summary(&summary[..summary.len() - 1], Limits::default()).is_err());
        assert!(decode_summary(&100u32.to_le_bytes(), Limits::default()).is_err());
    }
}

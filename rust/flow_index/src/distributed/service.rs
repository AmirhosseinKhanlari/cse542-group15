//! Persistent worker and coordinator.
//!
//! The worker builds exactly one local index, then serves ordered summary frames over one
//! persistent TCP connection. The coordinator never receives or scans reference rows: it merges
//! TOP1 summaries with `TopK::merge`, or adds HST1 cells before extracting votes.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use crate::arrays::ArrayRef;
use crate::bitmap_knn::BitmapKnnIndex;
use crate::error::{err, Error, Result};
use crate::knn::{Histogram, KnnIndex, Method, RetrievalStats, TopK, Votes};
use crate::knn_wire::Frame;
use crate::mantis::{self, BuildSpec, Grouping, IndexFile, Layout, Mode, CHUNK_ROWS};
use crate::npy::{self, Npy};
use crate::stream::NpyRows;
use crate::weighted_knn::WeightedKnnIndex;
use crate::sha256;
use crate::with_matrix;

use super::manifest::{Manifest, ShardRecord};
use super::protocol::{
    decode_query, decode_summary, encode_query, encode_summary, read_envelope, write_envelope, Envelope, Kind, Limits,
    HEADER_SIZE,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    PackedPartition,
    PackedHistogram,
    BitmapHistogram,
    ColorBitmapHistogram,
    /// Experimental: C with opt-in k-aware extraction (`BitmapKnnIndex::histogram_kstop`).
    BitmapHistogramKstop,
    /// Experimental: D with opt-in k-aware extraction.
    ColorBitmapHistogramKstop,
    /// Experimental: B over distinct vectors with per-class multiplicities (`WeightedKnnIndex`).
    WeightedHistogram,
    /// Experimental: Mantis plain-bitmap index file (`mantis::IndexFile`, `Layout::Plain`, `Grouping::Tokens`) built
    /// by the worker from its staged shard and queried with `IndexView::histogram_kstop_batched`. Its k-stop cells
    /// equal Ck's, so it travels as the same vote-sufficient HST1 frame and the coordinator merge is unchanged.
    MantisBitmap,
}

/// Queries per `histogram_kstop_batched` call inside each 32-query summary block (E-A1 used batch 8).
const MANTIS_BATCH: usize = 8;

impl Backend {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "A" | "a" | "partition" | "packed-partition" => Ok(Backend::PackedPartition),
            "B" | "b" | "histogram" | "packed-histogram" => Ok(Backend::PackedHistogram),
            "C" | "c" | "bitmap" | "bitmap-histogram" => Ok(Backend::BitmapHistogram),
            "D" | "d" | "color" | "color-bitmap" | "color-bitmap-histogram" => Ok(Backend::ColorBitmapHistogram),
            "Ck" | "ck" | "bitmap-kstop" | "bitmap-histogram-kstop" => Ok(Backend::BitmapHistogramKstop),
            "Dk" | "dk" | "color-bitmap-kstop" | "color-bitmap-histogram-kstop" => Ok(Backend::ColorBitmapHistogramKstop),
            "Bw" | "bw" | "weighted" | "weighted-histogram" => Ok(Backend::WeightedHistogram),
            "Mt" | "mt" | "mantis-bitmap" => Ok(Backend::MantisBitmap),
            _ => err(format!("unknown backend {value} (expected A, B, C, D, Ck, Dk, Bw or Mt)")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Backend::PackedPartition => "A",
            Backend::PackedHistogram => "B",
            Backend::BitmapHistogram => "C",
            Backend::ColorBitmapHistogram => "D",
            Backend::BitmapHistogramKstop => "Ck",
            Backend::ColorBitmapHistogramKstop => "Dk",
            Backend::WeightedHistogram => "Bw",
            Backend::MantisBitmap => "Mt",
        }
    }

    pub fn is_partition(self) -> bool {
        self == Backend::PackedPartition
    }

    pub fn color(self) -> bool {
        matches!(self, Backend::ColorBitmapHistogram | Backend::ColorBitmapHistogramKstop)
    }

    pub fn kstop(self) -> bool {
        matches!(self, Backend::BitmapHistogramKstop | Backend::ColorBitmapHistogramKstop)
    }
}

#[derive(Debug, Clone)]
pub struct WorkerOptions {
    pub manifest: PathBuf,
    pub shard_root: PathBuf,
    pub shard_id: usize,
    pub backend: Backend,
    pub listen: String,
    pub port_file: Option<PathBuf>,
    pub limits: Limits,
    pub read_timeout: Duration,
    pub write_timeout: Duration,
    /// Mantis backend only: heap (read the index file) or mmap (map it read-only).
    pub mantis_mode: Mode,
}

#[derive(Debug, Clone)]
pub struct CoordinatorOptions {
    pub manifest: PathBuf,
    pub queries: PathBuf,
    pub endpoints: Vec<String>,
    pub backend: Backend,
    pub configs: Vec<(i64, i64)>,
    pub out: PathBuf,
    pub metrics_out: Option<PathBuf>,
    /// HST1 backends only: also publish the merged class-by-distance cells, int64 `[queries, classes, radius + 1]`
    /// (exact up to every sent configuration's cutoff; d1, tie counts and top-k distance multisets derive from it).
    pub cells_out: Option<PathBuf>,
    pub batch_size: usize,
    pub limits: Limits,
    pub connect_timeout: Duration,
    pub read_timeout: Duration,
    pub write_timeout: Duration,
}

#[derive(Debug, Clone)]
pub struct DirectOptions {
    pub batch_size: usize,
    pub metrics_out: Option<PathBuf>,
    pub reference: PathBuf,
    pub labels: PathBuf,
    pub counts: PathBuf,
    pub queries: PathBuf,
    pub backend: Backend,
    pub classes: Option<usize>,
    pub configs: Vec<(i64, i64)>,
    pub out: PathBuf,
    /// Mantis backend only.
    pub mantis_mode: Mode,
}

#[derive(Debug, Clone)]
pub struct CoordinatorReport {
    pub batch_ns: Vec<u64>,
    pub index_bytes: Vec<usize>,
    pub backend: &'static str,
    pub workers: usize,
    pub queries: usize,
    pub configurations: usize,
    pub batches: usize,
    pub startup_ns: u64,
    pub serialize_ns: u64,
    pub deserialize_ns: u64,
    pub reduce_ns: u64,
    pub end_to_end_ns: u64,
    pub request_bytes: u64,
    pub response_bytes: u64,
    pub worker_compute_ns: u64,
    pub worker_encode_ns: u64,
    pub worker_build_ns: Vec<u64>,
    pub worker_rows: Vec<usize>,
    /// Query-time compute per shard, summed over batches (the stragglers behind `worker_compute_ns`).
    pub worker_shard_compute_ns: Vec<u64>,
}

impl CoordinatorReport {
    fn write(&self, path: &Path) -> Result<()> {
        if path.exists() {
            return err(format!("{} already exists; refusing to overwrite", path.display()));
        }
        let elapsed = self.end_to_end_ns.max(1) as f64 / 1e9;
        let mut text = String::new();
        use std::fmt::Write as _;
        writeln!(text, "backend {}", self.backend).unwrap();
        writeln!(text, "workers {}", self.workers).unwrap();
        writeln!(text, "queries {}", self.queries).unwrap();
        writeln!(text, "configurations {}", self.configurations).unwrap();
        writeln!(text, "batches {}", self.batches).unwrap();
        writeln!(text, "startup_ns {}", self.startup_ns).unwrap();
        writeln!(text, "serialize_ns {}", self.serialize_ns).unwrap();
        writeln!(text, "deserialize_ns {}", self.deserialize_ns).unwrap();
        writeln!(text, "reduce_ns {}", self.reduce_ns).unwrap();
        writeln!(text, "end_to_end_ns {}", self.end_to_end_ns).unwrap();
        writeln!(text, "request_bytes {}", self.request_bytes).unwrap();
        writeln!(text, "response_bytes {}", self.response_bytes).unwrap();
        writeln!(text, "worker_compute_ns {}", self.worker_compute_ns).unwrap();
        writeln!(text, "worker_encode_ns {}", self.worker_encode_ns).unwrap();
        writeln!(text, "batch_ns {}", self.batch_ns.iter().map(u64::to_string).collect::<Vec<_>>().join(",")).unwrap();
        for (id, bytes) in self.index_bytes.iter().enumerate() {
            writeln!(text, "worker.{id}.index_bytes {bytes}").unwrap();
        }
        writeln!(text, "throughput_qps {:.6}", self.queries as f64 / elapsed).unwrap();
        for (id, ns) in self.worker_build_ns.iter().enumerate() {
            writeln!(text, "worker.{id}.build_ns {ns}").unwrap();
        }
        for (id, rows) in self.worker_rows.iter().enumerate() {
            writeln!(text, "worker.{id}.rows {rows}").unwrap();
        }
        for (id, ns) in self.worker_shard_compute_ns.iter().enumerate() {
            writeln!(text, "worker.{id}.compute_ns {ns}").unwrap();
        }
        fs::File::create_new(path)?.write_all(text.as_bytes()).map_err(Error::from)
    }
}

fn parse_fields(text: &str) -> Result<BTreeMap<String, String>> {
    let mut fields = BTreeMap::new();
    for line in text.lines() {
        let (k, v) = line.split_once(' ').ok_or_else(|| Error("bad metadata field".into()))?;
        if fields.insert(k.into(), v.into()).is_some() { return err(format!("duplicate field {k}")); }
    }
    Ok(fields)
}

fn field<'a>(map: &'a BTreeMap<String, String>, key: &str) -> Result<&'a str> {
    map.get(key).map(String::as_str).ok_or_else(|| Error(format!("missing {key} in worker metadata")))
}

fn number<T: std::str::FromStr>(map: &BTreeMap<String, String>, key: &str) -> Result<T> {
    field(map, key)?.parse().map_err(|_| Error(format!("invalid {key} in worker metadata")))
}

fn validate_configs(configs: &[(i64, i64)]) -> Result<()> {
    if configs.is_empty() || configs.len() > super::protocol::MAX_CONFIGS {
        return err("expected 1..=4096 (k, radius) configurations");
    }
    for &(k, _) in configs {
        if k <= 0 || k > u32::MAX as i64 {
            return err("configuration k must be a positive uint32");
        }
    }
    Ok(())
}

fn summary_k(configs: &[(i64, i64)]) -> Result<u32> {
    let max = configs.iter().map(|&(k, _)| k).max().ok_or_else(|| Error("no configurations".into()))?;
    if max <= 0 {
        return err("configuration k must be a positive uint32");
    }
    u32::try_from(max).map_err(|_| Error("configuration k exceeds uint32".into()))
}

fn summary_radius(configs: &[(i64, i64)], features: usize) -> i32 {
    let max = configs.iter().map(|&(_, r)| r.min(features as i64)).max().unwrap_or(0);
    max.max(0) as i32
}

fn hist_cells(hist: &Histogram, rows: usize) -> Result<Vec<u32>> {
    let width = hist.max_distance + 1;
    if hist.queries.checked_mul(hist.classes).and_then(|n| n.checked_mul(width)) != Some(hist.counts.len()) {
        return err("local histogram shape does not match its dimensions");
    }
    let mut out = Vec::with_capacity(hist.counts.len());
    for q in 0..hist.queries {
        let mut total = 0u64;
        for c in 0..hist.classes {
            for d in 0..width {
                let value = hist.counts[(q * hist.classes + c) * width + d];
                total = total.checked_add(value).ok_or_else(|| Error("local histogram sum overflow".into()))?;
                out.push(u32::try_from(value).map_err(|_| Error("local histogram cell exceeds uint32".into()))?);
            }
        }
        if total > rows as u64 {
            return err("local histogram exceeds shard population");
        }
    }
    Ok(out)
}

/// A worker-built Mantis plain-bitmap index file; the file is removed when the index is dropped.
struct MantisIndex {
    file: IndexFile,
    _scratch: MantisScratch,
}

// Exclusively reserve the directory before calling the streaming writers (which can truncate files).
// On a failed build or normal shutdown, remove only our own two files.
struct MantisScratch(PathBuf);

impl Drop for MantisScratch {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.0.join("labels.npy"));
        let _ = fs::remove_file(self.0.join("plain-tokens.idx"));
        let _ = fs::remove_dir(&self.0);
    }
}

/// Stream-build a `Layout::Plain` / `Grouping::Tokens` Mantis index from a verified reference npy, then open it and
/// check its header against the expected shape. Labels are written as an int64 scratch copy (staged labels keep their
/// source dtype, e.g. uint8, but the Mantis streaming reader requires `<i8`). Scratch paths must not exist.
fn build_mantis(
    reference: &Path,
    labels: &[i64],
    counts: &[i64],
    classes: usize,
    rows: usize,
    features: usize,
    stem: &Path,
    mode: Mode,
) -> Result<MantisIndex> {
    if labels.len() != rows {
        return err("Mantis labels do not match the shard rows");
    }
    fs::create_dir(stem)?;
    let scratch = MantisScratch(stem.to_owned());
    let labels_path = stem.join("labels.npy");
    let index_path = stem.join("plain-tokens.idx");
    npy::write(&labels_path, &Npy::from_array(&[rows], ArrayRef::I64(labels)))?;
    mantis::build(&BuildSpec {
        reference,
        labels: Some(&labels_path),
        counts,
        classes,
        layout: Layout::Plain,
        grouping: Grouping::Tokens,
        chunk_rows: CHUNK_ROWS,
        out: &index_path,
    })?;
    fs::remove_file(labels_path)?;
    let open_start = Instant::now();
    let file = IndexFile::open(&index_path, mode)?;
    eprintln!("mantis_index_open_ns {}", open_start.elapsed().as_nanos());
    let index = MantisIndex { file, _scratch: scratch };
    let f = &index.file;
    if f.layout != Layout::Plain || f.grouping != Grouping::Tokens || f.rows != rows || f.features != features || f.classes != classes {
        return err("Mantis index header does not match the shard");
    }
    Ok(index)
}

/// SHA-256 of a file without loading it, plus its npy shape from the header (the Mantis path streams the reference).
fn checked_streamed(path: &Path, hash: &str, rows: usize, cols: usize) -> Result<()> {
    if sha256::file(path)? != hash { return err(format!("{} SHA-256 mismatch", path.display())); }
    let header = NpyRows::open(path)?;
    if header.rows != rows || header.cols != cols { return err(format!("{} shape mismatch", path.display())); }
    Ok(())
}

enum LocalIndex {
    Partition(KnnIndex),
    PackedHistogram(KnnIndex),
    /// The flag selects the opt-in k-aware extraction.
    Bitmap(BitmapKnnIndex, bool),
    Weighted(WeightedKnnIndex),
    Mantis(MantisIndex),
}

impl LocalIndex {
    fn build(reference: npy::AnyMatrix, counts: Vec<i64>, labels: Vec<i64>, classes: usize, backend: Backend) -> Result<Self> {
        match backend {
            Backend::PackedPartition | Backend::PackedHistogram => {
                let index = with_matrix!(&reference, |m| KnnIndex::new(m, &counts, &labels, Some(classes as u64), 32, 2048, 4096))?;
                Ok(if backend.is_partition() { Self::Partition(index) } else { Self::PackedHistogram(index) })
            }
            Backend::WeightedHistogram => {
                Ok(Self::Weighted(with_matrix!(&reference, |m| WeightedKnnIndex::new(m, &counts, &labels, classes))?))
            }
            Backend::MantisBitmap => err("the Mantis backend builds from the reference file, not a decoded matrix"),
            _ => Ok(Self::Bitmap(
                with_matrix!(&reference, |m| BitmapKnnIndex::new(m, &counts, &labels, classes, backend.color()))?,
                backend.kstop(),
            )),
        }
    }

    fn persistent_bytes(&self) -> usize {
        match self {
            LocalIndex::Partition(i) | LocalIndex::PackedHistogram(i) => i.persistent_bytes(),
            LocalIndex::Bitmap(i, _) => i.persistent_bytes(),
            LocalIndex::Weighted(i) => i.persistent_bytes(),
            LocalIndex::Mantis(i) => i.file.file_bytes,
        }
    }

    /// Bitmap posting groups (tokens or colors); 0 for the packed arms.
    fn posting_groups(&self) -> usize {
        match self {
            LocalIndex::Bitmap(i, _) => i.posting_groups(),
            LocalIndex::Mantis(i) => i.file.groups,
            _ => 0,
        }
    }

    /// Distinct scanned rows for the weighted arm; 0 otherwise.
    fn distinct_rows(&self) -> usize {
        match self {
            LocalIndex::Weighted(i) => i.distinct_rows(),
            _ => 0,
        }
    }

    fn summarize(
        &mut self,
        queries: &Npy,
        configs: &[(i64, i64)],
        features: usize,
        classes: usize,
        rows: usize,
        backend: Backend,
        limits: Limits,
    ) -> Result<(Vec<u8>, String)> {
        if queries.shape.len() != 2 || queries.shape[1] != features {
            return err("query npy must be a 2-D matrix with the reference feature count");
        }
        let query_rows = queries.shape[0];
        let k = summary_k(configs)?;
        let radius = summary_radius(configs, features);
        let frame = Frame {
            queries: u32::try_from(query_rows).map_err(|_| Error("query batch exceeds uint32".into()))?,
            classes: u32::try_from(classes).map_err(|_| Error("class count exceeds uint32".into()))?,
            rows: u32::try_from(rows).map_err(|_| Error("shard rows exceed uint32".into()))?,
            k: if backend.is_partition() { k } else { 0 },
            radius,
        };
        check_decoded_size(&frame, limits)?;
        let matrix = queries.to_matrix()?;
        let compute_start = Instant::now();
        let mut frame_bytes = frame.header().to_vec();
        let mut encode_ns = 0;
        with_matrix!(&matrix, |q| {
            for start in (0..query_rows).step_by(32) {
                let block = q.slice_rows(start, (start + 32).min(query_rows));
                let part = Frame { queries: block.rows() as u32, ..frame };
                let encode_start;
                let bytes = match self {
                    LocalIndex::Partition(index) => {
                        let tops = index.partition_summaries(block, k, radius as i64)?;
                        encode_start = Instant::now();
                        part.pack_top(&tops)?
                    }
                    LocalIndex::PackedHistogram(index) => {
                        let hist = index.histogram(block, Some(radius as i64))?;
                        encode_start = Instant::now();
                        part.pack_hist(&hist_cells(&hist, rows)?)?
                    }
                    LocalIndex::Bitmap(index, kstop) => {
                        // A k-stop histogram is vote-sufficient: the coordinator's sum stays exact.
                        let hist = if *kstop { index.histogram_kstop(block, configs, None)? } else { index.histogram(block, radius as usize)? };
                        encode_start = Instant::now();
                        part.pack_hist(&hist_cells(&hist, rows)?)?
                    }
                    LocalIndex::Weighted(index) => {
                        let hist = index.histogram(block, radius as usize)?;
                        encode_start = Instant::now();
                        part.pack_hist(&hist_cells(&hist, rows)?)?
                    }
                    LocalIndex::Mantis(index) => {
                        // Equal to Ck's k-stop cells (tests/mantis.rs), so the same exact HST1 sum applies.
                        let hist = index.file.view().histogram_kstop_batched(block, configs, None, MANTIS_BATCH)?;
                        encode_start = Instant::now();
                        part.pack_hist(&hist_cells(&hist, rows)?)?
                    }
                };
                // The existing codecs encode each query independently after one fixed header.
                let body = &bytes[crate::knn_wire::HEADER_SIZE..];
                if frame_bytes.len() + body.len() > limits.max_frame { return err("batch exceeds max-frame"); }
                frame_bytes.extend_from_slice(body);
                encode_ns += encode_start.elapsed().as_nanos() as u64;
            }
        });
        let compute_ns = compute_start.elapsed().as_nanos() as u64 - encode_ns;
        let metrics = format!(
            "backend {}\nqueries {query_rows}\nconfigs {}\nsummary_k {k}\nsummary_radius {radius}\ncompute_ns {compute_ns}\nencode_ns {encode_ns}\nframe_bytes {}\n",
            backend.name(),
            configs.len(),
            frame_bytes.len()
        );
        Ok((frame_bytes, metrics))
    }
}

struct LoadedShard {
    manifest: Manifest,
    shard: ShardRecord,
    index: LocalIndex,
    build_ns: u64,
    persistent_bytes: usize,
    posting_groups: usize,
    distinct_rows: usize,
}

fn checked_input(path: &Path, hash: &str, shape: &[usize]) -> Result<Npy> {
    let bytes = fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    if sha256::hex(&bytes) != hash { return err(format!("{} SHA-256 mismatch", path.display())); }
    let array = npy::parse(&bytes)?;
    if array.shape != shape { return err(format!("{} shape mismatch", path.display())); }
    Ok(array)
}

fn load_shard(options: &WorkerOptions) -> Result<LoadedShard> {
    let manifest = Manifest::read(&options.manifest)?;
    let shard = manifest.shard(options.shard_id)?.clone();
    let dir = options.shard_root.join(format!("worker-{:04}", options.shard_id));
    let reference_path = dir.join("reference.npy");
    let labels_path = dir.join("labels.npy");
    let counts_path = dir.join("counts.npy");
    let positions_path = dir.join("positions.npy");
    checked_input(&positions_path, &shard.positions_sha256, &[shard.rows])?;
    let reference = if options.backend == Backend::MantisBitmap {
        checked_streamed(&reference_path, &shard.reference_sha256, shard.rows, manifest.features)?;
        None
    } else {
        Some(checked_input(&reference_path, &shard.reference_sha256, &[shard.rows, manifest.features])?.to_matrix()?)
    };
    let labels = checked_input(&labels_path, &shard.labels_sha256, &[shard.rows])?.to_i64()?;
    let counts = checked_input(&counts_path, &manifest.counts_sha256, &[manifest.features])?.to_i64()?;
    if labels.iter().any(|&y| y < 0 || y as u64 >= manifest.classes as u64) {
        return err("shard label outside the global class vocabulary");
    }
    let mut class_counts = vec![0u64; manifest.classes];
    for &label in &labels { class_counts[label as usize] += 1; }
    if class_counts != shard.class_counts { return err("shard class counts mismatch"); }
    let build_start = Instant::now();
    let index = match reference {
        Some(reference) => LocalIndex::build(reference, counts, labels, manifest.classes, options.backend)?,
        None => LocalIndex::Mantis(build_mantis(
            &reference_path,
            &labels,
            &counts,
            manifest.classes,
            shard.rows,
            manifest.features,
            &dir.join(format!("mantis-{}", std::process::id())),
            options.mantis_mode,
        )?),
    };
    let (persistent_bytes, posting_groups, distinct_rows) = (index.persistent_bytes(), index.posting_groups(), index.distinct_rows());
    let build_ns = build_start.elapsed().as_nanos() as u64;
    Ok(LoadedShard { manifest, shard, index, build_ns, persistent_bytes, posting_groups, distinct_rows })
}

fn configure_stream(stream: &TcpStream, read: Duration, write: Duration) -> Result<()> {
    stream.set_nodelay(true).map_err(Error::from)?;
    stream.set_read_timeout(Some(read)).map_err(Error::from)?;
    stream.set_write_timeout(Some(write)).map_err(Error::from)?;
    Ok(())
}

fn send_error(stream: &mut TcpStream, run_id: u64, shard_id: u32, workers: u32, message: &str) {
    let payload = message.as_bytes().to_vec();
    let envelope = Envelope::new(Kind::Error, run_id, shard_id, workers, 0, 0, payload);
    let _ = write_envelope(stream, &envelope);
}

fn ready_text(loaded: &LoadedShard, backend: Backend) -> String {
    format!(
        "backend {}\nrows {}\nfeatures {}\nclasses {}\ncounts_sha256 {}\nlabels_sha256 {}\nreference_sha256 {}\npositions_sha256 {}\npermutation_sha256 {}\npersistent_bytes {}\nposting_groups {}\ndistinct_rows {}\nbuild_ns {}\npid {}\n",
        backend.name(),
        loaded.shard.rows,
        loaded.manifest.features,
        loaded.manifest.classes,
        loaded.manifest.counts_sha256,
        loaded.shard.labels_sha256,
        loaded.shard.reference_sha256,
        loaded.shard.positions_sha256,
        loaded.manifest.permutation_sha256,
        loaded.persistent_bytes,
        loaded.posting_groups,
        loaded.distinct_rows,
        loaded.build_ns,
        std::process::id(),
    )
}

fn serve_worker(mut stream: TcpStream, loaded: &mut LoadedShard, options: &WorkerOptions) -> Result<()> {
    configure_stream(&stream, options.read_timeout, options.write_timeout)?;
    let workers = u32::try_from(loaded.manifest.workers).map_err(|_| Error("worker count exceeds uint32".into()))?;
    let shard_id = u32::try_from(options.shard_id).map_err(|_| Error("shard id exceeds uint32".into()))?;
    let ready = Envelope::new(
        Kind::Ready,
        loaded.manifest.run_id,
        shard_id,
        workers,
        0,
        0,
        format!("{}manifest_sha256 {}\nmax_payload {}\nmax_frame {}\nmax_batch {}\n", ready_text(loaded, options.backend),
            sha256::hex(loaded.manifest.to_text().as_bytes()), options.limits.max_payload, options.limits.max_frame, options.limits.max_batch).into_bytes(),
    );
    write_envelope(&mut stream, &ready)?;

    let mut next_batch = 1;
    loop {
        let envelope = match read_envelope(&mut stream, options.limits) {
            Ok(envelope) => envelope,
            Err(error) => {
                send_error(&mut stream, loaded.manifest.run_id, shard_id, workers, &error.to_string());
                return Err(error);
            }
        };
        if envelope.run_id != loaded.manifest.run_id
            || envelope.shard_id != shard_id
            || envelope.workers != workers
            || envelope.batch_id != next_batch
        {
            let error = Error("worker received a stale or wrong run/shard envelope".into());
            send_error(&mut stream, loaded.manifest.run_id, shard_id, workers, &error.to_string());
            return Err(error);
        }
        match envelope.kind {
            Kind::Query => {
                if envelope.item_count as usize > options.limits.max_batch {
                    let error = Error("query batch exceeds the negotiated maximum".into());
                    send_error(&mut stream, loaded.manifest.run_id, shard_id, workers, &error.to_string());
                    return Err(error);
                }
                let result = (|| {
                    let query = decode_query(&envelope.payload, options.limits)?;
                    let npy = npy::parse(&query.npy)?;
                    if npy.shape.len() != 2 || npy.shape[0] != envelope.item_count as usize {
                        return err("query npy shape does not match envelope item_count");
                    }
                    let (frame, metrics) = loaded.index.summarize(
                        &npy,
                        &query.configs,
                        loaded.manifest.features,
                        loaded.manifest.classes,
                        loaded.shard.rows,
                        options.backend,
                        options.limits,
                    )?;
                    if frame.len() > options.limits.max_frame { return err("summary frame too large"); }
                    Ok((frame, metrics))
                })();
                match result {
                    Ok((frame, metrics)) => {
                        let payload = encode_summary(&frame, &metrics)?;
                        if payload.len() > options.limits.max_payload { return err("summary payload too large"); }
                        let response = Envelope::new(
                            Kind::Summary,
                            loaded.manifest.run_id,
                            shard_id,
                            workers,
                            envelope.batch_id,
                            envelope.item_count,
                            payload,
                        );
                        write_envelope(&mut stream, &response)?;
                        next_batch += 1;
                    }
                    Err(error) => {
                        send_error(&mut stream, loaded.manifest.run_id, shard_id, workers, &error.to_string());
                        return Err(error);
                    }
                }
            }
            Kind::Shutdown if envelope.item_count == 0 && envelope.payload.is_empty() => return write_envelope(&mut stream, &envelope),
            other => {
                let error = Error(format!("unexpected envelope kind {other:?}"));
                send_error(&mut stream, loaded.manifest.run_id, shard_id, workers, &error.to_string());
                return Err(error);
            }
        }
    }
}

pub fn run_worker(options: &WorkerOptions) -> Result<()> {
    let mut loaded = load_shard(options)?;
    let listener = TcpListener::bind(&options.listen).map_err(|e| Error(format!("bind {}: {e}", options.listen)))?;
    let address = listener.local_addr().map_err(Error::from)?;
    if let Some(path) = &options.port_file {
        if path.exists() {
            return err(format!("{} already exists; refusing to overwrite", path.display()));
        }
        writeln!(fs::File::create_new(path)?, "{}", address.port())?;
    }
    eprintln!(
        "worker shard={} backend={} rows={} address={} build_ns={}",
        options.shard_id,
        options.backend.name(),
        loaded.shard.rows,
        address,
        loaded.build_ns
    );
    let (stream, peer) = listener.accept().map_err(|e| Error(format!("accept on {address}: {e}")))?;
    eprintln!("worker shard={} coordinator={peer}", options.shard_id);
    serve_worker(stream, &mut loaded, options)
}

struct WorkerLink {
    shard_id: usize,
    stream: TcpStream,
    ready_build_ns: u64,
    index_bytes: usize,
}

struct Reply {
    summary: super::protocol::SummaryPayload,
    bytes: usize,
    decode_ns: u64,
}

impl WorkerLink {
    fn exchange(&mut self, query: &Envelope, limits: Limits) -> Result<Reply> {
        super::protocol::write_for_shard(&mut self.stream, query, self.shard_id as u32)?;
        let response = read_envelope(&mut self.stream, limits)?;
        if response.kind == Kind::Error {
            let message = String::from_utf8_lossy(&response.payload);
            return err(format!("worker {}: {message}", self.shard_id));
        }
        if response.kind != Kind::Summary
            || response.run_id != query.run_id
            || response.shard_id != self.shard_id as u32
            || response.workers != query.workers
            || response.batch_id != query.batch_id
            || response.item_count != query.item_count
        {
            return err(format!("worker {} returned an inconsistent summary envelope", self.shard_id));
        }
        let start = Instant::now();
        let summary = decode_summary(&response.payload, limits)?;
        Ok(Reply { summary, bytes: HEADER_SIZE + response.payload.len(), decode_ns: start.elapsed().as_nanos() as u64 })
    }
}

fn resolve_endpoint(endpoint: &str, timeout: Duration) -> Result<TcpStream> {
    let mut last = None;
    for address in endpoint.to_socket_addrs().map_err(|e| Error(format!("resolve {endpoint}: {e}")))? {
        match TcpStream::connect_timeout(&address, timeout) {
            Ok(stream) => return Ok(stream),
            Err(error) => last = Some(error),
        }
    }
    Err(Error(format!("connect {endpoint}: {}", last.map_or_else(|| "no address".into(), |e| e.to_string()))))
}

fn connect_worker(
    manifest: &Manifest,
    backend: Backend,
    shard_id: usize,
    endpoint: &str,
    options: &CoordinatorOptions,
) -> Result<WorkerLink> {
    let mut stream = resolve_endpoint(endpoint, options.connect_timeout)?;
    configure_stream(&stream, options.read_timeout, options.write_timeout)?;
    let ready = read_envelope(&mut stream, options.limits)?;
    if ready.kind != Kind::Ready
        || ready.run_id != manifest.run_id
        || ready.shard_id != shard_id as u32
        || ready.workers != manifest.workers as u32
        || ready.batch_id != 0
        || ready.item_count != 0
    {
        return err(format!("worker {shard_id} did not return the expected READY identity"));
    }
    let fields = parse_fields(std::str::from_utf8(&ready.payload).map_err(|_| Error("invalid READY metadata".into()))?)?;
    let expected = manifest.shard(shard_id)?;
    if field(&fields, "backend")? != backend.name()
        || field(&fields, "manifest_sha256")? != sha256::hex(manifest.to_text().as_bytes())
        || number::<usize>(&fields, "max_payload")? != options.limits.max_payload
        || number::<usize>(&fields, "max_frame")? != options.limits.max_frame
        || number::<usize>(&fields, "max_batch")? != options.limits.max_batch
        || number::<usize>(&fields, "rows")? != expected.rows
        || number::<usize>(&fields, "features")? != manifest.features
        || number::<usize>(&fields, "classes")? != manifest.classes
        || field(&fields, "counts_sha256")? != manifest.counts_sha256
        || field(&fields, "labels_sha256")? != expected.labels_sha256
        || field(&fields, "reference_sha256")? != expected.reference_sha256
        || field(&fields, "positions_sha256")? != expected.positions_sha256
        || field(&fields, "permutation_sha256")? != manifest.permutation_sha256
    {
        return err(format!("worker {shard_id} READY metadata does not match the manifest"));
    }
    let build_ns = number::<u64>(&fields, "build_ns")?;
    Ok(WorkerLink { shard_id, stream, ready_build_ns: build_ns, index_bytes: number(&fields, "persistent_bytes")? })
}

fn expected_frame(
    backend: Backend,
    batch_queries: usize,
    manifest: &Manifest,
    shard_rows: usize,
    k: u32,
    radius: i32,
) -> Result<Frame> {
    Ok(Frame {
        queries: u32::try_from(batch_queries).map_err(|_| Error("batch size exceeds uint32".into()))?,
        classes: u32::try_from(manifest.classes).map_err(|_| Error("classes exceed uint32".into()))?,
        rows: u32::try_from(shard_rows).map_err(|_| Error("shard rows exceed uint32".into()))?,
        k: if backend.is_partition() { k } else { 0 },
        radius,
    })
}

/// Compressed frames (especially grouped TOP1 ties) can decode much larger
/// than their wire length. Bound the materialized u64 cells/keys and overflow.
fn check_decoded_size(frame: &Frame, limits: Limits) -> Result<()> {
    let c = u64::from(frame.classes);
    let words = if frame.k == 0 { c * (frame.radius as u64 + 1) } else { c + u64::from(frame.k.min(frame.rows)) };
    if words.checked_mul(u64::from(frame.queries)).and_then(|n| n.checked_mul(8))
        .is_none_or(|bytes| bytes > limits.max_payload as u64) {
        return err("decoded summary exceeds max-payload; reduce batch size");
    }
    Ok(())
}

fn reduce_histograms(
    backend: Backend,
    responses: &[Reply],
    manifest: &Manifest,
    configs: &[(i64, i64)],
    batch_queries: usize,
    k: u32,
    radius: i32,
    decode_ns: &mut u64,
) -> Result<(Votes, Histogram)> {
    let mut total: Option<Histogram> = None;
    for (shard_id, reply) in responses.iter().enumerate() {
        let frame = expected_frame(backend, batch_queries, manifest, manifest.shard(shard_id)?.rows, k, radius)?;
        let start = Instant::now();
        let cells = frame.unpack_hist(&reply.summary.frame)?;
        *decode_ns += start.elapsed().as_nanos() as u64;
        let local = Histogram {
            queries: batch_queries,
            classes: manifest.classes,
            max_distance: radius as usize,
            features: manifest.features,
            counts: cells,
        };
        match &mut total {
            None => total = Some(local),
            Some(total) => total.add(&local)?,
        }
    }
    let total = total.ok_or_else(|| Error("no histogram responses".into()))?;
    Ok((total.votes(configs)?, total))
}

fn reduce_tops(
    backend: Backend,
    responses: &[Reply],
    manifest: &Manifest,
    configs: &[(i64, i64)],
    batch_queries: usize,
    k: u32,
    radius: i32,
    decode_ns: &mut u64,
) -> Result<Votes> {
    let mut total: Option<Vec<TopK>> = None;
    for (shard_id, reply) in responses.iter().enumerate() {
        let frame = expected_frame(backend, batch_queries, manifest, manifest.shard(shard_id)?.rows, k, radius)?;
        let start = Instant::now();
        let local = frame.unpack_top(&reply.summary.frame)?;
        *decode_ns += start.elapsed().as_nanos() as u64;
        if local.len() != batch_queries {
            return err("TOP1 summary count does not match query batch");
        }
        match &mut total {
            None => total = Some(local),
            Some(total) => {
                if total.len() != local.len() {
                    return err("TOP1 summaries have inconsistent lengths");
                }
                for (left, right) in total.iter_mut().zip(&local) {
                    left.merge(right)?;
                }
            }
        }
    }
    let total = total.ok_or_else(|| Error("no TOP1 responses".into()))?;
    let mut votes = Votes { configs: configs.len(), queries: batch_queries, classes: manifest.classes, data: vec![0; configs.len() * batch_queries * manifest.classes] };
    for (a, &(config_k, config_radius)) in configs.iter().enumerate() {
        let config_radius = config_radius.min(manifest.features as i64);
        for (q, top) in total.iter().enumerate() {
            let counts = top.counts(config_k as u64, config_radius)?;
            if counts.len() != manifest.classes {
                return err("TOP1 vote vector has the wrong class count");
            }
            for (c, &value) in counts.iter().enumerate() {
                votes.data[(a * batch_queries + q) * manifest.classes + c] = value;
            }
        }
    }
    Ok(votes)
}

pub fn run_coordinator(options: &CoordinatorOptions) -> Result<CoordinatorReport> {
    let manifest = Manifest::read(&options.manifest)?;
    super::staging::verify_coverage(&manifest)?;
    if options.out.exists() || options.metrics_out.as_ref().is_some_and(|p| p.exists() || p == &options.out) {
        return err("vote and metrics outputs must be distinct new files");
    }
    if let Some(cells) = &options.cells_out {
        if options.backend.is_partition() {
            return err("--cells-out needs an HST1 backend (not the TOP1 partition backend)");
        }
        if cells.exists() || cells == &options.out || options.metrics_out.as_ref() == Some(cells) {
            return err("cells output must be a distinct new file");
        }
    }
    if options.endpoints.len() != manifest.workers {
        return err(format!("expected {} endpoints, got {}", manifest.workers, options.endpoints.len()));
    }
    if options.batch_size == 0 || options.batch_size > options.limits.max_batch {
        return err("batch size must be in 1..=max_batch");
    }
    validate_configs(&options.configs)?;
    let k = summary_k(&options.configs)?;
    let radius = summary_radius(&options.configs, manifest.features);

    let query_bytes = fs::read(&options.queries)?;
    if manifest.query_sha256.as_ref().is_some_and(|expected| *expected != sha256::hex(&query_bytes)) {
        return err("query file SHA-256 does not match the manifest");
    }
    let query_npy = npy::parse(&query_bytes)?;
    drop(query_bytes);
    if query_npy.shape.len() != 2 || query_npy.shape[1] != manifest.features {
        return err("query file must be a 2-D matrix with the manifest feature count");
    }
    let query_rows = query_npy.shape[0];
    for shard in &manifest.shards {
        let frame = expected_frame(options.backend, query_rows.min(options.batch_size), &manifest, shard.rows, k, radius)?;
        check_decoded_size(&frame, options.limits)?;
    }
    if query_rows > i64::MAX as usize {
        return err("query count exceeds i64");
    }

    let startup_start = Instant::now();
    let mut links = Vec::with_capacity(manifest.workers);
    for (shard_id, endpoint) in options.endpoints.iter().enumerate() {
        links.push(connect_worker(&manifest, options.backend, shard_id, endpoint, options)?);
    }
    let startup_ns = startup_start.elapsed().as_nanos() as u64;

    let mut out = Votes {
        configs: options.configs.len(),
        queries: query_rows,
        classes: manifest.classes,
        data: vec![0; options.configs.len().checked_mul(query_rows).and_then(|n| n.checked_mul(manifest.classes))
            .filter(|&n| n <= isize::MAX as usize / 8).ok_or_else(|| Error("vote shape overflow".into()))?],
    };
    let mut report = CoordinatorReport {
        batch_ns: Vec::new(),
        index_bytes: links.iter().map(|link| link.index_bytes).collect(),
        backend: options.backend.name(),
        workers: manifest.workers,
        queries: query_rows,
        configurations: options.configs.len(),
        batches: 0,
        startup_ns,
        serialize_ns: 0,
        deserialize_ns: 0,
        reduce_ns: 0,
        end_to_end_ns: 0,
        request_bytes: 0,
        response_bytes: 0,
        worker_compute_ns: 0,
        worker_encode_ns: 0,
        worker_build_ns: links.iter().map(|link| link.ready_build_ns).collect(),
        worker_rows: manifest.shards.iter().map(|shard| shard.rows).collect(),
        worker_shard_compute_ns: vec![0; manifest.workers],
    };
    let width = radius as usize + 1;
    let mut cells_out = match options.cells_out {
        Some(_) => vec![0i64; query_rows.checked_mul(manifest.classes).and_then(|n| n.checked_mul(width))
            .filter(|&n| n <= isize::MAX as usize / 8).ok_or_else(|| Error("cell output shape overflow".into()))?],
        None => Vec::new(),
    };
    let end_to_end_start = Instant::now();
    let mut batch_id = 1u64;
    let mut start = 0usize;
    while start < query_rows {
        let batch_start = Instant::now();
        let stop = start.saturating_add(options.batch_size).min(query_rows);
        let indices: Vec<u64> = (start..stop).map(|x| x as u64).collect();
        let serialize_start = Instant::now();
        let batch_npy = query_npy.slice_rows(&indices)?;
        let batch_bytes = npy::to_bytes(&batch_npy);
        let payload = encode_query(&options.configs, &batch_bytes)?;
        if payload.len() > options.limits.max_payload { return err("query payload too large"); }
        let query = Envelope::new(
            Kind::Query,
            manifest.run_id,
            u32::MAX,
            manifest.workers as u32,
            batch_id,
            (stop - start) as u32,
            payload,
        );
        report.serialize_ns += serialize_start.elapsed().as_nanos() as u64;
        let responses = std::thread::scope(|scope| {
            let handles: Vec<_> = links
                .iter_mut()
                .map(|link| {
                    let query = &query;
                    let limits = options.limits;
                    scope.spawn(move || link.exchange(query, limits))
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .map_err(|_| Error("worker thread panicked".into()))
                        .and_then(|result| result)
                })
                .collect::<Result<Vec<_>>>()
        })?;
        let deserialize_start = Instant::now();
        for (shard_id, reply) in responses.iter().enumerate() {
            let summary = &reply.summary;
            report.request_bytes += (HEADER_SIZE + query.payload.len()) as u64;
            report.response_bytes += reply.bytes as u64;
            report.deserialize_ns += reply.decode_ns;
            let fields = parse_fields(&summary.metrics)?;
            if field(&fields,"backend")? != options.backend.name() || number::<usize>(&fields,"queries")? != stop-start
                || number::<usize>(&fields,"configs")? != options.configs.len() || number::<u32>(&fields,"summary_k")? != k
                || number::<i32>(&fields,"summary_radius")? != radius || number::<usize>(&fields,"frame_bytes")? != summary.frame.len() {
                return err("inconsistent summary metadata");
            }
            let compute: u64 = number(&fields,"compute_ns")?;
            report.worker_compute_ns = report.worker_compute_ns.checked_add(compute).ok_or_else(|| Error("worker time overflow".into()))?;
            report.worker_shard_compute_ns[shard_id] = report.worker_shard_compute_ns[shard_id].checked_add(compute).ok_or_else(|| Error("worker time overflow".into()))?;
            report.worker_encode_ns = report.worker_encode_ns.checked_add(number(&fields,"encode_ns")?).ok_or_else(|| Error("worker time overflow".into()))?;
        }
        report.deserialize_ns += deserialize_start.elapsed().as_nanos() as u64;
        let reduce_start = Instant::now();
        let mut frame_decode_ns = 0;
        let batch_votes = if options.backend.is_partition() {
            reduce_tops(options.backend, &responses, &manifest, &options.configs, stop - start, k, radius, &mut frame_decode_ns)?
        } else {
            let (votes, merged) =
                reduce_histograms(options.backend, &responses, &manifest, &options.configs, stop - start, k, radius, &mut frame_decode_ns)?;
            if options.cells_out.is_some() {
                let span = manifest.classes * width;
                for (dst, &src) in cells_out[start * span..stop * span].iter_mut().zip(&merged.counts) {
                    *dst = i64::try_from(src).map_err(|_| Error("merged cell exceeds int64".into()))?;
                }
            }
            votes
        };
        for a in 0..options.configs.len() {
            for q in 0..(stop - start) {
                for c in 0..manifest.classes {
                    out.data[(a * query_rows + start + q) * manifest.classes + c] =
                        batch_votes.data[(a * (stop - start) + q) * manifest.classes + c];
                }
            }
        }
        report.reduce_ns += reduce_start.elapsed().as_nanos() as u64 - frame_decode_ns;
        report.deserialize_ns += frame_decode_ns;
        report.batches += 1;
        batch_id += 1;
        start = stop;
        report.batch_ns.push(batch_start.elapsed().as_nanos() as u64);
    }
    report.end_to_end_ns = end_to_end_start.elapsed().as_nanos() as u64;

    for link in &mut links {
        let shutdown = Envelope::new(Kind::Shutdown, manifest.run_id, link.shard_id as u32, manifest.workers as u32, batch_id, 0, Vec::new());
        write_envelope(&mut link.stream, &shutdown)?;
        if read_envelope(&mut link.stream, options.limits)? != shutdown { return err("unexpected final worker response"); }
    }
    if let Some(path) = &options.metrics_out {
        report.write(path)?;
    }
    if let Some(path) = &options.cells_out {
        write_npy_atomic(path, &Npy::from_array(&[query_rows, manifest.classes, width], ArrayRef::I64(&cells_out)))?;
    }
    write_votes(&options.out, &out)?;
    Ok(report)
}

fn write_npy_atomic(path: &Path, data: &Npy) -> Result<()> {
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".{}.part", std::process::id()));
    let tmp = PathBuf::from(name);
    let mut f = fs::File::create_new(&tmp)?;
    let result = f.write_all(&npy::to_bytes(data)).and_then(|_| fs::hard_link(&tmp, path));
    fs::remove_file(tmp)?;
    Ok(result?)
}

fn write_votes(path: &Path, votes: &Votes) -> Result<()> {
    let data = Npy::from_array(&[votes.configs, votes.queries, votes.classes], ArrayRef::I64(&votes.data));
    write_npy_atomic(path, &data)
}

pub fn run_direct(options: &DirectOptions) -> Result<()> {
    if options.batch_size == 0 { return err("batch size must be positive"); }
    if options.out.exists() || options.metrics_out.as_ref().is_some_and(|p| p.exists() || p == &options.out) {
        return err(format!("{} already exists; refusing to overwrite", options.out.display()));
    }
    let load_start = Instant::now();
    let reference = if options.backend == Backend::MantisBitmap { None } else { Some(npy::read(&options.reference)?.to_matrix()?) };
    let labels = npy::read(&options.labels)?.to_i64()?;
    let counts = npy::read(&options.counts)?.to_i64()?;
    if labels.iter().any(|&y| y < 0 || y >= u32::MAX as i64) { return err("invalid labels"); }
    let classes = options.classes.unwrap_or_else(|| labels.iter().max().map_or(1, |&m| m as usize + 1));
    validate_configs(&options.configs)?;
    let build = Instant::now();
    let mut index = match reference {
        Some(reference) => LocalIndex::build(reference, counts, labels, classes, options.backend)?,
        None => {
            let header = NpyRows::open(&options.reference)?;
            let mut stem = options.out.as_os_str().to_owned();
            stem.push(format!(".mantis-{}", std::process::id()));
            LocalIndex::Mantis(build_mantis(&options.reference, &labels, &counts, classes, header.rows, header.cols,
                &PathBuf::from(stem), options.mantis_mode)?)
        }
    };
    let build_ns = build.elapsed().as_nanos();
    let ready_ns = load_start.elapsed().as_nanos();
    let index_bytes = index.persistent_bytes();
    let distinct_rows = index.distinct_rows();
    let mut kstop_levels = 0u64;
    let queries = npy::read(&options.queries)?.to_matrix()?;
    let rows = with_matrix!(&queries, |q| q.rows());
    let len = options.configs.len().checked_mul(rows).and_then(|n| n.checked_mul(classes))
        .filter(|&n| n <= isize::MAX as usize / 8).ok_or_else(|| Error("vote shape overflow".into()))?;
    let mut votes = Votes { configs: options.configs.len(), queries: rows, classes, data: vec![0;len] };
    let mut durations = Vec::new();
    let serving = Instant::now();
    // Even an empty query matrix goes through the existing index validation.
    for start in (0..rows.max(1)).step_by(options.batch_size) {
        let batch = Instant::now();
        let stop = rows.min(start.saturating_add(options.batch_size));
        let part = match &mut index {
        LocalIndex::Partition(index) | LocalIndex::PackedHistogram(index) => {
            let method = if options.backend.is_partition() { Method::Partition } else { Method::Histogram };
            let mut stats = RetrievalStats::default();
            with_matrix!(&queries, |q| index.retrieve_many(q.slice_rows(start,stop), &options.configs, method, None, &mut stats))?
        }
        LocalIndex::Bitmap(index, false) => {
            with_matrix!(&queries, |q| index.retrieve_many(q.slice_rows(start,stop), &options.configs))?
        }
        LocalIndex::Bitmap(index, true) => {
            let hist = with_matrix!(&queries, |q| index.histogram_kstop(q.slice_rows(start,stop), &options.configs, Some(&mut kstop_levels)))?;
            hist.votes(&options.configs)?
        }
        LocalIndex::Weighted(index) => {
            with_matrix!(&queries, |q| index.retrieve_many(q.slice_rows(start,stop), &options.configs))?
        }
        LocalIndex::Mantis(index) => {
            let view = index.file.view();
            let hist = with_matrix!(&queries, |q| view.histogram_kstop_batched(q.slice_rows(start,stop), &options.configs,
                Some(&mut kstop_levels), MANTIS_BATCH))?;
            hist.votes(&options.configs)?
        }
        };
        for a in 0..votes.configs {
            votes.data[(a*rows+start)*classes..(a*rows+stop)*classes].copy_from_slice(
                &part.data[a*part.queries*classes..(a+1)*part.queries*classes]);
        }
        durations.push(batch.elapsed().as_nanos().to_string());
    }
    let end_to_end_ns = serving.elapsed().as_nanos();
    if let Some(path) = &options.metrics_out {
        writeln!(fs::File::create_new(path)?, "end_to_end_ns {end_to_end_ns}\nbatch_ns {}\nworker.0.build_ns {build_ns}\nworker.0.index_bytes {index_bytes}\nready_ns {ready_ns}\nworker.0.distinct_rows {distinct_rows}\nkstop_levels {kstop_levels}",durations.join(","))?;
    }
    write_votes(&options.out, &votes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_radius_handles_negative_and_wide_radii() {
        assert_eq!(summary_radius(&[(1, -5), (2, -1)], 57), 0);
        assert_eq!(summary_radius(&[(1, 5), (2, 99)], 57), 57);
        assert_eq!(summary_k(&[(1, 5), (1000, 57)]).unwrap(), 1000);
        assert!(summary_k(&[(0, 5)]).is_err());
    }

    #[test]
    fn oversized_and_inconsistent_cells_are_rejected() {
        let mut h = Histogram::empty(1, 2, 0, 1);
        h.counts[0] = u64::from(u32::MAX) + 1;
        assert!(hist_cells(&h, u32::MAX as usize).is_err());
        h.counts = vec![1, 1];
        assert!(hist_cells(&h, 1).is_err());
        h.counts.pop();
        assert!(hist_cells(&h, 3).is_err());
        for k in [0, u32::MAX] {
            let f = Frame { queries: 4096, rows: u32::MAX, classes: u32::MAX, radius: 65535, k };
            assert!(check_decoded_size(&f, Limits::default()).is_err());
        }
    }
}

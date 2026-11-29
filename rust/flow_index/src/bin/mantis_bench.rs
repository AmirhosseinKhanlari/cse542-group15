//! M4-M1 memory benchmark: streaming construction, heap vs mmap loading and k-aware queries over the plain,
//! RRR-only and Mantis class-table indexes (`flow_index::mantis`), plus the existing Ck / B arms for reference.
//!
//!     mantis_bench build --reference R.npy [--labels L.npy] --counts C.npy --classes K
//!                        --layout plain|rrr --grouping tokens|classes|canonical [--chunk-rows 64512] --out INDEX
//!     mantis_bench verify --index INDEX --reference R.npy [--labels L.npy]
//!     mantis_bench query --index INDEX --mode heap|mmap --queries Q.npy --configs k:r[/k:r..] [--batch B] [--limit N] [--warmup N] [--singles N] [--window N] --votes OUT [--cells OUT]
//!     mantis_bench decode --index INDEX --mode heap|mmap [--random 1000000]
//!     mantis_bench appmax --index INDEX --mode heap|mmap --queries Q.npy --bounds B.npy [--batch B] --out MAX.npy --valid-out V.npy
//!     mantis_bench baseline --method ck|b --reference R.npy [--labels L.npy] --counts C.npy --classes K
//!                           --queries Q.npy --configs k:r --votes OUT [--cells OUT]
//!
//! Every command is meant to run as its own process (optionally inside a cgroup memory cap). Output is
//! `key value` lines. Heap figures come from a counting global allocator (requested bytes, always enabled
//! in this binary); process figures from Linux `/proc/self/status` with per-phase high-water resets through
//! `/proc/self/clear_refs`; container figures from cgroup v2 `memory.peak` / `memory.events`.

use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use flow_index::mantis::{build, BuildSpec, Grouping, IndexFile, Layout, Mode, CHUNK_ROWS};
use flow_index::npy::{self, Npy};
use flow_index::packed_stream;
use flow_index::stream::NpyRows;
use flow_index::{with_matrix, ArrayRef, BitmapKnnIndex, Error, Histogram, KnnIndex, Matrix, MatrixRef, Method, Result, RetrievalStats, Votes};

// ------------------------------------------------------------------------------- counting allocator

struct Counting;
static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn grew(n: usize) {
    let now = CURRENT.fetch_add(n, Relaxed) + n;
    PEAK.fetch_max(now, Relaxed);
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: AllocLayout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            grew(l.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: AllocLayout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            grew(l.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: AllocLayout) {
        unsafe { System.dealloc(p, l) };
        CURRENT.fetch_sub(l.size(), Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, l: AllocLayout, new: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, l, new) };
        if !q.is_null() {
            if new >= l.size() {
                grew(new - l.size());
            } else {
                CURRENT.fetch_sub(l.size() - new, Relaxed);
            }
        }
        q
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn heap_mark() -> usize {
    let now = CURRENT.load(Relaxed);
    PEAK.store(now, Relaxed);
    now
}

// ------------------------------------------------------------------------------------ OS probes

fn status() -> HashMap<String, i64> {
    let mut out = HashMap::new();
    if let Ok(text) = std::fs::read_to_string("/proc/self/status") {
        for line in text.lines() {
            if let Some((k, v)) = line.split_once(':') {
                if let Some(kb) = v.trim().strip_suffix(" kB").and_then(|x| x.trim().parse::<i64>().ok()) {
                    out.insert(k.to_string(), kb * 1024);
                }
            }
        }
    }
    out
}

/// Reset the kernel high-water mark to the current RSS (Linux `clear_refs` value 5).
fn reset_hwm() -> bool {
    std::fs::write("/proc/self/clear_refs", "5").is_ok()
}

fn cgroup(name: &str) -> String {
    std::fs::read_to_string(Path::new("/sys/fs/cgroup").join(name)).map(|s| s.trim().replace('\n', ";")).unwrap_or_else(|_| "-1".into())
}

struct Metrics(Vec<(String, String)>);

impl Metrics {
    fn put(&mut self, k: impl Into<String>, v: impl ToString) {
        self.0.push((k.into(), v.to_string()));
    }
    fn os(&mut self, phase: &str) {
        let s = status();
        for key in ["VmHWM", "VmRSS", "RssAnon", "RssFile"] {
            self.put(format!("{phase}_{}_bytes", key.to_lowercase()), s.get(key).copied().unwrap_or(-1));
        }
        self.put(format!("{phase}_heap_current_bytes"), CURRENT.load(Relaxed));
        self.put(format!("{phase}_heap_peak_bytes"), PEAK.load(Relaxed));
    }
    fn cgroup(&mut self) {
        for f in ["memory.peak", "memory.current", "memory.max", "memory.events"] {
            self.put(format!("cgroup_{}", f.replace('.', "_")), cgroup(f));
        }
        // Anonymous vs file-backed (page cache) charge, and refault/major-fault evidence of memory pressure.
        let stat = cgroup("memory.stat");
        for key in ["anon", "file", "file_mapped", "active_file", "inactive_file", "pgmajfault", "workingset_refault_file"] {
            let v = stat.split(';').find_map(|kv| kv.strip_prefix(&format!("{key} "))).unwrap_or("-1");
            self.put(format!("cgroup_stat_{key}"), v);
        }
    }
    fn timings(&mut self, prefix: &str, ns: &[u64]) {
        let mut ms: Vec<f64> = ns.iter().map(|&x| x as f64 / 1e6).collect();
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let pct = |p: f64| if ms.is_empty() { -1.0 } else { ms[((ms.len() - 1) as f64 * p).round() as usize] };
        self.put(format!("{prefix}_calls"), ns.len());
        self.put(format!("{prefix}_total_ns"), ns.iter().sum::<u64>());
        self.put(format!("{prefix}_p50_ms"), format!("{:.6}", pct(0.5)));
        self.put(format!("{prefix}_p95_ms"), format!("{:.6}", pct(0.95)));
    }
    fn print(&self) {
        for (k, v) in &self.0 {
            println!("{k} {v}");
        }
    }
}

// --------------------------------------------------------------------------------------- inputs

fn options(args: &[String]) -> Result<HashMap<String, String>> {
    let mut out = HashMap::new();
    let mut it = args.iter();
    while let Some(k) = it.next() {
        let name = k.strip_prefix("--").ok_or_else(|| Error(format!("unexpected argument {k}")))?;
        out.insert(name.to_string(), it.next().ok_or_else(|| Error(format!("{k} needs a value")))?.clone());
    }
    Ok(out)
}

fn req<'a>(o: &'a HashMap<String, String>, k: &str) -> Result<&'a str> {
    o.get(k).map(String::as_str).ok_or_else(|| Error(format!("missing --{k}")))
}

fn configs(text: &str) -> Result<Vec<(i64, i64)>> {
    text.split('/')
        .map(|c| {
            let (k, r) = c.split_once(':').ok_or_else(|| Error(format!("bad config {c}")))?;
            Ok((k.parse().map_err(|_| Error("bad k".into()))?, r.parse().map_err(|_| Error("bad r".into()))?))
        })
        .collect()
}

fn read_queries(path: &str) -> Result<Matrix<i8>> {
    let mut rows = NpyRows::open(path)?;
    let (n, cols) = (rows.rows, rows.cols);
    let mut buf = Vec::new();
    rows.next_i8(n, &mut buf)?;
    Matrix::new(n, cols, buf)
}

fn write_outputs(o: &HashMap<String, String>, votes: &Votes, cells: Option<Histogram>) -> Result<()> {
    npy::write(req(o, "votes")?, &Npy::from_array(&[votes.configs, votes.queries, votes.classes], ArrayRef::I64(&votes.data)))?;
    if let (Some(path), Some(h)) = (o.get("cells"), cells) {
        let c: Vec<i64> = h.counts.iter().map(|&x| x as i64).collect();
        npy::write(path, &Npy::from_array(&[h.queries, h.classes, h.max_distance + 1], ArrayRef::I64(&c)))?;
    }
    Ok(())
}

/// Warmup window, 200-query windows (throughput), then 256 single-query calls (latency); singles must equal
/// their window answers. Returns the window votes.
struct Plan {
    window: usize,
    warmup: usize,
    singles: usize,
}

fn plan(o: &HashMap<String, String>) -> Result<Plan> {
    let get = |k: &str, d: usize| o.get(k).map_or(Ok(d), |v| v.parse()).map_err(|_| Error(format!("bad --{k}")));
    Ok(Plan { window: get("window", 200)?.max(1), warmup: get("warmup", 200)?, singles: get("singles", 256)? })
}

/// The first `--limit` queries (default: all).
fn limited<'a>(o: &HashMap<String, String>, q: &'a Matrix<i8>) -> Result<MatrixRef<'a, i8>> {
    let n = o.get("limit").map_or(Ok(q.rows()), |v| v.parse()).map_err(|_| Error("bad --limit".into()))?;
    Ok(q.view().slice_rows(0, n.min(q.rows())))
}

fn timed_queries(
    m: &mut Metrics,
    p: &Plan,
    q: MatrixRef<'_, i8>,
    configs: &[(i64, i64)],
    mut run: impl FnMut(MatrixRef<'_, i8>, &mut u64) -> Result<Votes>,
) -> Result<Votes> {
    let nq = q.rows();
    let mut levels = 0u64;
    if p.warmup > 0 {
        run(q.slice_rows(0, p.warmup.min(nq)), &mut 0)?;
    }
    let mut windows = Vec::new();
    let mut parts: Vec<Votes> = Vec::new();
    let start_all = Instant::now();
    for s in (0..nq).step_by(p.window) {
        let t = Instant::now();
        parts.push(run(q.slice_rows(s, (s + p.window).min(nq)), &mut levels)?);
        windows.push(t.elapsed().as_nanos() as u64);
    }
    let window_wall = start_all.elapsed().as_nanos();
    let classes = parts.first().map_or(1, |v| v.classes);
    let mut data = vec![0i64; configs.len() * nq * classes];
    let mut at = 0;
    for p in &parts {
        for a in 0..configs.len() {
            for i in 0..p.queries {
                let src = (a * p.queries + i) * classes;
                let dst = (a * nq + at + i) * classes;
                data[dst..dst + classes].copy_from_slice(&p.data[src..src + classes]);
            }
        }
        at += p.queries;
    }
    let singles: Vec<usize> = { let k = p.singles.min(nq); (0..k).map(|i| if k > 1 { i * (nq - 1) / (k - 1) } else { 0 }).collect() };
    let mut single_ns = Vec::new();
    for &pos in &singles {
        let t = Instant::now();
        let v = run(q.slice_rows(pos, pos + 1), &mut 0)?;
        single_ns.push(t.elapsed().as_nanos() as u64);
        for a in 0..configs.len() {
            if v.data[a * classes..(a + 1) * classes] != data[(a * nq + pos) * classes..(a * nq + pos + 1) * classes] {
                return Err(Error("a single-query answer differs from its window answer".into()));
            }
        }
    }
    m.timings("window", &windows);
    m.timings("single", &single_ns);
    m.put("queries", nq);
    m.put("qps", format!("{:.3}", nq as f64 / (window_wall as f64 / 1e9)));
    m.put("kstop_levels", levels);
    Ok(Votes { configs: configs.len(), queries: nq, classes, data })
}

// ------------------------------------------------------------------------------------- commands

fn cmd_build(o: &HashMap<String, String>, m: &mut Metrics) -> Result<()> {
    let counts = npy::read(req(o, "counts")?)?.to_i64()?;
    let layout = match req(o, "layout")? { "plain" => Layout::Plain, "rrr" => Layout::Rrr, x => return Err(Error(format!("bad layout {x}"))) };
    let grouping = match req(o, "grouping")? {
        "tokens" => Grouping::Tokens,
        "classes" => Grouping::Classes,
        "canonical" => Grouping::ClassesCanonical,
        x => return Err(Error(format!("bad grouping {x}"))),
    };
    let classes: usize = req(o, "classes")?.parse().map_err(|_| Error("bad classes".into()))?;
    let chunk_rows: usize = o.get("chunk-rows").map_or(Ok(CHUNK_ROWS), |v| v.parse()).map_err(|_| Error("bad chunk rows".into()))?;
    let (reference, out) = (PathBuf::from(req(o, "reference")?), PathBuf::from(req(o, "out")?));
    let labels = o.get("labels").map(PathBuf::from);
    m.os("start");
    reset_hwm();
    let base = heap_mark();
    let t = Instant::now();
    let r = build(&BuildSpec { reference: &reference, labels: labels.as_deref(), counts: &counts, classes, layout, grouping, chunk_rows, out: &out })?;
    m.put("build_ns", t.elapsed().as_nanos());
    m.put("build_heap_peak_above_start_bytes", PEAK.load(Relaxed) - base);
    m.os("build");
    for (k, v) in [("rows", r.rows as u64), ("features", r.features as u64), ("tokens", r.tokens as u64), ("groups", r.groups as u64),
                   ("chunks", r.chunks as u64), ("blocks", r.blocks), ("plain_payload_bytes", r.plain_payload_bytes),
                   ("payload_bytes", r.payload_bytes), ("file_bytes", r.file_bytes)] {
        m.put(k, v);
    }
    m.put("pass1_ns", r.pass1_ns);
    m.put("pass2_ns", r.pass2_ns);
    m.put("assemble_ns", r.assemble_ns);
    for (name, bytes) in &r.sections {
        m.put(format!("section_{name}_bytes"), bytes);
    }
    Ok(())
}

fn cmd_verify(o: &HashMap<String, String>, m: &mut Metrics) -> Result<()> {
    let file = IndexFile::open(req(o, "index")?, Mode::Heap)?;
    let labels = o.get("labels").map(PathBuf::from);
    let t = Instant::now();
    let bad = file.view().verify_against(Path::new(req(o, "reference")?), labels.as_deref())?;
    m.put("verify_ns", t.elapsed().as_nanos());
    m.put("mismatched_words", bad);
    m.put("segments", file.chunks * file.groups);
    if bad != 0 {
        return Err(Error(format!("{bad} mismatched words")));
    }
    Ok(())
}

fn mode_of(o: &HashMap<String, String>) -> Result<Mode> {
    match req(o, "mode")? { "heap" => Ok(Mode::Heap), "mmap" => Ok(Mode::Mmap), x => Err(Error(format!("bad mode {x}"))) }
}

fn cmd_query(o: &HashMap<String, String>, m: &mut Metrics) -> Result<()> {
    let cfg = configs(req(o, "configs")?)?;
    m.os("start");
    let q = read_queries(req(o, "queries")?)?;
    reset_hwm();
    let base = heap_mark();
    let t = Instant::now();
    let file = IndexFile::open(req(o, "index")?, mode_of(o)?)?;
    let view = file.view();
    m.put("load_ns", t.elapsed().as_nanos());
    m.put("load_heap_bytes", CURRENT.load(Relaxed) - base);
    m.put("file_bytes", file.file_bytes);
    m.put("groups", file.groups);
    m.os("load");
    reset_hwm();
    let before = heap_mark();
    let batch: usize = o.get("batch").map_or(Ok(1), |v| v.parse()).map_err(|_| Error("bad batch".into()))?;
    m.put("batch", batch);
    m.put("working_bytes_model", view.working_bytes(batch));
    m.os("ready");
    let (p, qv) = (plan(o)?, limited(o, &q)?);
    let votes = timed_queries(m, &p, qv, &cfg, |block, levels| view.histogram_kstop_batched(block, &cfg, Some(levels), batch)?.votes(&cfg))?;
    m.put("query_heap_peak_above_load_bytes", PEAK.load(Relaxed) - before);
    m.os("query");
    let cells = if o.contains_key("cells") { Some(view.histogram_kstop_batched(qv, &cfg, None, batch)?) } else { None };
    write_outputs(o, &votes, cells)
}

fn cmd_decode(o: &HashMap<String, String>, m: &mut Metrics) -> Result<()> {
    let file = IndexFile::open(req(o, "index")?, mode_of(o)?)?;
    let view = file.view();
    reset_hwm();
    let t = Instant::now();
    let (words, x) = view.decode_all();
    let ns = t.elapsed().as_nanos();
    m.put("sequential_words", words);
    m.put("sequential_ns", ns);
    m.put("sequential_decoded_mb_per_s", format!("{:.1}", words as f64 * 8.0 / 1e6 / (ns as f64 / 1e9)));
    let n: usize = o.get("random").map_or(Ok(1_000_000), |v| v.parse()).map_err(|_| Error("bad random".into()))?;
    let t = Instant::now();
    let y = view.random_words(n, 0x9e37_79b9);
    let ns = t.elapsed().as_nanos();
    m.put("random_accesses", n);
    m.put("random_ns_per_access", format!("{:.1}", ns as f64 / n as f64));
    m.put("checksum", x ^ y);
    m.os("decode");
    Ok(())
}

/// Exact per-app maximum match counts (no k-stop): `B.npy` holds int64 app row bounds over the index rows.
fn cmd_appmax(o: &HashMap<String, String>, m: &mut Metrics) -> Result<()> {
    m.os("start");
    let q = read_queries(req(o, "queries")?)?;
    let bounds: Vec<u64> = npy::read(req(o, "bounds")?)?.to_i64()?.into_iter().map(|x| x as u64).collect();
    reset_hwm();
    let base = heap_mark();
    let t = Instant::now();
    let file = IndexFile::open(req(o, "index")?, mode_of(o)?)?;
    m.put("load_ns", t.elapsed().as_nanos());
    m.put("index_file_bytes", file.file_bytes);
    m.put("index_heap_bytes", CURRENT.load(Relaxed) - base);
    m.put("rows", file.rows);
    m.put("groups", file.groups);
    m.os("load");
    let view = file.view();
    let batch: usize = o.get("batch").map_or(Ok(1), |v| v.parse()).map_err(|_| Error("bad batch".into()))?;
    m.put("batch", batch);
    m.put("queries", q.rows());
    m.put("apps", bounds.len().saturating_sub(1));
    reset_hwm();
    let before = heap_mark();
    let t = Instant::now();
    let (maxima, valid) = view.app_max_batched(q.view(), &bounds, file.rows, batch)?;
    let ns = t.elapsed().as_nanos();
    m.put("query_ns", ns);
    m.put("queries_per_s", format!("{:.2}", q.rows() as f64 / (ns as f64 / 1e9)));
    m.put("query_heap_peak_above_load_bytes", PEAK.load(Relaxed) - before);
    m.os("query");
    let apps = bounds.len() - 1;
    npy::write(req(o, "out")?, &Npy::from_array(&[q.rows(), apps], ArrayRef::U16(&maxima)))?;
    npy::write(req(o, "valid-out")?, &Npy::from_array(&[q.rows()], ArrayRef::U16(&valid)))?;
    Ok(())
}

fn cmd_baseline(o: &HashMap<String, String>, m: &mut Metrics) -> Result<()> {
    let cfg = configs(req(o, "configs")?)?;
    let counts = npy::read(req(o, "counts")?)?.to_i64()?;
    let classes: usize = req(o, "classes")?.parse().map_err(|_| Error("bad classes".into()))?;
    m.os("start");
    reset_hwm();
    let base = heap_mark();
    let t = Instant::now();
    let reference = npy::read(req(o, "reference")?)?.to_matrix()?; // the existing whole-matrix loader
    let labels = match o.get("labels") { Some(p) => npy::read(p)?.to_i64()?, None => vec![0; with_matrix!(&reference, |r| r.rows())] };
    m.put("load_ns", t.elapsed().as_nanos());
    m.put("input_heap_bytes", CURRENT.load(Relaxed) - base);
    m.os("load");
    let q = read_queries(req(o, "queries")?)?;
    reset_hwm();
    let before_build = heap_mark();
    let t = Instant::now();
    let method = req(o, "method")?;
    enum Arm { Ck(BitmapKnnIndex), B(KnnIndex) }
    let mut arm = match method {
        "ck" => Arm::Ck(with_matrix!(&reference, |r| BitmapKnnIndex::new(r, &counts, &labels, classes, false))?),
        "b" => Arm::B(with_matrix!(&reference, |r| KnnIndex::new(r, &counts, &labels, Some(classes as u64), 32, 2048, 4096))?),
        x => return Err(Error(format!("bad baseline {x}"))),
    };
    m.put("build_ns", t.elapsed().as_nanos());
    m.put("build_heap_peak_above_input_bytes", PEAK.load(Relaxed) - before_build);
    m.put("index_heap_bytes", CURRENT.load(Relaxed) - before_build);
    m.put("persistent_bytes", match &arm { Arm::Ck(i) => i.persistent_bytes(), Arm::B(i) => flow_index::resident_bytes(&i.arrays()) + i.label_bytes() });
    m.os("build");
    if o.contains_key("drop-input") {
        drop(reference);
        drop(labels);
    }
    m.os("ready");
    reset_hwm();
    let before = heap_mark();
    let (p, qv) = (plan(o)?, limited(o, &q)?);
    let votes = timed_queries(m, &p, qv, &cfg, |block, levels| match &mut arm {
        Arm::Ck(i) => i.histogram_kstop(block, &cfg, Some(levels))?.votes(&cfg),
        Arm::B(i) => i.retrieve_many(block, &cfg, Method::Histogram, None, &mut RetrievalStats::default()),
    })?;
    m.put("query_heap_peak_above_build_bytes", PEAK.load(Relaxed) - before);
    m.os("query");
    let cells = if o.contains_key("cells") {
        let r = cfg.iter().map(|&(_, r)| r).max().unwrap_or(0).max(0);
        Some(match &mut arm { Arm::Ck(i) => i.histogram_kstop(qv, &cfg, None)?, Arm::B(i) => i.histogram(qv, Some(r))? })
    } else {
        None
    };
    write_outputs(o, &votes, cells)
}

fn cmd_ck_stream(o: &HashMap<String, String>, m: &mut Metrics) -> Result<()> {
    let cfg = configs(req(o, "configs")?)?;
    let counts = npy::read(req(o, "counts")?)?.to_i64()?;
    let queries = read_queries(req(o, "queries")?)?;
    let q = limited(o, &queries)?;
    let chunk = o.get("chunk-rows").map_or(Ok(CHUNK_ROWS), |v| v.parse()).map_err(|_| Error("bad chunk rows".into()))?;
    if o.contains_key("labels") || o.get("classes").is_some_and(|v| v != "1") {
        return Err(Error("ck-stream requires one neutral class with implicit labels".into()));
    }
    m.os("start");
    reset_hwm();
    let t = Instant::now();
    let index = BitmapKnnIndex::stream_neutral(Path::new(req(o, "reference")?), &counts, chunk)?;
    m.put("build_ns", t.elapsed().as_nanos());
    m.put("rows", index.rows());
    m.put("features", counts.len());
    m.put("groups", index.posting_groups());
    m.put("requested_chunk_rows", chunk);
    m.put("persistent_bytes", index.persistent_bytes());
    m.os("build");
    m.os("ready");
    reset_hwm();
    let votes = timed_queries(m, &plan(o)?, q, &cfg, |block, levels| index.histogram_kstop(block, &cfg, Some(levels))?.votes(&cfg))?;
    m.os("query");
    let cells = if o.contains_key("cells") { Some(index.histogram_kstop(q, &cfg, None)?) } else { None };
    write_outputs(o, &votes, cells)
}


fn cmd_packed_build(o: &HashMap<String, String>, m: &mut Metrics) -> Result<()> {
    let counts = npy::read(req(o, "counts")?)?.to_i64()?;
    let classes: usize = req(o, "classes")?.parse().map_err(|_| Error("bad classes".into()))?;
    let chunk_rows: usize = o.get("chunk-rows").map_or(Ok(CHUNK_ROWS), |v| v.parse())
        .map_err(|_| Error("bad chunk rows".into()))?;
    let reference = PathBuf::from(req(o, "reference")?);
    let labels = o.get("labels").map(PathBuf::from);
    let out = PathBuf::from(req(o, "out")?);
    m.os("start");
    reset_hwm();
    let base = heap_mark();
    let report = packed_stream::build(&reference, &counts, labels.as_deref(), classes, chunk_rows, &out)?;
    m.put("build_ns", report.build_ns);
    m.put("build_heap_peak_above_start_bytes", PEAK.load(Relaxed).saturating_sub(base));
    m.put("rows", report.rows);
    m.put("features", report.features);
    m.put("chunks", report.chunks);
    m.put("chunk_rows", report.chunk_rows);
    m.put("temporary_bytes_peak", report.temporary_bytes_peak);
    m.put("temporary_disk_peak_bytes", report.temporary_disk_peak_bytes);
    m.put("index_bytes", report.index_bytes);
    m.os("build");
    Ok(())
}

fn cmd_packed_query(o: &HashMap<String, String>, m: &mut Metrics) -> Result<()> {
    let cfg = configs(req(o, "configs")?)?;
    m.os("start");
    let q = read_queries(req(o, "queries")?)?;
    reset_hwm();
    let base = heap_mark();
    let t = Instant::now();
    let file = packed_stream::open(Path::new(req(o, "index")?))?;
    let file_bytes = file.file_bytes;
    let mut index = file.into_index(8, 2048)?;
    m.put("load_ns", t.elapsed().as_nanos());
    m.put("load_heap_bytes", CURRENT.load(Relaxed).saturating_sub(base));
    m.put("file_bytes", file_bytes);
    m.put("persistent_bytes", index.persistent_bytes());
    m.put("batch", 8);
    m.os("load");
    m.os("ready");
    reset_hwm();
    let before = heap_mark();
    let (p, qv) = (plan(o)?, limited(o, &q)?);
    let votes = timed_queries(m, &p, qv, &cfg, |block, _levels| {
        index.retrieve_many(block, &cfg, Method::Histogram, None, &mut RetrievalStats::default())
    })?;
    m.put("query_heap_peak_above_load_bytes", PEAK.load(Relaxed).saturating_sub(before));
    m.os("query");
    let cells = if o.contains_key("cells") {
        let r = cfg.iter().map(|&(_, r)| r).max().unwrap_or(0).max(0);
        Some(index.histogram(qv, Some(r))?)
    } else {
        None
    };
    write_outputs(o, &votes, cells)
}

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut m = Metrics(Vec::new());
    m.put("allocation_tracking_enabled", true);
    let result = match args.first().map(String::as_str) {
        Some(cmd @ ("build" | "verify" | "query" | "decode" | "appmax" | "baseline" | "ck-stream" | "packed-build" | "packed-query")) => options(&args[1..]).and_then(|o| {
            m.put("command", cmd);
            match cmd {
                "build" => cmd_build(&o, &mut m),
                "verify" => cmd_verify(&o, &mut m),
                "query" => cmd_query(&o, &mut m),
                "decode" => cmd_decode(&o, &mut m),
                "appmax" => cmd_appmax(&o, &mut m),
                "ck-stream" => cmd_ck_stream(&o, &mut m),
                "packed-build" => cmd_packed_build(&o, &mut m),
                "packed-query" => cmd_packed_query(&o, &mut m),
                _ => cmd_baseline(&o, &mut m),
            }
        }),
        _ => Err(Error("usage: mantis_bench build|verify|query|decode|appmax|baseline --key value ...".into())),
    };
    m.os("end");
    m.cgroup();
    match result {
        Ok(()) => {
            m.put("outcome", "completed");
            m.print();
            std::process::ExitCode::SUCCESS
        }
        Err(e) => {
            m.put("outcome", "error");
            m.print();
            eprintln!("error: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

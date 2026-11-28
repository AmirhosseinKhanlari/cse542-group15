//! Native benchmark for retrieval scores, packed kNN (histogram / partition) and the bitmap index.
//!
//!     native_bench run STAGE OUT [--repeats 3] [--suites retrieval,knn,wire] [--sizes 4000 16000 30000]
//!                      [--affinity 0x4] [--budget-mib 512]
//!     native_bench worker retrieval METHOD STAGE SIZE OUTFILE
//!     native_bench worker knn METHOD STAGE SIZE CONFIGS SHARDS OUTFILE
//!
//! STAGE comes from `python -m experiments.rust_native_stage` (certified inputs and oracles). Every trial
//! runs in a fresh worker process, optionally pinned to one logical CPU, in rotated arm order. Its outputs
//! must equal the staged oracle byte for byte or the run stops. OUT must not exist.
//!
//! Each worker measures: build time; persistent array bytes; exact heap bytes from a counting global
//! allocator (peak during build above the pre-build heap, peak during queries above the post-build heap,
//! and the scratch an index retains); the process working set at phase ends, its 5 ms sampled peak per
//! phase and the OS lifetime peak (a sampler also enforces the RSS budget); one untimed warmup window,
//! then 200-row windows over all queries (throughput and amortized per-query latency) and 256 individual
//! one-query calls (actual per-query latency).

#[cfg(feature = "profile-alloc")]
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use flow_index::npy::{self, Npy};
use flow_index::{
    contiguous_shards, with_matrix, AnyIndex, ArrayRef, Bin, BitmapKnnIndex, Error, Histogram, KnnIndex, MatrixRef, Method, Params,
    Result, RetrievalStats, Shard, Votes, WeightedKnnIndex, WeightedLayout,
};

// ------------------------------------------------------------------------------- counting allocator

#[cfg(feature = "profile-alloc")]
struct Counting;
static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

#[cfg(feature = "profile-alloc")]
fn grew(n: usize) {
    let now = CURRENT.fetch_add(n, Relaxed) + n;
    PEAK.fetch_max(now, Relaxed);
}

#[cfg(feature = "profile-alloc")]
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            grew(l.size());
        }
        p
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc_zeroed(l) };
        if !p.is_null() {
            grew(l.size());
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
        CURRENT.fetch_sub(l.size(), Relaxed);
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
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

#[cfg(feature = "profile-alloc")]
#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Restart peak tracking at the current heap size and return it.
fn heap_mark() -> usize {
    let now = CURRENT.load(Relaxed);
    PEAK.store(now, Relaxed);
    now
}

/// A counted heap quantity, or -1 when the counting allocator is not compiled in (`--features profile-alloc`).
/// (From experiment/local-research-followups 91f35cd.)
fn heap(bytes: usize) -> i64 {
    if cfg!(feature = "profile-alloc") { bytes as i64 } else { -1 }
}

// ------------------------------------------------------------------------------------- kNN arms

/// The native kNN arms by name. `*-kstop` are the opt-in k-aware bitmap extractions (Ck / Dk) and `weighted-*` the
/// opt-in weighted row-dedup arms (Bw), all from experiment/local-research-followups (91f35cd, 6b3a55e).
const KNN_METHODS: [&str; 8] = [
    "histogram",
    "partition",
    "bitmap-histogram",
    "color-bitmap-histogram",
    "bitmap-histogram-kstop",
    "color-bitmap-histogram-kstop",
    "weighted-histogram",
    "weighted-histogram-vectors",
];

enum KnnArm {
    Packed(KnnIndex, Method),
    /// The flag selects the k-aware extraction.
    Bitmap(BitmapKnnIndex, bool),
    Weighted(WeightedKnnIndex),
}

impl KnnArm {
    fn build<T: Bin>(method: &str, r: MatrixRef<'_, T>, counts: &[i64], labels: &[i64], classes: usize) -> Result<Self> {
        Ok(match method {
            "histogram" | "partition" => {
                KnnArm::Packed(KnnIndex::new(r, counts, labels, Some(classes as u64), 32, 2048, 4096)?, Method::parse(method)?)
            }
            "bitmap-histogram" => KnnArm::Bitmap(BitmapKnnIndex::new(r, counts, labels, classes, false)?, false),
            "color-bitmap-histogram" => KnnArm::Bitmap(BitmapKnnIndex::new(r, counts, labels, classes, true)?, false),
            "bitmap-histogram-kstop" => KnnArm::Bitmap(BitmapKnnIndex::new(r, counts, labels, classes, false)?, true),
            "color-bitmap-histogram-kstop" => KnnArm::Bitmap(BitmapKnnIndex::new(r, counts, labels, classes, true)?, true),
            "weighted-histogram" => KnnArm::Weighted(WeightedKnnIndex::new(r, counts, labels, classes)?),
            "weighted-histogram-vectors" => {
                KnnArm::Weighted(WeightedKnnIndex::with_layout(r, counts, labels, classes, WeightedLayout::Vectors)?)
            }
            _ => return Err(Error(format!("unknown kNN method {method} (one of {})", KNN_METHODS.join(", ")))),
        })
    }

    fn retrieve<T: Bin>(
        &mut self,
        q: MatrixRef<'_, T>,
        configs: &[(i64, i64)],
        shards: Option<&[Shard]>,
        stats: &mut RetrievalStats,
        levels: &mut u64,
    ) -> Result<Votes> {
        match self {
            KnnArm::Packed(index, method) => index.retrieve_many(q, configs, *method, shards, stats),
            KnnArm::Bitmap(index, false) => index.retrieve_many(q, configs),
            KnnArm::Bitmap(index, true) => index.histogram_kstop(q, configs, Some(levels))?.votes(configs),
            KnnArm::Weighted(index) => index.retrieve_many(q, configs),
        }
    }

    /// Untimed verification output: the class-by-distance cells each arm computes. For the k-stop arms
    /// cells above each configuration's cutoff are zero by design (vote-sufficient, not a full histogram).
    fn cells<T: Bin>(&mut self, q: MatrixRef<'_, T>, configs: &[(i64, i64)]) -> Result<Histogram> {
        let radius = configs.iter().map(|&(_, r)| r).max().unwrap_or(0).max(0);
        match self {
            KnnArm::Packed(index, _) => index.histogram(q, Some(radius)),
            KnnArm::Bitmap(index, false) => index.histogram(q, (radius as usize).min(q.cols())),
            KnnArm::Bitmap(index, true) => index.histogram_kstop(q, configs, None),
            KnnArm::Weighted(index) => index.histogram(q, (radius as usize).min(q.cols())),
        }
    }

    fn rows(&self) -> usize {
        match self {
            KnnArm::Packed(i, _) => i.rows(),
            KnnArm::Bitmap(i, _) => i.rows(),
            KnnArm::Weighted(i) => i.rows(),
        }
    }

    /// Logical array payload (never a measured memory figure).
    fn persistent_bytes(&self) -> usize {
        match self {
            KnnArm::Packed(i, _) => flow_index::resident_bytes(&i.arrays()) + i.label_bytes(),
            KnnArm::Bitmap(i, _) => i.persistent_bytes(),
            KnnArm::Weighted(i) => i.persistent_bytes(),
        }
    }

    /// Bitmap posting groups (tokens or color classes); 0 for the packed and weighted arms.
    fn posting_groups(&self) -> usize {
        match self {
            KnnArm::Bitmap(i, _) => i.posting_groups(),
            _ => 0,
        }
    }

    fn distinct_rows(&self) -> usize {
        match self {
            KnnArm::Weighted(i) => i.distinct_rows(),
            _ => self.rows(),
        }
    }

    /// Query scratch the index retains between calls (the bitmap and weighted arms allocate per call).
    fn scratch_bytes(&self) -> usize {
        match self {
            KnnArm::Packed(i, _) => i.scratch_bytes(),
            _ => 0,
        }
    }
}

// ------------------------------------------------------------------------------- OS memory probes

#[cfg(windows)]
mod os {
    use std::ffi::c_void;

    #[repr(C)]
    struct Counters {
        cb: u32,
        page_faults: u32,
        peak_working_set: usize,
        working_set: usize,
        quota: [usize; 4],
        pagefile: usize,
        peak_pagefile: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn K32GetProcessMemoryInfo(process: *mut c_void, counters: *mut Counters, cb: u32) -> i32;
        fn SetProcessAffinityMask(process: *mut c_void, mask: usize) -> i32;
    }

    fn counters() -> Option<Counters> {
        let mut c = Counters { cb: std::mem::size_of::<Counters>() as u32, page_faults: 0, peak_working_set: 0, working_set: 0, quota: [0; 4], pagefile: 0, peak_pagefile: 0 };
        (unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } != 0).then_some(c)
    }

    pub const RSS: &str = "working set (K32GetProcessMemoryInfo)";

    pub fn rss() -> i64 {
        counters().map_or(-1, |c| c.working_set as i64)
    }

    pub fn peak() -> i64 {
        counters().map_or(-1, |c| c.peak_working_set as i64)
    }

    pub fn pin(mask: u64) -> bool {
        unsafe { SetProcessAffinityMask(GetCurrentProcess(), mask as usize) != 0 }
    }
}

#[cfg(target_os = "linux")]
mod os {
    pub const RSS: &str = "VmRSS / VmHWM (/proc/self/status)";

    fn status(field: &str) -> i64 {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| s.lines().find(|l| l.starts_with(field)).and_then(|l| l.split_whitespace().nth(1)?.parse::<i64>().ok()))
            .map_or(-1, |kib| kib * 1024)
    }

    pub fn rss() -> i64 {
        status("VmRSS:")
    }

    pub fn peak() -> i64 {
        status("VmHWM:")
    }

    unsafe extern "C" {
        fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
    }

    pub fn pin(mask: u64) -> bool {
        let set = [mask, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        unsafe { sched_setaffinity(0, std::mem::size_of_val(&set), set.as_ptr()) == 0 }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod os {
    pub const RSS: &str = "unavailable (lifetime peak from getrusage on macOS)";

    pub fn rss() -> i64 {
        -1
    }

    #[cfg(target_os = "macos")]
    pub fn peak() -> i64 {
        #[repr(C)]
        struct Rusage {
            times: [i64; 4],
            fields: [i64; 14],
        }
        unsafe extern "C" {
            fn getrusage(who: i32, usage: *mut Rusage) -> i32;
        }
        let mut u = Rusage { times: [0; 4], fields: [0; 14] };
        if unsafe { getrusage(0, &mut u) } == 0 { u.fields[0] } else { -1 }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn peak() -> i64 {
        -1
    }

    pub fn pin(_mask: u64) -> bool {
        false
    }
}

const PHASES: [&str; 3] = ["load", "build", "query"];
static PHASE: AtomicUsize = AtomicUsize::new(0);
static PHASE_PEAK: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
static STOP: AtomicBool = AtomicBool::new(false);

/// Sample the working set every 5 ms into the current phase's peak; stop the process over budget.
fn start_sampler(budget: u64) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        while !STOP.load(Relaxed) {
            let rss = os::rss();
            if rss >= 0 {
                PHASE_PEAK[PHASE.load(Relaxed)].fetch_max(rss as u64, Relaxed);
                if rss as u64 > budget {
                    println!("outcome over_budget");
                    println!("rss_at_stop_bytes {rss}");
                    std::process::exit(3);
                }
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    })
}

// ------------------------------------------------------------------------------- worker

fn percentile(values: &[f64], q: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    if v.is_empty() {
        return f64::NAN;
    }
    let pos = (v.len() - 1) as f64 * q;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    v[lo] + (v[hi] - v[lo]) * (pos - lo as f64) // NumPy's default linear interpolation
}

/// The 256 evenly spaced individual queries of the existing harness.
fn single_positions(n: usize) -> Vec<usize> {
    let k = 256.min(n);
    (0..k).map(|i| if k > 1 { i * (n - 1) / (k - 1) } else { 0 }).collect()
}

struct Metrics(Vec<(String, String)>);

impl Metrics {
    fn put(&mut self, key: &str, value: impl ToString) {
        self.0.push((key.to_string(), value.to_string()));
    }

    fn timings(&mut self, prefix: &str, ns: &[u64], rows: usize) {
        let ms: Vec<f64> = ns.iter().map(|&x| x as f64 / 1e6).collect();
        self.put(&format!("{prefix}_calls"), ns.len());
        self.put(&format!("{prefix}_rows"), rows);
        self.put(&format!("{prefix}_total_ns"), ns.iter().sum::<u64>());
        self.put(&format!("{prefix}_p50_ms"), format!("{:.6}", percentile(&ms, 0.5)));
        self.put(&format!("{prefix}_p95_ms"), format!("{:.6}", percentile(&ms, 0.95)));
        self.put(&format!("{prefix}_p99_ms"), format!("{:.6}", percentile(&ms, 0.99)));
    }
}

fn read_counts(path: &Path) -> Result<Vec<i64>> {
    npy::read(path)?.to_i64()
}

fn phase_end(m: &mut Metrics, name: &str) {
    m.put(&format!("rss_after_{name}_bytes"), os::rss());
    m.put(&format!("lifetime_hwm_after_{name}_bytes"), os::peak());
}

fn phase_marker(name: &str) {
    if std::env::var_os("FLOW_BENCH_PHASE_MARKERS").is_some() {
        eprintln!("PHASE {name}");
    }
}

fn worker(args: &[String]) -> Result<()> {
    phase_marker("load");
    let budget = std::env::var("FLOW_BENCH_BUDGET_BYTES").ok().and_then(|v| v.parse().ok()).unwrap_or(512u64 << 20);
    let mut m = Metrics(Vec::new());
    m.put("allocation_tracking_enabled", cfg!(feature = "profile-alloc"));
    if let Some(mask) = std::env::var("FLOW_BENCH_AFFINITY").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()) {
        m.put("affinity_mask", format!("{mask:#x}"));
        m.put("affinity_applied", os::pin(mask));
    }
    let sampler = start_sampler(budget);
    let before_load = heap_mark();
    let (suite, method, stage) = (args[0].as_str(), args[1].as_str(), Path::new(&args[2]));
    let size: usize = args[3].parse().map_err(|_| Error("bad size".into()))?;
    let file = |name: &str| stage.join(format!("{size}_{name}.npy"));
    let reference = npy::read(file("reference"))?.to_matrix()?;
    let counts = read_counts(&file("counts"))?;
    let mut window_ns = Vec::new();
    let mut single_ns = Vec::new();
    match suite {
        "retrieval" => {
            let queries = npy::read(file("queries"))?.to_matrix()?;
            let out = PathBuf::from(&args[4]);
            let nq = with_matrix!(&queries, |q| q.rows());
            let mut scores: Vec<f64> = Vec::with_capacity(nq);
            phase_end(&mut m, "load");
            let before_build = heap_mark();
            PHASE.store(1, Relaxed);
            phase_marker("build");
            let start = Instant::now();
            let mut index = with_matrix!(&reference, |r| AnyIndex::build(method, r, &counts, Params::default()))?;
            m.put("build_ns", start.elapsed().as_nanos());
            m.put("build_heap_peak_bytes", heap(PEAK.load(Relaxed).saturating_sub(before_build)));
            m.put("index_heap_bytes", heap(CURRENT.load(Relaxed).saturating_sub(before_build)));
            m.put("persistent_bytes", flow_index::resident_bytes(&index.arrays()));
            phase_end(&mut m, "build");
            let before_query = heap_mark();
            PHASE.store(2, Relaxed);
            phase_marker("warmup");
            let singles = single_positions(nq);
            let mut single_scores = Vec::with_capacity(singles.len());
            with_matrix!(&queries, |q| {
                index.score(q.slice_rows(0, 200), None)?; // untimed warmup
                phase_marker("query");
                for start in (0..nq).step_by(200) {
                    let t = Instant::now();
                    let values = index.score(q.slice_rows(start, start + 200), None)?;
                    window_ns.push(t.elapsed().as_nanos() as u64);
                    scores.extend_from_slice(&values);
                }
                for &pos in &singles {
                    let t = Instant::now();
                    let values = index.score(q.slice_rows(pos, pos + 1), None)?;
                    single_ns.push(t.elapsed().as_nanos() as u64);
                    single_scores.push(values[0]);
                }
                Ok::<(), Error>(())
            })?;
            phase_marker("postquery");
            m.put("query_heap_peak_bytes", heap(PEAK.load(Relaxed).saturating_sub(before_query)));
            m.put("retained_scratch_bytes", index.scratch_bytes().map_or(-1, |b| b as i64));
            phase_end(&mut m, "query");
            for (&pos, &s) in singles.iter().zip(&single_scores) {
                if s.to_bits() != scores[pos].to_bits() {
                    return Err(Error(format!("single query {pos} differs from its window score")));
                }
            }
            m.put("queries", nq);
            npy::write(&out, &Npy::from_array(&[scores.len()], ArrayRef::F64(&scores)))?;
        }
        "knn" => {
            // Classes default to 2 (the existing certified stages); FLOW_BENCH_CLASSES overrides it.
            let classes: usize = std::env::var("FLOW_BENCH_CLASSES").ok().map_or(Ok(2), |v| v.parse())
                .map_err(|_| Error("bad FLOW_BENCH_CLASSES".into()))?;
            let labels = read_counts(&file("labels"))?;
            let queries = npy::read(file("knn_queries"))?.to_matrix()?;
            let configs: Vec<(i64, i64)> = args[4]
                .split('/')
                .map(|c| {
                    let (k, r) = c.split_once(':').expect("k:r");
                    (k.parse().expect("k"), r.parse().expect("r"))
                })
                .collect();
            let shard_count: usize = args[5].parse().map_err(|_| Error("bad shard count".into()))?;
            let out = PathBuf::from(&args[6]);
            let nq = with_matrix!(&queries, |q| q.rows());
            // Input phase: decoded reference, counts, labels and queries (the npy decode transient is in
            // load_heap_peak_bytes); the vote output is allocated after this mark.
            m.put("input_heap_bytes", heap(CURRENT.load(Relaxed).saturating_sub(before_load)));
            m.put("load_heap_peak_bytes", heap(PEAK.load(Relaxed).saturating_sub(before_load)));
            let mut votes: Vec<i64> = vec![0; configs.len() * nq * classes];
            m.put("output_bytes", votes.len() * 8);
            m.put("classes", classes);
            phase_end(&mut m, "load");
            let before_build = heap_mark();
            PHASE.store(1, Relaxed);
            phase_marker("build");
            let start = Instant::now();
            let mut arm = with_matrix!(&reference, |r| KnnArm::build(method, r, &counts, &labels, classes))?;
            m.put("build_ns", start.elapsed().as_nanos());
            let (build_peak, index_heap) = (PEAK.load(Relaxed).saturating_sub(before_build), CURRENT.load(Relaxed).saturating_sub(before_build));
            m.put("build_heap_peak_bytes", heap(build_peak));
            m.put("index_heap_bytes", heap(index_heap));
            m.put("build_temporary_peak_bytes", heap(build_peak.saturating_sub(index_heap)));
            m.put("persistent_bytes", arm.persistent_bytes());
            m.put("posting_groups", arm.posting_groups());
            m.put("distinct_rows", arm.distinct_rows());
            phase_end(&mut m, "build");
            if shard_count != 0 && !matches!(arm, KnnArm::Packed(..)) {
                return Err(Error("only the packed arms support simulated shards".into()));
            }
            let shards = (shard_count > 0).then(|| contiguous_shards(arm.rows(), shard_count)).transpose()?;
            if std::env::var_os("FLOW_BENCH_DROP_INPUT").is_some() {
                // Opt-in: free the decoded reference so the steady-state heap is index + queries + output.
                drop(reference);
                m.put("input_dropped", true);
            }
            m.put("steady_heap_bytes", heap(CURRENT.load(Relaxed)));
            let before_query = heap_mark();
            PHASE.store(2, Relaxed);
            phase_marker("warmup");
            let singles = single_positions(nq);
            let mut stats = RetrievalStats::default();
            let mut levels = 0u64;
            let mut ok = true;
            with_matrix!(&queries, |q| {
                let mut warm = RetrievalStats::default();
                arm.retrieve(q.slice_rows(0, 200.min(nq)), &configs, shards.as_deref(), &mut warm, &mut 0)?;
                phase_marker("query");
                for start in (0..nq).step_by(200) {
                    let block = q.slice_rows(start, (start + 200).min(nq));
                    let t = Instant::now();
                    let got = arm.retrieve(block, &configs, shards.as_deref(), &mut stats, &mut levels)?;
                    window_ns.push(t.elapsed().as_nanos() as u64);
                    for a in 0..configs.len() {
                        let w = block.rows() * classes;
                        for (i, row) in got.data[a * w..(a + 1) * w].chunks(classes).enumerate() {
                            let dst = (a * nq + start + i) * classes;
                            votes[dst..dst + classes].copy_from_slice(row);
                        }
                    }
                }
                for &pos in &singles {
                    let mut s = RetrievalStats::default();
                    let t = Instant::now();
                    let got = arm.retrieve(q.slice_rows(pos, pos + 1), &configs, shards.as_deref(), &mut s, &mut 0)?;
                    single_ns.push(t.elapsed().as_nanos() as u64);
                    for a in 0..configs.len() {
                        ok &= got.data[a * classes..(a + 1) * classes] == votes[(a * nq + pos) * classes..(a * nq + pos + 1) * classes];
                    }
                }
                Ok::<(), Error>(())
            })?;
            phase_marker("postquery");
            m.put("query_heap_peak_bytes", heap(PEAK.load(Relaxed).saturating_sub(before_query)));
            m.put("retained_scratch_bytes", arm.scratch_bytes());
            phase_end(&mut m, "query");
            if !ok {
                return Err(Error("a single-query answer differs from its window answer".into()));
            }
            for (k, v) in [
                ("distance_ns", stats.distance_ns),
                ("aggregation_ns", stats.aggregation_ns),
                ("extraction_ns", stats.extraction_ns),
                ("encode_ns", stats.encode_ns),
                ("decode_ns", stats.decode_ns),
                ("merge_ns", stats.merge_ns),
                ("wire_bytes", stats.wire_bytes),
                ("messages", stats.messages),
                ("largest_message_bytes", stats.largest_message_bytes),
                ("kstop_levels", levels),
            ] {
                m.put(k, v);
            }
            m.put("queries", nq);
            m.put("configurations", configs.len());
            npy::write(&out, &Npy::from_array(&[configs.len(), nq, classes], ArrayRef::I64(&votes)))?;
            // Opt-in, after all timing: the arm's own class-by-distance cells for an exact-count oracle check.
            if let Some(path) = std::env::var_os("FLOW_BENCH_CELLS_OUT") {
                let hist = with_matrix!(&queries, |q| arm.cells(q, &configs))?;
                let cells: Vec<i64> = hist.counts.iter().map(|&c| c as i64).collect();
                npy::write(PathBuf::from(path), &Npy::from_array(&[hist.queries, hist.classes, hist.max_distance + 1], ArrayRef::I64(&cells)))?;
            }
        }
        other => return Err(Error(format!("unknown suite {other}"))),
    }
    m.timings("window", &window_ns, 200);
    m.timings("single", &single_ns, 1);
    STOP.store(true, Relaxed);
    sampler.join().ok();
    for (i, p) in PHASES.iter().enumerate() {
        m.put(&format!("sampled_{p}_peak_bytes"), PHASE_PEAK[i].load(Relaxed));
    }
    m.put("os_peak_bytes", os::peak());
    phase_marker("complete");
    m.put("outcome", "completed");
    let mut stdout = std::io::stdout().lock();
    for (k, v) in &m.0 {
        writeln!(stdout, "{k} {v}")?;
    }
    Ok(())
}

// ------------------------------------------------------------------------------- supervisor

struct Stage {
    sizes: Vec<usize>,
    knn_queries: usize,
    grid: Vec<String>,
    synthetic: bool,
    workload: String,
}

fn read_stage(dir: &Path) -> Result<Stage> {
    let text = fs::read_to_string(dir.join("stage.txt"))?;
    let map: BTreeMap<&str, &str> = text.lines().filter_map(|l| l.split_once(' ')).collect();
    let get = |k: &str| map.get(k).copied().ok_or_else(|| Error(format!("stage.txt lacks {k}")));
    Ok(Stage {
        sizes: get("sizes")?.split_whitespace().map(|s| s.parse().expect("size")).collect(),
        knn_queries: get("knn_queries")?.parse().map_err(|_| Error("bad knn_queries".into()))?,
        grid: get("grid")?.split_whitespace().map(String::from).collect(),
        synthetic: get("synthetic")? == "true",
        workload: get("workload_sha256")?.to_string(),
    })
}

#[derive(Clone)]
struct Trial {
    tag: String,
    suite: &'static str,
    method: String,
    size: usize,
    group: String,
    configs: Vec<usize>, // grid indices (kNN)
    shards: usize,
    repeat: usize,
}

const RETRIEVAL_ARMS: [&str; 5] = ["bounded", "bounded-inverted", "bounded-color-word", "bounded-color-direct", "bitmap-opt"];
const KNN_ARMS: [&str; 4] = ["histogram", "partition", "bitmap-histogram", "color-bitmap-histogram"];

fn rotate<T: Clone>(v: &[T], by: usize) -> Vec<T> {
    let by = by % v.len();
    v[by..].iter().chain(&v[..by]).cloned().collect()
}

fn plan(stage: &Stage, sizes: &[usize], suites: &[String], repeats: usize) -> Vec<Trial> {
    let mut trials = Vec::new();
    let mut groups: Vec<(String, Vec<usize>)> = vec![("grid".into(), (0..stage.grid.len()).collect())];
    for (i, c) in stage.grid.iter().enumerate() {
        groups.push((format!("k{}", c.replace(':', "r")), vec![i]));
    }
    for rep in 0..repeats {
        for &size in sizes {
            if suites.iter().any(|s| s == "retrieval") {
                for arm in rotate(&RETRIEVAL_ARMS, rep) {
                    trials.push(Trial { tag: format!("retrieval_{size}_{arm}_{rep}"), suite: "retrieval", method: arm.into(), size, group: "-".into(), configs: vec![], shards: 0, repeat: rep });
                }
            }
            let mut knn_plans: Vec<(&'static str, Vec<usize>)> = Vec::new();
            if suites.iter().any(|s| s == "knn") {
                knn_plans.push(("knn", vec![0, 4]));
            }
            if rep == 0 && suites.iter().any(|s| s == "wire") {
                knn_plans.push(("wire", vec![1, 2, 8]));
            }
            for (suite, shard_counts) in knn_plans {
                for (name, configs) in &groups {
                    for &s in &shard_counts {
                        for arm in rotate(&KNN_ARMS, rep) {
                            if s != 0 && arm.contains("bitmap") { continue; }
                            trials.push(Trial { tag: format!("{suite}_{size}_{name}_s{s}_{arm}_{rep}"), suite, method: arm.into(), size, group: name.clone(), configs: configs.clone(), shards: s, repeat: rep });
                        }
                    }
                }
            }
        }
    }
    trials
}

fn verify(trial: &Trial, stage_dir: &Path, out: &Path, nq_knn: usize) -> Result<()> {
    let got = npy::read(out)?;
    if trial.suite == "retrieval" {
        let want = npy::read(stage_dir.join(format!("{}_scores.npy", trial.size)))?;
        if got != want {
            return Err(Error(format!("{}: scores differ from the certified oracle", trial.tag)));
        }
        return Ok(());
    }
    let oracle = npy::read(stage_dir.join(format!("{}_knn_votes.npy", trial.size)))?;
    let per = nq_knn * 2 * 8;
    let mut want = Vec::with_capacity(trial.configs.len() * per);
    for &a in &trial.configs {
        want.extend_from_slice(&oracle.bytes[a * per..(a + 1) * per]);
    }
    if got.bytes != want || got.descr != "<i8" || got.shape != [trial.configs.len(), nq_knn, 2] {
        return Err(Error(format!("{}: kNN votes differ from the unpacked oracle", trial.tag)));
    }
    Ok(())
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    match v.len() {
        0 => f64::NAN,
        n if n % 2 == 1 => v[n / 2],
        n => (v[n / 2 - 1] + v[n / 2]) / 2.0,
    }
}

fn run(args: &[String]) -> Result<()> {
    let (stage_dir, out_dir) = (PathBuf::from(&args[0]), PathBuf::from(&args[1]));
    let mut repeats = 3usize;
    let mut suites = vec!["retrieval".to_string(), "knn".into(), "wire".into()];
    let mut sizes: Option<Vec<usize>> = None;
    let mut affinity: Option<String> = None;
    let mut budget_mib = 512u64;
    let mut it = args[2..].iter();
    while let Some(flag) = it.next() {
        let mut value = || it.next().cloned().ok_or_else(|| Error(format!("{flag} needs a value")));
        match flag.as_str() {
            "--repeats" => repeats = value()?.parse().map_err(|_| Error("bad --repeats".into()))?,
            "--suites" => suites = value()?.split(',').map(String::from).collect(),
            "--sizes" => sizes = Some(value()?.split(',').map(|s| s.parse().expect("size")).collect()),
            "--affinity" => affinity = Some(value()?),
            "--budget-mib" => budget_mib = value()?.parse().map_err(|_| Error("bad --budget-mib".into()))?,
            other => return Err(Error(format!("unknown option {other}"))),
        }
    }
    let stage = read_stage(&stage_dir)?;
    let sizes = sizes.unwrap_or_else(|| stage.sizes.clone());
    if out_dir.exists() {
        return Err(Error(format!("{} already exists; refusing to overwrite", out_dir.display())));
    }
    fs::create_dir_all(out_dir.join("trials"))?;
    let exe = std::env::current_exe()?;
    let features: Vec<&str> = [
        ("sse4.2", cfg!(target_feature = "sse4.2")),
        ("popcnt", cfg!(target_feature = "popcnt")),
        ("avx2", cfg!(target_feature = "avx2")),
        ("avx512f", cfg!(target_feature = "avx512f")),
        ("neon", cfg!(target_feature = "neon")),
    ]
    .iter()
    .filter(|f| f.1)
    .map(|f| f.0)
    .collect();
    let mut info = vec![
        format!("workload_sha256 {}", stage.workload),
        format!("synthetic {}", stage.synthetic),
        format!("os {} {}", std::env::consts::OS, std::env::consts::ARCH),
        format!("processor {}", std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "unknown".into())),
        format!("compiled_target_features {}", if features.is_empty() { "baseline".into() } else { features.join(",") }),
        format!("debug_assertions {}", cfg!(debug_assertions)),
        format!("rss_source {}", os::RSS),
        format!("repeats {repeats}"),
        format!("suites {}", suites.join(",")),
        format!("sizes {}", sizes.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(",")),
        format!("affinity {}", affinity.clone().unwrap_or_else(|| "none".into())),
        format!("budget_mib {budget_mib}"),
        format!("knn_queries {}", stage.knn_queries),
        format!("grid {}", stage.grid.join(" ")),
    ];
    info.push(format!("command {}", std::env::args().collect::<Vec<_>>().join(" ")));
    fs::write(out_dir.join("plan.txt"), info.join("\n") + "\n")?;

    let trials = plan(&stage, &sizes, &suites, repeats);
    let mut records: Vec<(Trial, BTreeMap<String, String>)> = Vec::new();
    for (n, trial) in trials.iter().enumerate() {
        let out = out_dir.join("trials").join(format!("{}.npy", trial.tag));
        let mut cmd = Command::new(&exe);
        cmd.arg("worker").arg(if trial.suite == "retrieval" { "retrieval" } else { "knn" }).arg(&trial.method).arg(&stage_dir).arg(trial.size.to_string());
        if trial.suite != "retrieval" {
            let configs: Vec<&str> = trial.configs.iter().map(|&a| stage.grid[a].as_str()).collect();
            cmd.arg(configs.join("/")).arg(trial.shards.to_string());
        }
        cmd.arg(&out).env("FLOW_BENCH_BUDGET_BYTES", (budget_mib << 20).to_string());
        if let Some(mask) = &affinity {
            cmd.env("FLOW_BENCH_AFFINITY", mask);
        }
        let output = cmd.output()?;
        let text = String::from_utf8_lossy(&output.stdout);
        let mut map: BTreeMap<String, String> =
            text.lines().filter_map(|l| l.split_once(' ').map(|(k, v)| (k.to_string(), v.to_string()))).collect();
        if !output.status.success() || map.get("outcome").map(String::as_str) != Some("completed") {
            fs::write(out_dir.join("trials").join(format!("{}.failed.txt", trial.tag)), format!("{text}\n{}", String::from_utf8_lossy(&output.stderr)))?;
            return Err(Error(format!("{}: worker failed ({}); see trials/{}.failed.txt", trial.tag, output.status, trial.tag)));
        }
        verify(trial, &stage_dir, &out, stage.knn_queries)?;
        fs::remove_file(&out)?;
        for (k, v) in [
            ("suite", trial.suite.to_string()),
            ("method", trial.method.clone()),
            ("size", trial.size.to_string()),
            ("group", trial.group.clone()),
            ("shards", trial.shards.to_string()),
            ("repeat", trial.repeat.to_string()),
            ("verified", "true".into()),
        ] {
            map.insert(k.into(), v);
        }
        let body: String = map.iter().map(|(k, v)| format!("{k} {v}\n")).collect();
        fs::write(out_dir.join("trials").join(format!("{}.txt", trial.tag)), body)?;
        println!("[{}/{}] {} verified", n + 1, trials.len(), trial.tag);
        records.push((trial.clone(), map));
    }
    summarize(&out_dir, &records)?;
    println!("{} trials verified -> {}", records.len(), out_dir.display());
    Ok(())
}

/// (suite, size, method, group, shards)
type GroupKey = (String, usize, String, String, usize);

/// `summary.tsv`: medians over repeats of every numeric metric per (suite, size, method, group, shards).
fn summarize(out: &Path, records: &[(Trial, BTreeMap<String, String>)]) -> Result<()> {
    let mut groups: BTreeMap<GroupKey, Vec<&BTreeMap<String, String>>> = BTreeMap::new();
    for (t, m) in records {
        groups.entry((t.suite.to_string(), t.size, t.method.clone(), t.group.clone(), t.shards)).or_default().push(m);
    }
    let mut keys: Vec<String> = records.iter().flat_map(|(_, m)| m.keys().cloned()).collect();
    keys.sort();
    keys.dedup();
    let numeric: Vec<&String> = keys
        .iter()
        .filter(|k| records.iter().all(|(_, m)| m.get(*k).is_none_or(|v| v.parse::<f64>().is_ok())))
        .filter(|k| !matches!(k.as_str(), "size" | "shards" | "repeat"))
        .collect();
    let mut tsv = String::from("suite\tsize\tmethod\tgroup\tshards\ttrials");
    for k in &numeric {
        tsv.push('\t');
        tsv.push_str(k);
    }
    tsv.push('\n');
    for ((suite, size, method, group, shards), ms) in &groups {
        tsv.push_str(&format!("{suite}\t{size}\t{method}\t{group}\t{shards}\t{}", ms.len()));
        for k in &numeric {
            let v: Vec<f64> = ms.iter().filter_map(|m| m.get(*k)?.parse().ok()).collect();
            tsv.push_str(&format!("\t{}", median(v)));
        }
        tsv.push('\n');
    }
    fs::write(out.join("summary.tsv"), tsv)?;
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("worker") if args.len() >= 6 => worker(&args[1..]),
        Some("run") if args.len() >= 3 => run(&args[1..]),
        _ => Err(Error("usage: native_bench run STAGE OUT [options] | native_bench worker ...".into())),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

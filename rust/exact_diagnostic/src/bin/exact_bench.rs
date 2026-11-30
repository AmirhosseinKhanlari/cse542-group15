//! Exact-retrieval benchmark for the categorical flow metric.
//!
//!     exact-bench worker ARM STAGE SIZE OUT
//!     exact-bench run STAGE OUT [--arms a,b] [--sizes 4000,16000,30000] [--repeats 5]
//!
//! STAGE holds `{size}_reference.npy`, `{size}_queries.npy`, `{size}_counts.npy` and the certified
//! `{size}_scores.npy` oracle. Each worker builds one arm, warms up on 200 queries, times 200-row
//! calls over every query, then times 256 evenly spaced single-query calls. Every score is compared
//! bit-for-bit with the oracle before the trial is accepted. `topk` writes the exact top-10 rows and
//! distances for the independent recall oracle.
//!
//! The process is single-threaded. `run` starts a fresh process per trial and rotates arm order.

#[cfg(feature = "profile-alloc")]
use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use exact_diagnostic::{BuildOptions, ExactIndex, Order};
use flow_index::npy::{self, AnyMatrix, Npy};
use flow_index::{sha256, ArrayRef, BoundedBruteForce, Error, MatrixRef, Result};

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

fn heap_mark() -> usize {
    #[cfg(feature = "profile-alloc")]
    {
        let now = CURRENT.load(Relaxed);
        PEAK.store(now, Relaxed);
        now
    }
    #[cfg(not(feature = "profile-alloc"))]
    {
        0
    }
}

fn heap_peak() -> usize {
    #[cfg(feature = "profile-alloc")]
    {
        PEAK.load(Relaxed)
    }
    #[cfg(not(feature = "profile-alloc"))]
    {
        0
    }
}

// ------------------------------------------------------------------------------- OS memory

#[cfg(target_os = "macos")]
mod os {
    pub const RSS: &str = "unavailable (lifetime peak from getrusage on macOS)";

    pub fn rss() -> i64 {
        -1
    }

    #[repr(C)]
    struct Rusage {
        times: [i64; 4],
        fields: [i64; 14],
    }

    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut Rusage) -> i32;
    }

    pub fn peak() -> i64 {
        let mut u = Rusage { times: [0; 4], fields: [0; 14] };
        if unsafe { getrusage(0, &mut u) } == 0 {
            u.fields[0]
        } else {
            -1
        }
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
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
mod os {
    pub const RSS: &str = "unavailable";
    pub fn rss() -> i64 {
        -1
    }
    pub fn peak() -> i64 {
        -1
    }
}

// ------------------------------------------------------------------------------- helpers

fn percentile(values: &[f64], q: f64) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    if v.is_empty() {
        return f64::NAN;
    }
    let pos = (v.len() - 1) as f64 * q;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    v[lo] + (v[hi] - v[lo]) * (pos - lo as f64)
}

fn read_i16(path: &Path) -> Result<(Vec<i16>, usize, usize)> {
    match npy::read(path)?.to_matrix()? {
        AnyMatrix::I16(m) => Ok((m.data().to_vec(), m.rows(), m.cols())),
        _ => Err(Error(format!("{}: expected int16", path.display()))),
    }
}

fn read_f64(path: &Path) -> Result<Vec<f64>> {
    let array = npy::read(path)?;
    if &array.descr[1..] != "f8" {
        return Err(Error(format!("{}: expected float64", path.display())));
    }
    Ok(array
        .bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().expect("8-byte chunk")))
        .collect())
}

fn score_hash(scores: &[f64]) -> String {
    let mut bytes = Vec::with_capacity(scores.len() * 8);
    for &s in scores {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    sha256::hex(&bytes)
}

fn single_positions(n: usize) -> Vec<usize> {
    let k = 256.min(n);
    (0..k).map(|i| if k > 1 { i * (n - 1) / (k - 1) } else { 0 }).collect()
}

// ------------------------------------------------------------------------------- arms

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    Bounded,
    Dedup,
    DedupHash,
    FilterNatural,
    FilterGini,
    FilterGiniMult,
    FilterBlock8,
    FilterBlock16,
    FilterBlock32,
    FilterChunk32,
    FilterChunk64,
    FilterChunk128,
    TopK,
}

impl Arm {
    fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "bounded" => Arm::Bounded,
            "dedup" => Arm::Dedup,
            "dedup-hash" => Arm::DedupHash,
            "filter-natural" => Arm::FilterNatural,
            "filter-gini" => Arm::FilterGini,
            "filter-gini-mult" => Arm::FilterGiniMult,
            "filter-block8" => Arm::FilterBlock8,
            "filter-block16" => Arm::FilterBlock16,
            "filter-block32" => Arm::FilterBlock32,
            "filter-chunk32" => Arm::FilterChunk32,
            "filter-chunk64" => Arm::FilterChunk64,
            "filter-chunk128" => Arm::FilterChunk128,
            "topk" => Arm::TopK,
            _ => return Err(Error(format!("unknown arm {name}"))),
        })
    }

    fn name(self) -> &'static str {
        match self {
            Arm::Bounded => "bounded",
            Arm::Dedup => "dedup",
            Arm::DedupHash => "dedup-hash",
            Arm::FilterNatural => "filter-natural",
            Arm::FilterGini => "filter-gini",
            Arm::FilterGiniMult => "filter-gini-mult",
            Arm::FilterBlock8 => "filter-block8",
            Arm::FilterBlock16 => "filter-block16",
            Arm::FilterBlock32 => "filter-block32",
            Arm::FilterChunk32 => "filter-chunk32",
            Arm::FilterChunk64 => "filter-chunk64",
            Arm::FilterChunk128 => "filter-chunk128",
            Arm::TopK => "topk",
        }
    }

    fn block(self) -> Option<usize> {
        match self {
            Arm::FilterNatural | Arm::FilterGini | Arm::FilterGiniMult => Some(1),
            Arm::FilterBlock8 => Some(8),
            Arm::FilterBlock16 => Some(16),
            Arm::FilterBlock32 => Some(32),
            _ => None,
        }
    }

    fn chunk(self) -> Option<usize> {
        match self {
            Arm::FilterChunk32 => Some(32),
            Arm::FilterChunk64 => Some(64),
            Arm::FilterChunk128 => Some(128),
            _ => None,
        }
    }

    fn options(self) -> BuildOptions {
        match self {
            Arm::Dedup => BuildOptions { dedup: true, order: Order::Natural, sort_by_multiplicity: false, hash: false },
            Arm::DedupHash => {
                BuildOptions { dedup: true, order: Order::Natural, sort_by_multiplicity: false, hash: true }
            }
            Arm::FilterNatural => {
                BuildOptions { dedup: true, order: Order::Natural, sort_by_multiplicity: false, hash: true }
            }
            Arm::FilterGini => BuildOptions { dedup: true, order: Order::Gini, sort_by_multiplicity: false, hash: true },
            Arm::FilterGiniMult | Arm::FilterBlock8 | Arm::FilterBlock16 | Arm::FilterBlock32 => {
                BuildOptions { dedup: true, order: Order::Gini, sort_by_multiplicity: true, hash: true }
            }
            Arm::FilterChunk32 | Arm::FilterChunk64 | Arm::FilterChunk128 => {
                BuildOptions { dedup: true, order: Order::Gini, sort_by_multiplicity: false, hash: true }
            }
            Arm::TopK => BuildOptions { dedup: false, order: Order::Natural, sort_by_multiplicity: false, hash: false },
            Arm::Bounded => BuildOptions::default(),
        }
    }
}

enum Runner {
    Bounded(BoundedBruteForce),
    Exact(ExactIndex, usize),
    ExactChunked(ExactIndex, usize),
}

impl Runner {
    fn score_rows(&mut self, queries: &[i16], features: usize, start: usize, count: usize) -> Vec<f64> {
        match self {
            Runner::Bounded(index) => {
                let matrix = MatrixRef::new(count, features, &queries[start * features..(start + count) * features])
                    .expect("query slice shape");
                index.score(matrix).expect("bounded score")
            }
            Runner::Exact(index, block) => {
                let q = &queries[start * features..(start + count) * features];
                if *block == 1 {
                    index.score_many(q, count)
                } else {
                    index.score_block(q, count, *block)
                }
            }
            Runner::ExactChunked(index, chunk) => {
                index.score_many_chunked(&queries[start * features..(start + count) * features], count, *chunk)
            }
        }
    }

    fn score_one(&mut self, queries: &[i16], features: usize, row: usize) -> f64 {
        match self {
            Runner::Bounded(index) => {
                let matrix = MatrixRef::new(1, features, &queries[row * features..(row + 1) * features])
                    .expect("query row shape");
                index.score(matrix).expect("bounded score")[0]
            }
            Runner::Exact(index, _) => index.score_one(&queries[row * features..(row + 1) * features]),
            Runner::ExactChunked(index, chunk) => {
                index.score_one_chunked(&queries[row * features..(row + 1) * features], *chunk)
            }
        }
    }

    fn persistent_bytes(&self) -> usize {
        match self {
            Runner::Bounded(index) => flow_index::resident_bytes(&index.arrays()),
            Runner::Exact(index, _) => index.persistent_bytes(),
            Runner::ExactChunked(index, _) => index.persistent_bytes(),
        }
    }

    fn scratch_bytes(&self) -> i64 {
        match self {
            Runner::Bounded(index) => index.scratch_bytes() as i64,
            Runner::Exact(_, _) => 0,
            Runner::ExactChunked(_, _) => 0,
        }
    }

    fn stored_rows(&self) -> usize {
        match self {
            Runner::Bounded(index) => index.rows(),
            Runner::Exact(index, _) => index.stored_rows(),
            Runner::ExactChunked(index, _) => index.stored_rows(),
        }
    }
}

// ------------------------------------------------------------------------------- worker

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

fn worker(args: &[String]) -> Result<()> {
    let (arm_name, stage, size, out) = (args[0].as_str(), Path::new(&args[1]), args[2].parse::<usize>().map_err(|_| Error("bad size".into()))?, Path::new(&args[3]));
    let arm = Arm::parse(arm_name)?;
    let file = |name: &str| stage.join(format!("{size}_{name}.npy"));
    let (reference, rows, features) = read_i16(&file("reference"))?;
    let (queries, query_rows, query_features) = read_i16(&file("queries"))?;
    if query_features != features {
        return Err(Error("query/reference feature count mismatch".into()));
    }
    let counts_i64 = npy::read(file("counts"))?.to_i64()?;
    let counts: Vec<u32> = counts_i64.iter().map(|&c| c as u32).collect();
    if counts.len() != features {
        return Err(Error("bin count length mismatch".into()));
    }
    let oracle = read_f64(&file("scores"))?;
    if oracle.len() != query_rows {
        return Err(Error("oracle length mismatch".into()));
    }

    let mut m = Metrics(Vec::new());
    m.put("arm", arm.name());
    m.put("size", size);
    m.put("reference_rows", rows);
    m.put("queries", query_rows);
    m.put("features", features);
    m.put("allocation_tracking_enabled", cfg!(feature = "profile-alloc"));
    m.put("rss_source", os::RSS);
    m.put("compiled_neon", cfg!(target_feature = "neon"));
    m.put("oracle_exact_rate", format!("{:.6}", oracle.iter().filter(|&&s| s == 1.0).count() as f64 / query_rows as f64));

    let before_build = heap_mark();
    let start = Instant::now();
    let mut runner = match arm {
        Arm::Bounded => {
            let index = BoundedBruteForce::new(
                MatrixRef::new(rows, features, &reference)?,
                &counts_i64,
                32,
                2048,
                4096,
            )?;
            Runner::Bounded(index)
        }
        Arm::TopK => {
            let index = ExactIndex::build(&reference, rows, &counts, arm.options())?;
            Runner::Exact(index, 1)
        }
        _ if arm.chunk().is_some() => {
            let index = ExactIndex::build(&reference, rows, &counts, arm.options())?;
            Runner::ExactChunked(index, arm.chunk().unwrap())
        }
        _ => {
            let index = ExactIndex::build(&reference, rows, &counts, arm.options())?;
            Runner::Exact(index, arm.block().unwrap_or(1))
        }
    };
    m.put("build_ns", start.elapsed().as_nanos());
    m.put("build_heap_peak_bytes", heap_peak().saturating_sub(before_build));
    m.put("index_heap_bytes", {
        #[cfg(feature = "profile-alloc")]
        {
            CURRENT.load(Relaxed).saturating_sub(before_build)
        }
        #[cfg(not(feature = "profile-alloc"))]
        {
            0
        }
    });
    m.put("persistent_bytes", runner.persistent_bytes());
    m.put("stored_rows", runner.stored_rows());
    m.put("dedup_ratio", format!("{:.6}", runner.stored_rows() as f64 / rows as f64));

    if arm == Arm::TopK {
        let before_query = heap_mark();
        let start = Instant::now();
        let index = match &runner {
            Runner::Exact(index, _) | Runner::ExactChunked(index, _) => index,
            _ => unreachable!(),
        };
        let top = index.topk(&queries, query_rows, 10)?;
        m.put("topk_ns", start.elapsed().as_nanos());
        m.put("query_heap_peak_bytes", heap_peak().saturating_sub(before_query));
        m.put("topk_k", top.k);
        m.put("topk_rows", top.rows);
        m.put("topk_ids_sha256", {
            let mut bytes = Vec::with_capacity(top.ids.len() * 8);
            for &v in &top.ids {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            sha256::hex(&bytes)
        });
        m.put("topk_distances_sha256", {
            let mut bytes = Vec::with_capacity(top.distances.len() * 8);
            for &v in &top.distances {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            sha256::hex(&bytes)
        });
        // k=1 must reproduce the certified best score: score = (features - distance) / features.
        for (qi, &score) in oracle.iter().enumerate() {
            let expected = features as i64 - (score * features as f64).round() as i64;
            if top.distances[qi * 10] != expected {
                return Err(Error(format!("top-1 distance mismatch at query {qi}: {} vs {expected}", top.distances[qi * 10])));
            }
        }
        npy::write(&out.join(format!("{size}_topk_ids.npy")), &Npy::from_array(&[top.rows, top.k], ArrayRef::I64(&top.ids)))?;
        npy::write(&out.join(format!("{size}_topk_distances.npy")), &Npy::from_array(&[top.rows, top.k], ArrayRef::I64(&top.distances)))?;
        m.put("verified", "true");
        m.put("outcome", "completed");
        m.put("os_peak_bytes", os::peak());
        print_metrics(&m)?;
        return Ok(());
    }

    // Warm-up on a fixed 200-row call, then time every 200-row window.
    runner.score_rows(&queries, features, 0, 200.min(query_rows));
    let before_query = heap_mark();
    let mut window_ns = Vec::new();
    let mut scores = Vec::with_capacity(query_rows);
    let mut start_row = 0usize;
    while start_row < query_rows {
        let count = 200.min(query_rows - start_row);
        let t = Instant::now();
        let values = runner.score_rows(&queries, features, start_row, count);
        window_ns.push(t.elapsed().as_nanos() as u64);
        scores.extend_from_slice(&values);
        start_row += count;
    }
    let singles = single_positions(query_rows);
    let mut single_ns = Vec::with_capacity(singles.len());
    for &row in &singles {
        let t = Instant::now();
        let value = runner.score_one(&queries, features, row);
        single_ns.push(t.elapsed().as_nanos() as u64);
        if value.to_bits() != scores[row].to_bits() {
            return Err(Error(format!("single query {row} differs from its window score")));
        }
    }
    m.put("query_heap_peak_bytes", heap_peak().saturating_sub(before_query));
    m.put("retained_scratch_bytes", runner.scratch_bytes());
    m.put("score_sha256", score_hash(&scores));
    if scores.len() != oracle.len() {
        return Err(Error("score length mismatch".into()));
    }
    for (i, (&got, &want)) in scores.iter().zip(&oracle).enumerate() {
        if got.to_bits() != want.to_bits() {
            return Err(Error(format!("score mismatch at query {i}: {got} vs {want}")));
        }
    }
    m.timings("window", &window_ns, 200);
    m.timings("single", &single_ns, 1);
    m.put("verified", "true");
    m.put("outcome", "completed");
    m.put("os_peak_bytes", os::peak());
    print_metrics(&m)?;
    Ok(())
}

fn print_metrics(m: &Metrics) -> Result<()> {
    let mut stdout = std::io::stdout().lock();
    for (k, v) in &m.0 {
        writeln!(stdout, "{k} {v}")?;
    }
    Ok(())
}

// ------------------------------------------------------------------------------- supervisor

fn rotate<T: Clone>(values: &[T], by: usize) -> Vec<T> {
    let by = by % values.len();
    values[by..].iter().chain(&values[..by]).cloned().collect()
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    match values.len() {
        0 => f64::NAN,
        n if n % 2 == 1 => values[n / 2],
        n => (values[n / 2 - 1] + values[n / 2]) / 2.0,
    }
}

fn run(args: &[String]) -> Result<()> {
    let (stage, out) = (PathBuf::from(&args[0]), PathBuf::from(&args[1]));
    let mut arms = vec![
        Arm::Bounded,
        Arm::Dedup,
        Arm::DedupHash,
        Arm::FilterNatural,
        Arm::FilterGini,
        Arm::FilterGiniMult,
        Arm::FilterBlock8,
        Arm::FilterBlock16,
        Arm::FilterBlock32,
        Arm::FilterChunk32,
        Arm::FilterChunk64,
        Arm::FilterChunk128,
    ];
    let mut sizes = vec![4000usize, 16000, 30000];
    let mut repeats = 5usize;
    let mut it = args[2..].iter();
    while let Some(flag) = it.next() {
        let mut value = || it.next().cloned().ok_or_else(|| Error(format!("{flag} needs a value")));
        match flag.as_str() {
            "--arms" => {
                arms = value()?.split(',').map(Arm::parse).collect::<Result<Vec<_>>>()?;
            }
            "--sizes" => {
                sizes = value()?.split(',').map(|s| s.parse().expect("size")).collect();
            }
            "--repeats" => repeats = value()?.parse().map_err(|_| Error("bad --repeats".into()))?,
            other => return Err(Error(format!("unknown option {other}"))),
        }
    }
    if out.exists() {
        return Err(Error(format!("{} already exists; refusing to overwrite", out.display())));
    }
    fs::create_dir_all(out.join("trials"))?;
    let exe = std::env::current_exe()?;
    let mut plan = vec![
        format!("command {}", std::env::args().collect::<Vec<_>>().join(" ")),
        format!("os {} {}", std::env::consts::OS, std::env::consts::ARCH),
        format!("compiled_neon {}", cfg!(target_feature = "neon")),
        format!("debug_assertions {}", cfg!(debug_assertions)),
        format!("repeats {repeats}"),
        format!("sizes {}", sizes.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(",")),
        format!("arms {}", arms.iter().map(|a| a.name()).collect::<Vec<_>>().join(",")),
        format!("rss_source {}", os::RSS),
    ];
    plan.push(format!("allocation_tracking_enabled {}", cfg!(feature = "profile-alloc")));
    fs::write(out.join("plan.txt"), plan.join("\n") + "\n")?;

    let mut records: Vec<(Arm, usize, BTreeMap<String, String>)> = Vec::new();
    let mut trial_number = 0usize;
    for repeat in 0..repeats {
        for &size in &sizes {
            for arm in rotate(&arms, repeat) {
                if arm == Arm::TopK && repeat > 0 {
                    continue;
                }
                trial_number += 1;
                let tag = format!("{size}_{}_{}", arm.name(), repeat);
                let output = Command::new(&exe)
                    .arg("worker")
                    .arg(arm.name())
                    .arg(&stage)
                    .arg(size.to_string())
                    .arg(&out)
                    .output()?;
                let text = String::from_utf8_lossy(&output.stdout);
                let mut map: BTreeMap<String, String> =
                    text.lines().filter_map(|l| l.split_once(' ').map(|(k, v)| (k.to_string(), v.to_string()))).collect();
                if !output.status.success() || map.get("outcome").map(String::as_str) != Some("completed") {
                    fs::write(
                        out.join("trials").join(format!("{tag}.failed.txt")),
                        format!("{text}\n{}", String::from_utf8_lossy(&output.stderr)),
                    )?;
                    return Err(Error(format!("{tag}: worker failed ({}); see trials/{tag}.failed.txt", output.status)));
                }
                map.insert("arm".into(), arm.name().into());
                map.insert("size".into(), size.to_string());
                map.insert("repeat".into(), repeat.to_string());
                map.insert("verified".into(), "true".into());
                let body: String = map.iter().map(|(k, v)| format!("{k} {v}\n")).collect();
                fs::write(out.join("trials").join(format!("{tag}.txt")), body)?;
                println!("[{trial_number}] {tag} verified");
                records.push((arm, size, map));
            }
        }
    }
    summarize(&out, &records)?;
    println!("{} trials verified -> {}", records.len(), out.display());
    Ok(())
}

fn summarize(out: &Path, records: &[(Arm, usize, BTreeMap<String, String>)]) -> Result<()> {
    let mut groups: BTreeMap<(String, usize), Vec<&BTreeMap<String, String>>> = BTreeMap::new();
    for (arm, size, metrics) in records {
        groups.entry((arm.name().to_string(), *size)).or_default().push(metrics);
    }
    let mut keys: Vec<String> = records.iter().flat_map(|(_, _, m)| m.keys().cloned()).collect();
    keys.sort();
    keys.dedup();
    let numeric: Vec<&String> = keys
        .iter()
        .filter(|k| records.iter().all(|(_, _, m)| m.get(*k).is_none_or(|v| v.parse::<f64>().is_ok())))
        .filter(|k| !matches!(k.as_str(), "size" | "repeat"))
        .collect();
    let mut tsv = String::from("arm\tsize\ttrials");
    for k in &numeric {
        tsv.push('\t');
        tsv.push_str(k);
    }
    tsv.push('\n');
    for ((arm, size), ms) in &groups {
        tsv.push_str(&format!("{arm}\t{size}\t{}", ms.len()));
        for k in &numeric {
            let values: Vec<f64> = ms.iter().filter_map(|m| m.get(*k)?.parse().ok()).collect();
            tsv.push_str(&format!("\t{}", median(values)));
        }
        tsv.push('\n');
    }
    fs::write(out.join("summary.tsv"), tsv)?;

    // A compact JSON summary of the same medians, written without a serialization dependency.
    let mut json = String::from("{\n  \"groups\": [\n");
    let mut first = true;
    for ((arm, size), ms) in &groups {
        if !first {
            json.push_str(",\n");
        }
        first = false;
        json.push_str(&format!("    {{\"arm\": \"{arm}\", \"size\": {size}, \"trials\": {},\"metrics\": {{", ms.len()));
        let mut first_metric = true;
        for k in &numeric {
            let values: Vec<f64> = ms.iter().filter_map(|m| m.get(*k)?.parse().ok()).collect();
            if values.is_empty() {
                continue;
            }
            if !first_metric {
                json.push(',');
            }
            first_metric = false;
            json.push_str(&format!("\"{k}\": {}", median(values)));
        }
        json.push_str("}}");
    }
    json.push_str("\n  ]\n}\n");
    fs::write(out.join("summary.json"), json)?;
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("worker") if args.len() >= 5 => worker(&args[1..]),
        Some("run") if args.len() >= 3 => run(&args[1..]),
        _ => Err(Error("usage: exact-bench worker ARM STAGE SIZE OUT | exact-bench run STAGE OUT [options]".into())),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

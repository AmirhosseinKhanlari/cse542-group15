//! Native distributed kNN staging, worker, coordinator and direct control.
//!
//!     flow_distributed stage --reference R.npy --labels L.npy --counts C.npy [--queries Q.npy]
//!                            --out DIR --workers N [--seed N] [--copies N] [--run-id N]
//!     flow_distributed worker --manifest DIR/manifest.txt --shard-root DIR --shard-id N
//!                             --backend A|B|C|D|Ck|Dk|Bw|Mt [--listen 127.0.0.1:0] [--port-file FILE]
//!                             [--mantis-mode heap|mmap]
//!     flow_distributed coordinate --manifest DIR/manifest.txt [--shard-root DIR] [--queries Q.npy]
//!                                 --endpoints ADDR,ADDR --backend A|B|C|D|Ck|Dk|Bw|Mt
//!                                 --configs 1:5,128:5 --out VOTES.npy [--metrics-out FILE] [--cells-out CELLS.npy]
//!     flow_distributed direct --reference R.npy --labels L.npy --counts C.npy --queries Q.npy
//!                             --backend A|B|C|D|Ck|Dk|Bw|Mt --configs 1:5,128:5 --out VOTES.npy [--classes N]
//!                             [--mantis-mode heap|mmap]
//!     flow_distributed compare --expected A.npy --actual B.npy
//!
//! Output files and staged directories must not exist. No command provisions AWS resources.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use flow_index::distributed::{
    run_coordinator, run_direct, run_worker, stage, Backend, CoordinatorOptions, DirectOptions, Limits, StageOptions,
    WorkerOptions,
};
use flow_index::mantis::Mode;
use flow_index::npy;
use flow_index::{Error, Result};

const USAGE: &str = "usage:
  flow_distributed stage --reference R.npy --labels L.npy --counts C.npy [--queries Q.npy]
                         --out DIR --workers N [--seed N] [--copies N] [--run-id N]
  flow_distributed worker --manifest DIR/manifest.txt --shard-root DIR --shard-id N
                          --backend A|B|C|D|Ck|Dk|Bw|Mt [--listen 127.0.0.1:0] [--port-file FILE]
                          [--read-timeout-ms N] [--write-timeout-ms N] [--mantis-mode heap|mmap]
  flow_distributed coordinate --manifest DIR/manifest.txt [--shard-root DIR] [--queries Q.npy]
                              --endpoints ADDR,ADDR --backend A|B|C|D|Ck|Dk|Bw|Mt
                              --configs 1:5,128:5 --out VOTES.npy [--metrics-out FILE] [--cells-out CELLS.npy]
                              [--batch-size N] [--connect-timeout-ms N] [--read-timeout-ms N]
                              [--write-timeout-ms N]
  flow_distributed direct --reference R.npy --labels L.npy --counts C.npy --queries Q.npy
                          --backend A|B|C|D|Ck|Dk|Bw|Mt --configs 1:5,128:5 --out VOTES.npy [--classes N]
                          [--mantis-mode heap|mmap]
  flow_distributed compare --expected A.npy --actual B.npy

Limits: --max-payload BYTES, --max-batch N and --max-frame BYTES are accepted by worker/coordinate.
Backends: A packed partition (TOP1), B packed histogram (HST1), C bitmap histogram (HST1),
D Mantis-inspired color bitmap histogram (HST1). Experimental: Ck / Dk = C / D with k-aware
extraction (vote-sufficient HST1), Bw = B over distinct vectors with per-class multiplicities (HST1),
Mt = Mantis plain-bitmap index file (mantis::IndexFile, Plain layout, token groups) built by the worker from its
staged shard, k-stop cells sent as the same vote-sufficient HST1 frame as Ck.
--cells-out (HST1 backends) also writes the merged class-by-distance cells, exact up to each sent configuration's cutoff.";

fn options(command: &str, args: &[String]) -> Result<HashMap<String, String>> {
    let allowed = match command {
        "stage" => "reference labels counts queries out workers seed copies run-id",
        "worker" => "manifest shard-root shard-id backend listen port-file read-timeout-ms write-timeout-ms max-payload max-batch max-frame mantis-mode",
        "coordinate" => "manifest shard-root queries endpoints backend configs out metrics-out cells-out batch-size connect-timeout-ms read-timeout-ms write-timeout-ms max-payload max-batch max-frame",
        "direct" => "reference labels counts queries backend configs out classes metrics-out batch-size mantis-mode",
        "compare" => "expected actual",
        _ => return Err(Error(USAGE.into())),
    };
    let mut out = HashMap::new();
    let mut it = args.iter();
    while let Some(key) = it.next() {
        let name = key.strip_prefix("--").ok_or_else(|| Error(format!("unexpected argument {key}\n{USAGE}")))?;
        if !allowed.split_whitespace().any(|option| option == name) {
            return Err(Error(format!("unknown {command} option {key}")));
        }
        let value = it.next().ok_or_else(|| Error(format!("{key} needs a value")))?;
        if out.insert(name.to_string(), value.clone()).is_some() {
            return Err(Error(format!("{key} was given more than once")));
        }
    }
    Ok(out)
}

fn required<'a>(opts: &'a HashMap<String, String>, key: &str) -> Result<&'a str> {
    opts.get(key).map(String::as_str).ok_or_else(|| Error(format!("missing --{key}\n{USAGE}")))
}

fn number<T: std::str::FromStr>(opts: &HashMap<String, String>, key: &str, default: T) -> Result<T> {
    match opts.get(key) {
        Some(value) => value.parse().map_err(|_| Error(format!("--{key} has an invalid value"))),
        None => Ok(default),
    }
}

fn required_number<T: std::str::FromStr>(opts: &HashMap<String, String>, key: &str) -> Result<T> {
    required(opts, key)?.parse().map_err(|_| Error(format!("--{key} has an invalid value")))
}

fn duration(opts: &HashMap<String, String>, key: &str, default_ms: u64) -> Result<Duration> {
    let ms = number(opts, key, default_ms)?;
    if ms == 0 {
        return Err(Error(format!("--{key} must be positive")));
    }
    Ok(Duration::from_millis(ms))
}

fn limits(opts: &HashMap<String, String>) -> Result<Limits> {
    let limits = Limits {
        max_payload: number(opts, "max-payload", Limits::default().max_payload)?,
        max_batch: number(opts, "max-batch", Limits::default().max_batch)?,
        max_frame: number(opts, "max-frame", Limits::default().max_frame)?,
    };
    if limits.max_payload == 0 || limits.max_payload > u32::MAX as usize || limits.max_batch == 0 || limits.max_batch > u32::MAX as usize || limits.max_frame == 0 || limits.max_frame > limits.max_payload {
        return Err(Error("limits must be positive and max-frame must not exceed max-payload".into()));
    }
    Ok(limits)
}

fn backend(opts: &HashMap<String, String>) -> Result<Backend> {
    Backend::parse(required(opts, "backend")?)
}

fn mantis_mode(opts: &HashMap<String, String>) -> Result<Mode> {
    match opts.get("mantis-mode").map(String::as_str) {
        None | Some("heap") => Ok(Mode::Heap),
        Some("mmap") => Ok(Mode::Mmap),
        Some(other) => Err(Error(format!("--mantis-mode must be heap or mmap, got {other}"))),
    }
}

fn configs(opts: &HashMap<String, String>) -> Result<Vec<(i64, i64)>> {
    let value = required(opts, "configs")?;
    let parsed = value
        .split(',')
        .map(|item| {
            let (k, radius) = item.split_once(':').ok_or_else(|| Error("configurations use k:radius".into()))?;
            let k: i64 = k.parse().map_err(|_| Error("configuration k is not an integer".into()))?;
            let radius: i64 = radius.parse().map_err(|_| Error("configuration radius is not an integer".into()))?;
            if k <= 0 || k > u32::MAX as i64 {
                return Err(Error("configuration k must be a positive uint32".into()));
            }
            Ok((k, radius))
        })
        .collect::<Result<Vec<_>>>()?;
    if parsed.is_empty() {
        return Err(Error("expected at least one configuration".into()));
    }
    Ok(parsed)
}

fn endpoints(opts: &HashMap<String, String>) -> Result<Vec<String>> {
    let value = required(opts, "endpoints")?;
    let values: Vec<String> = value.split(',').map(str::trim).filter(|x| !x.is_empty()).map(String::from).collect();
    if values.is_empty() {
        return Err(Error("expected at least one worker endpoint".into()));
    }
    Ok(values)
}

fn stage_command(opts: &HashMap<String, String>) -> Result<()> {
    let options = StageOptions {
        reference: PathBuf::from(required(opts, "reference")?),
        labels: PathBuf::from(required(opts, "labels")?),
        counts: PathBuf::from(required(opts, "counts")?),
        queries: opts.get("queries").map(PathBuf::from),
        out: PathBuf::from(required(opts, "out")?),
        workers: required_number(opts, "workers")?,
        seed: number(opts, "seed", 542u64)?,
        copies: number(opts, "copies", 1usize)?,
        run_id: opts.get("run-id").map(|value| value.parse().map_err(|_| Error("--run-id is invalid".into()))).transpose()?,
    };
    let manifest = stage(&options)?;
    println!(
        "staged run_id={} workers={} rows={} features={} classes={} manifest={}",
        manifest.run_id,
        manifest.workers,
        manifest.total_rows,
        manifest.features,
        manifest.classes,
        options.out.join("manifest.txt").display()
    );
    Ok(())
}

fn worker_command(opts: &HashMap<String, String>) -> Result<()> {
    let options = WorkerOptions {
        manifest: PathBuf::from(required(opts, "manifest")?),
        shard_root: PathBuf::from(required(opts, "shard-root")?),
        shard_id: required_number(opts, "shard-id")?,
        backend: backend(opts)?,
        listen: opts.get("listen").cloned().unwrap_or_else(|| "127.0.0.1:0".into()),
        port_file: opts.get("port-file").map(PathBuf::from),
        limits: limits(opts)?,
        read_timeout: duration(opts, "read-timeout-ms", 30_000)?,
        write_timeout: duration(opts, "write-timeout-ms", 30_000)?,
        mantis_mode: mantis_mode(opts)?,
    };
    run_worker(&options)
}

fn coordinate_command(opts: &HashMap<String, String>) -> Result<()> {
    let root = opts.get("shard-root").map(PathBuf::from);
    let queries = match opts.get("queries") {
        Some(path) => PathBuf::from(path),
        None => root
            .as_ref()
            .map(|root| root.join("queries.npy"))
            .ok_or_else(|| Error("coordinate needs --queries or --shard-root with queries.npy".into()))?,
    };
    let options = CoordinatorOptions {
        manifest: PathBuf::from(required(opts, "manifest")?),
        queries,
        endpoints: endpoints(opts)?,
        backend: backend(opts)?,
        configs: configs(opts)?,
        out: PathBuf::from(required(opts, "out")?),
        metrics_out: opts.get("metrics-out").map(PathBuf::from),
        cells_out: opts.get("cells-out").map(PathBuf::from),
        batch_size: number(opts, "batch-size", 200usize)?,
        limits: limits(opts)?,
        connect_timeout: duration(opts, "connect-timeout-ms", 30_000)?,
        read_timeout: duration(opts, "read-timeout-ms", 30_000)?,
        write_timeout: duration(opts, "write-timeout-ms", 30_000)?,
    };
    let report = run_coordinator(&options)?;
    println!(
        "coordinated backend={} workers={} queries={} configurations={} batches={} throughput_qps={:.6}",
        report.backend,
        report.workers,
        report.queries,
        report.configurations,
        report.batches,
        report.queries as f64 / (report.end_to_end_ns.max(1) as f64 / 1e9)
    );
    Ok(())
}

fn direct_command(opts: &HashMap<String, String>) -> Result<()> {
    let options = DirectOptions {
        batch_size: number(opts, "batch-size", 200usize)?,
        metrics_out: opts.get("metrics-out").map(PathBuf::from),
        reference: PathBuf::from(required(opts, "reference")?),
        labels: PathBuf::from(required(opts, "labels")?),
        counts: PathBuf::from(required(opts, "counts")?),
        queries: PathBuf::from(required(opts, "queries")?),
        backend: backend(opts)?,
        classes: opts.get("classes").map(|value| value.parse().map_err(|_| Error("--classes is invalid".into()))).transpose()?,
        configs: configs(opts)?,
        out: PathBuf::from(required(opts, "out")?),
        mantis_mode: mantis_mode(opts)?,
    };
    run_direct(&options)?;
    println!("direct votes -> {}", options.out.display());
    Ok(())
}

fn compare_command(opts: &HashMap<String, String>) -> Result<bool> {
    let expected_path = Path::new(required(opts, "expected")?);
    let actual_path = Path::new(required(opts, "actual")?);
    let expected = npy::read(expected_path)?;
    let actual = npy::read(actual_path)?;
    if expected == actual {
        println!("PASS {} == {}", expected_path.display(), actual_path.display());
        return Ok(true);
    }
    println!(
        "FAIL expected descr={} shape={:?} bytes={} actual descr={} shape={:?} bytes={}",
        expected.descr,
        expected.shape,
        expected.bytes.len(),
        actual.descr,
        actual.shape,
        actual.bytes.len()
    );
    if expected.bytes.len() == actual.bytes.len() {
        if let Some((index, (a, b))) = expected.bytes.iter().zip(&actual.bytes).enumerate().find(|(_, (a, b))| a != b) {
            println!("first byte difference at {index}: expected {a:#04x}, actual {b:#04x}");
        }
    }
    Ok(false)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("stage") => options("stage", &args[1..]).and_then(|o| stage_command(&o)),
        Some("worker") => options("worker", &args[1..]).and_then(|o| worker_command(&o)),
        Some("coordinate") => options("coordinate", &args[1..]).and_then(|o| coordinate_command(&o)),
        Some("direct") => options("direct", &args[1..]).and_then(|o| direct_command(&o)),
        Some("compare") => options("compare", &args[1..]).and_then(|o| compare_command(&o)).map(|ok| {
            if !ok {
                std::process::exit(1);
            }
        }),
        Some("-h" | "--help" | "help") => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        _ => Err(Error(USAGE.to_string())),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::from(2)
        }
    }
}

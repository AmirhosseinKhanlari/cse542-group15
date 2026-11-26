//! `flow-index`: parity checks and file-based builds/queries for the Rust port.
//!
//!     flow-index parity DIR
//!     flow-index score --method M --reference R.npy --counts C.npy --queries Q.npy --out SCORES.npy
//!                      [--arrays-dir DIR] [--work WORK.npy] [--query-block N] [--ref-chunk N] [--build-chunk N] [--query-word-chunk N]
//!     flow-index partition --strategy word|direct --reference R.npy --counts C.npy --out-dir DIR [--word-bits N]
//!
//! Methods: brute, bounded, inverted, color, bounded-inverted, bounded-color-word, bounded-color-direct, bitmap-opt.
//! Output files must not exist yet; nothing is overwritten.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use flow_index::npy::{self, Npy};
use flow_index::{
    parity, refine_partition_direct, refine_partition_word, with_matrix, AnyIndex, ArrayRef, Error, Params, Result,
    Strategy, Work, METHODS,
};

const USAGE: &str = "usage:
  flow-index parity DIR
  flow-index score --method M --reference R.npy --counts C.npy --queries Q.npy --out SCORES.npy
                   [--arrays-dir DIR] [--work WORK.npy] [--query-block N] [--ref-chunk N] [--build-chunk N] [--query-word-chunk N]
  flow-index partition --strategy word|direct --reference R.npy --counts C.npy --out-dir DIR [--word-bits N]";

fn options(args: &[String]) -> Result<HashMap<String, String>> {
    let mut out = HashMap::new();
    let mut it = args.iter();
    while let Some(key) = it.next() {
        let name = key.strip_prefix("--").ok_or_else(|| Error(format!("unexpected argument {key}\n{USAGE}")))?;
        let value = it.next().ok_or_else(|| Error(format!("{key} needs a value")))?;
        out.insert(name.to_string(), value.clone());
    }
    Ok(out)
}

fn required<'a>(opts: &'a HashMap<String, String>, key: &str) -> Result<&'a str> {
    opts.get(key).map(String::as_str).ok_or_else(|| Error(format!("missing --{key}\n{USAGE}")))
}

fn number(opts: &HashMap<String, String>, key: &str) -> Result<Option<usize>> {
    opts.get(key).map(|v| v.parse().map_err(|_| Error(format!("--{key} expects a non-negative integer")))).transpose()
}

/// Parse `--word-bits` directly as the `u32` the library takes. Parsing it as `usize` and casting with
/// `as` made values such as 2^32+1 wrap into the valid range.
fn word_bits(opts: &HashMap<String, String>) -> Result<u32> {
    let bits = opts
        .get("word-bits")
        .map(|v| v.parse::<u32>().map_err(|_| Error("--word-bits expects an integer in 1..=64".into())))
        .transpose()?
        .unwrap_or(64);
    if !(1..=64).contains(&bits) {
        return Err(Error(format!("--word-bits must be between 1 and 64, got {bits}")));
    }
    Ok(bits)
}

fn new_file(path: &Path) -> Result<&Path> {
    if path.exists() {
        return Err(Error(format!("{} already exists; refusing to overwrite", path.display())));
    }
    Ok(path)
}

fn new_dir(path: &Path) -> Result<()> {
    if path.exists() {
        return Err(Error(format!("{} already exists; refusing to overwrite", path.display())));
    }
    std::fs::create_dir_all(path).map_err(Error::from)
}

fn counts(path: &str) -> Result<Vec<i64>> {
    let a = npy::read(path)?;
    if a.shape.len() != 1 {
        return Err(Error("invalid feature bin counts".into()));
    }
    a.to_i64()
}

fn score(opts: &HashMap<String, String>) -> Result<()> {
    let method = required(opts, "method")?;
    if !METHODS.contains(&method) {
        return Err(Error(format!("unknown method: {method} (expected one of {})", METHODS.join(", "))));
    }
    let out = PathBuf::from(required(opts, "out")?);
    new_file(&out)?;
    let reference = npy::read(required(opts, "reference")?)?.to_matrix()?;
    let counts = counts(required(opts, "counts")?)?;
    let queries = npy::read(required(opts, "queries")?)?.to_matrix()?;
    let params = Params {
        query_block: number(opts, "query-block")?,
        ref_chunk: number(opts, "ref-chunk")?,
        build_chunk: number(opts, "build-chunk")?,
        query_word_chunk: number(opts, "query-word-chunk")?,
    };
    let mut index = with_matrix!(&reference, |r| AnyIndex::build(method, r, &counts, params))?;
    let mut work = Work::default();
    let counts_work = index.counts_work();
    let scores = with_matrix!(&queries, |q| index.score(q, counts_work.then_some(&mut work)))?;
    npy::write(&out, &Npy::from_array(&[scores.len()], ArrayRef::F64(&scores)))?;
    if let Some(dir) = opts.get("arrays-dir") {
        let dir = PathBuf::from(dir);
        new_dir(&dir)?;
        for (name, shape, a) in index.arrays() {
            npy::write(dir.join(format!("{name}.npy")), &Npy::from_array(&shape, a))?;
        }
    }
    if let Some(path) = opts.get("work") {
        if !counts_work {
            return Err(Error(format!("{method} does not count inverted-index work")));
        }
        let w = [work.traversals, work.entries, work.missing_traversals, work.missing_entries].map(|x| x as i64);
        npy::write(new_file(Path::new(path))?, &Npy::from_array(&[4], ArrayRef::I64(&w)))?;
    }
    eprintln!(
        "{method}: {} reference rows, {} queries -> {}{}",
        with_matrix!(&reference, |r| r.rows()),
        scores.len(),
        out.display(),
        index.scratch_bytes().map_or(String::new(), |b| format!(" (scratch_bytes {b})"))
    );
    Ok(())
}

fn partition(opts: &HashMap<String, String>) -> Result<()> {
    let strategy = Strategy::parse(required(opts, "strategy")?)?;
    let out = PathBuf::from(required(opts, "out-dir")?);
    let reference = npy::read(required(opts, "reference")?)?.to_matrix()?;
    let counts = counts(required(opts, "counts")?)?;
    let mut layout = vec![0u32];
    for &c in &counts {
        let c = u32::try_from(c).map_err(|_| Error("invalid feature bin counts".into()))?;
        layout.push(layout.last().expect("nonempty").checked_add(c).ok_or_else(|| Error("vocabulary offset overflow".into()))?);
    }
    let bits = word_bits(opts)?;
    let summary = match strategy {
        Strategy::Direct => with_matrix!(&reference, |r| refine_partition_direct(r, &layout))?,
        Strategy::Word => with_matrix!(&reference, |r| refine_partition_word(r, &layout, bits))?,
    };
    new_dir(&out)?;
    npy::write(out.join("token_class.npy"), &Npy::from_array(&[summary.token_class.len()], ArrayRef::U32(&summary.token_class)))?;
    npy::write(out.join("token_count.npy"), &Npy::from_array(&[summary.token_count.len()], ArrayRef::U32(&summary.token_count)))?;
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("parity") if args.len() == 2 => match parity::run(Path::new(&args[1]), |line| println!("{line}")) {
            Ok(report) => {
                for failure in &report.failures {
                    println!("FAIL {failure}");
                }
                println!(
                    "{}: {} case(s), {} variant(s), {} output file(s) / {} bytes compared, {} failure(s)",
                    if report.failures.is_empty() { "PASS" } else { "FAIL" },
                    report.cases,
                    report.variants,
                    report.files,
                    report.bytes,
                    report.failures.len()
                );
                return if report.failures.is_empty() { ExitCode::SUCCESS } else { ExitCode::FAILURE };
            }
            Err(e) => Err(e),
        },
        Some("score") => options(&args[1..]).and_then(|o| score(&o)),
        Some("partition") => options(&args[1..]).and_then(|o| partition(&o)),
        _ => Err(Error(USAGE.to_string())),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

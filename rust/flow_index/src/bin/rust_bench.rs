//! Isolated benchmark worker. Phase markers synchronize with the RSS/watchdog parent.
use std::io::{self, BufRead, Write};
use std::time::Instant;
use flow_index::{npy::{self, Npy}, with_matrix, AnyIndex, ArrayRef, Params, Result};

fn phase(s: &str) {
    println!("{s}");
    io::stdout().flush().unwrap();
    let mut line = String::new();
    io::stdin().lock().read_line(&mut line).unwrap();
}

#[cfg(target_os = "macos")]
fn peak() -> i64 {
    #[repr(C)] struct Timeval { sec: i64, usec: i64 }
    #[repr(C)] struct Rusage { user: Timeval, system: Timeval, fields: [i64; 14] }
    unsafe extern "C" { fn getrusage(who: i32, usage: *mut Rusage) -> i32; }
    let mut u = Rusage { user: Timeval { sec: 0, usec: 0 }, system: Timeval { sec: 0, usec: 0 }, fields: [0; 14] };
    if unsafe { getrusage(0, &mut u) } == 0 { u.fields[0] } else { -1 }
}
#[cfg(not(target_os = "macos"))]
fn peak() -> i64 { -1 }

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 7 { return Err(flow_index::Error("expected method reference counts queries scores singles".into())); }
    let reference = npy::read(&args[2])?.to_matrix()?;
    let counts = npy::read(&args[3])?.to_i64()?;
    let queries = npy::read(&args[4])?.to_matrix()?;
    phase("before_build");
    let start = Instant::now();
    let mut index = with_matrix!(&reference, |r| AnyIndex::build(&args[1], r, &counts, Params::default()))?;
    let build = start.elapsed().as_nanos();
    phase("after_build");
    let resident = flow_index::resident_bytes(&index.arrays());
    let build_scratch = index.scratch_bytes();
    phase("before_query");
    let mut scores = Vec::new();
    let mut batches = Vec::new();
    let mut singles = Vec::new();
    let mut single_times = Vec::new();
    with_matrix!(&queries, |q| {
        index.score(q.slice_rows(0, 200), None)?;
        for start in (0..q.rows()).step_by(200) {
            let t = Instant::now();
            let values = index.score(q.slice_rows(start, start + 200), None)?;
            scores.extend_from_slice(&values);
            batches.push(t.elapsed().as_nanos());
        }
        let n = 256.min(q.rows());
        for i in 0..n {
            let pos = if n > 1 { i * (q.rows() - 1) / (n - 1) } else { 0 };
            let t = Instant::now();
            let values = index.score(q.slice_rows(pos, pos + 1), None)?;
            single_times.push(t.elapsed().as_nanos());
            singles.push(values[0]);
        }
        Ok::<(), flow_index::Error>(())
    })?;
    phase("after_query");
    npy::write(&args[5], &Npy::from_array(&[scores.len()], ArrayRef::F64(&scores)))?;
    npy::write(&args[6], &Npy::from_array(&[singles.len()], ArrayRef::F64(&singles)))?;
    println!("{{\"build_ns\":{build},\"resident_bytes\":{resident},\"build_scratch_bytes\":{},\"query_scratch_bytes\":{},\"os_peak_bytes\":{},\"batch_ns\":{:?},\"single_ns\":{:?}}}",
        if args[1] == "bounded" { "null".into() } else { build_scratch.map_or("null".into(), |v| v.to_string()) },
        if args[1] == "bounded" { index.scratch_bytes().map_or("null".into(), |v| v.to_string()) } else { "null".into() },
        peak(), batches, single_times);
    Ok(())
}
fn main() {
    if let Err(e) = run() { eprintln!("{e}"); std::process::exit(1); }
}

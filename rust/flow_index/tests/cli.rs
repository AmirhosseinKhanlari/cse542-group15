//! Regression checks for CLI argument validation. The library validates `word_bits` separately;
//! these tests exercise the binary's parse path, where an oversized value used to wrap into range.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use flow_index::npy::{self, Npy};
use flow_index::ArrayRef;

fn temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("flow_index_cli_{tag}_{}_{n}", std::process::id()));
    if dir.exists() {
        fs::remove_dir_all(&dir).expect("remove stale test directory");
    }
    fs::create_dir_all(&dir).expect("create test directory");
    dir
}

fn inputs(dir: &Path) -> (PathBuf, PathBuf) {
    let reference = dir.join("reference.npy");
    let counts = dir.join("counts.npy");
    npy::write(&reference, &Npy::from_array(&[3, 3], ArrayRef::I64(&[0, 0, 1, 1, 1, 0, 1, 1, 0]))).unwrap();
    npy::write(&counts, &Npy::from_array(&[3], ArrayRef::I64(&[2, 2, 2]))).unwrap();
    (reference, counts)
}

fn partition(dir: &Path, bits: &str, out_name: &str) -> Output {
    let (reference, counts) = inputs(dir);
    Command::new(env!("CARGO_BIN_EXE_flow-index"))
        .arg("partition")
        .arg("--strategy")
        .arg("word")
        .arg("--reference")
        .arg(reference)
        .arg("--counts")
        .arg(counts)
        .arg("--out-dir")
        .arg(dir.join(out_name))
        .arg("--word-bits")
        .arg(bits)
        .output()
        .expect("run flow-index")
}

#[test]
fn partition_rejects_oversized_and_out_of_range_word_bits() {
    let dir = temp_dir("invalid");
    for (bits, name) in [("4294967297", "wrap"), ("4294967295", "u32_max"), ("65", "too_large")] {
        let output = partition(&dir, bits, name);
        assert!(!output.status.success(), "--word-bits {bits} was accepted");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("--word-bits"), "missing argument name in: {stderr}");
        assert!(!dir.join(name).exists(), "rejected value created an output directory");
    }
}

#[test]
fn partition_accepts_valid_word_bits_boundaries() {
    let dir = temp_dir("valid");
    for (bits, name) in [("1", "one"), ("64", "sixty_four")] {
        let output = partition(&dir, bits, name);
        assert!(output.status.success(), "--word-bits {bits} was rejected: {}", String::from_utf8_lossy(&output.stderr));
        let out = dir.join(name);
        assert!(out.join("token_class.npy").is_file());
        assert!(out.join("token_count.npy").is_file());
    }
}

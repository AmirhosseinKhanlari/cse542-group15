//! `IndexView::app_max_batched` (exact per-app maxima, no k-stop) against a brute-force row scan, for the plain,
//! RRR-only and class-grouped RRR layouts, heap and mmap loading, several batch sizes, empty apps, apps that
//! straddle 1,024-row blocks and 64,512-row chunks, OOV and missing query values.

use std::path::PathBuf;

use flow_index::mantis::{build, BuildSpec, Grouping, IndexFile, Layout, Mode, CHUNK_ROWS};
use flow_index::npy::{self, Npy};
use flow_index::{ArrayRef, Matrix};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("appmax_test_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Brute force: per query, per app, the largest number of equal features (missing query values never match,
/// out-of-range query bins never match).
fn brute(reference: &[i16], d: usize, bounds: &[u64], queries: &[i16]) -> (Vec<u16>, Vec<u16>) {
    let apps = bounds.len() - 1;
    let nq = queries.len() / d;
    let mut out = vec![0u16; nq * apps];
    let mut valid = vec![0u16; nq];
    for q in 0..nq {
        let qr = &queries[q * d..(q + 1) * d];
        valid[q] = qr.iter().filter(|&&v| v >= 0).count() as u16;
        for a in 0..apps {
            for r in bounds[a] as usize..bounds[a + 1] as usize {
                let row = &reference[r * d..(r + 1) * d];
                let m = qr.iter().zip(row).filter(|(&x, &y)| x >= 0 && x == y).count() as u16;
                out[q * apps + a] = out[q * apps + a].max(m);
            }
        }
    }
    (out, valid)
}

fn run(tag: &str, rows: usize, d: usize, seed: u64) {
    let mut rng = Rng(seed);
    let counts: Vec<i64> = (0..d).map(|_| 2 + rng.below(9) as i64).collect();
    // Duplicate-heavy pool so per-app maxima of d (exact twins) occur.
    let pool: Vec<Vec<i16>> = (0..1 + rows / 7).map(|_| counts.iter().map(|&c| rng.below(c as u64) as i16).collect()).collect();
    let mut reference = Vec::with_capacity(rows * d);
    for _ in 0..rows {
        reference.extend(pool[rng.below(pool.len() as u64) as usize].iter().copied());
    }
    // App sizes from 0 (empty) to a few thousand rows, so apps straddle blocks and chunks.
    let mut bounds = vec![0u64];
    while (*bounds.last().unwrap() as usize) < rows {
        let size = match rng.below(10) {
            0 => 0,
            1 => 1,
            2 => 2000 + rng.below(3000),
            _ => 1 + rng.below(300),
        } as usize;
        bounds.push((*bounds.last().unwrap() as usize + size).min(rows) as u64);
    }
    let mut queries = Vec::new();
    for q in 0..23 {
        for f in 0..d {
            queries.push(match (q, rng.below(10)) {
                (0, _) => reference[f],                                   // an exact twin of row 0
                (1, _) => -1,                                             // all missing: valid 0, maxima 0
                (_, 0) => -1,
                (_, 1) => counts[f] as i16 + 2,                           // out of range: valid, never matches
                _ => rng.below(counts[f] as u64) as i16,
            });
        }
    }
    let (expected, expected_valid) = brute(&reference, d, &bounds, &queries);
    assert_eq!(expected[0], d as u16, "query 0 is a twin of row 0 (app 0 or the first nonempty app)");
    let dir = tmpdir(tag);
    let rp = dir.join("reference.npy");
    npy::write(&rp, &Npy::from_array(&[rows, d], ArrayRef::I16(&reference))).unwrap();
    let qm = Matrix::new(queries.len() / d, d, queries.clone()).unwrap();
    for (layout, grouping) in [(Layout::Plain, Grouping::Tokens), (Layout::Rrr, Grouping::Tokens), (Layout::Rrr, Grouping::Classes), (Layout::Plain, Grouping::Classes)] {
        let out = dir.join(format!("{layout:?}_{grouping:?}.idx"));
        build(&BuildSpec { reference: &rp, labels: None, counts: &counts, classes: 1, layout, grouping, chunk_rows: CHUNK_ROWS, out: &out }).unwrap();
        for mode in [Mode::Heap, Mode::Mmap] {
            let file = IndexFile::open(&out, mode).unwrap();
            for batch in [1usize, 3, 8, 64] {
                let (got, valid) = file.view().app_max_batched(qm.view(), &bounds, rows, batch).unwrap();
                assert_eq!(valid, expected_valid, "{tag} {layout:?} {grouping:?} {mode:?} batch {batch} valid");
                assert_eq!(got, expected, "{tag} {layout:?} {grouping:?} {mode:?} batch {batch} maxima");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn appmax_single_chunk() {
    run("single", 5_000, 13, 0x1234_5678);
}

#[test]
fn appmax_multi_chunk() {
    // 2 chunks plus a partial third; apps cross the chunk boundary.
    run("multi", 2 * CHUNK_ROWS + 777, 9, 0x9abc_def1);
}

#[test]
fn appmax_rejects_bad_bounds() {
    let dir = tmpdir("bounds");
    let rp = dir.join("reference.npy");
    let reference: Vec<i16> = vec![0, 1, 1, 0, 1, 1];
    npy::write(&rp, &Npy::from_array(&[3, 2], ArrayRef::I16(&reference))).unwrap();
    let out = dir.join("i.idx");
    build(&BuildSpec { reference: &rp, labels: None, counts: &[2, 2], classes: 1, layout: Layout::Plain, grouping: Grouping::Tokens, chunk_rows: CHUNK_ROWS, out: &out }).unwrap();
    let file = IndexFile::open(&out, Mode::Heap).unwrap();
    let q = Matrix::new(1, 2, vec![0i16, 1]).unwrap();
    assert!(file.view().app_max_batched(q.view(), &[0, 2], 3, 1).is_err(), "must end at rows");
    assert!(file.view().app_max_batched(q.view(), &[1, 3], 3, 1).is_err(), "must start at 0");
    assert!(file.view().app_max_batched(q.view(), &[0, 2, 1, 3], 3, 1).is_err(), "must be nondecreasing");
    let (m, v) = file.view().app_max_batched(q.view(), &[0, 1, 1, 3], 3, 1).unwrap();
    assert_eq!(v, vec![2]);
    // Rows (0,1) | (empty) | (1,0),(1,1); query (0,1): twin of row 0 -> 2; best of the last app -> 1.
    assert_eq!(m, vec![2, 0, 1]);
    let _ = std::fs::remove_dir_all(&dir);
}

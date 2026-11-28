//! Historical familiarity (`experiments/psi-historical-familiarity`): the exact global nearest-neighbour distance
//! d1 = valid - max is read from the existing `IndexView::app_max_batched` with one app spanning the whole
//! reference (`bounds = [0, rows]`). No library code is added; these tests establish that this reuse is exact:
//!
//! * d1 equals a brute-force minimum mismatch count (missing query values skipped, out-of-vocabulary and
//!   unused-token query bins valid and never matching), for duplicates, ties and multi-chunk references;
//! * d1 agrees with the existing kNN paths: the first non-empty level of the full class-distance histogram, and
//!   of the k-aware histogram for configuration (1, r) on the same plain index file and on `BitmapKnnIndex`.
//!   When d1 > r every cell is zero (`no_neighbor_within_radius`); a query with no valid feature gets valid = 0;
//! * the neighbour count at d1 (all ties, duplicates counted separately) equals brute force.
//!
//! Plain layout only (no RRR dependency).

use std::path::PathBuf;

use flow_index::mantis::{build, BuildSpec, Grouping, IndexFile, Layout, Mode, CHUNK_ROWS};
use flow_index::npy::{self, Npy};
use flow_index::{ArrayRef, BitmapKnnIndex, Histogram, Matrix};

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
    let d = std::env::temp_dir().join(format!("familiarity_d1_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Brute force per query: (valid features, Some((d1, rows at d1))) or None when no feature is valid.
fn brute(reference: &[i16], d: usize, queries: &[i16]) -> Vec<(u16, Option<(u16, u64)>)> {
    let rows = reference.len() / d;
    queries
        .chunks(d)
        .map(|q| {
            let valid = q.iter().filter(|&&v| v >= 0).count() as u16;
            if valid == 0 {
                return (0, None);
            }
            let mut best = (u16::MAX, 0u64);
            for r in 0..rows {
                let row = &reference[r * d..(r + 1) * d];
                let dist = q.iter().zip(row).filter(|(&x, &y)| x >= 0 && x != y).count() as u16;
                if dist < best.0 {
                    best = (dist, 1);
                } else if dist == best.0 {
                    best.1 += 1;
                }
            }
            (valid, Some(best))
        })
        .collect()
}

/// d1 from appmax output for a single whole-reference app; None when the query has no valid feature.
fn d1_from_appmax(maxima: &[u16], valid: &[u16]) -> Vec<Option<u16>> {
    maxima.iter().zip(valid).map(|(&m, &v)| if v == 0 { None } else { Some(v - m) }).collect()
}

/// First non-empty level of query `q` (one class): Some((level, count)) or None.
fn first_level(h: &Histogram, q: usize) -> Option<(u16, u64)> {
    let width = h.max_distance + 1;
    let cells = &h.counts[q * h.classes * width..(q + 1) * h.classes * width];
    (0..width).find_map(|lvl| {
        let n: u64 = (0..h.classes).map(|c| cells[c * width + lvl]).sum();
        (n > 0).then_some((lvl as u16, n))
    })
}

/// Build a plain-token index over `reference`, then check appmax-derived d1 and its agreement with every
/// existing kNN path, for every radius 0..=d (and one beyond), heap and mmap loading, and several batch sizes.
fn check(tag: &str, reference: &[i16], d: usize, counts: &[i64], queries: &[i16]) -> Vec<Option<(u16, u64)>> {
    let rows = reference.len() / d;
    let expected = brute(reference, d, queries);
    let dir = tmpdir(tag);
    let rp = dir.join("reference.npy");
    npy::write(&rp, &Npy::from_array(&[rows, d], ArrayRef::I16(reference))).unwrap();
    let out = dir.join("plain_tokens.idx");
    build(&BuildSpec { reference: &rp, labels: None, counts, classes: 1, layout: Layout::Plain, grouping: Grouping::Tokens, chunk_rows: CHUNK_ROWS, out: &out }).unwrap();
    let qm = Matrix::new(queries.len() / d, d, queries.to_vec()).unwrap();
    let rm = Matrix::new(rows, d, reference.to_vec()).unwrap();
    let bitmap = BitmapKnnIndex::new(rm.view(), counts, &vec![0; rows], 1, false).unwrap();
    let full = bitmap.histogram(qm.view(), d).unwrap();
    for mode in [Mode::Heap, Mode::Mmap] {
        let file = IndexFile::open(&out, mode).unwrap();
        for batch in [1usize, 3, 8, 64] {
            let (maxima, valid) = file.view().app_max_batched(qm.view(), &[0, rows as u64], rows, batch).unwrap();
            let d1 = d1_from_appmax(&maxima, &valid);
            for (q, (&(v, exp), got)) in expected.iter().zip(&d1).enumerate() {
                assert_eq!(valid[q], v, "{tag} {mode:?} batch {batch} q{q} valid");
                assert_eq!(*got, exp.map(|e| e.0), "{tag} {mode:?} batch {batch} q{q} d1");
            }
        }
        // The existing kNN paths: first non-empty level up to the radius, all ties counted.
        for r in 0..=(d as i64 + 1) {
            let kstop_file = file.view().histogram_kstop_batched(qm.view(), &[(1, r)], None, 4).unwrap();
            let kstop_mem = bitmap.histogram_kstop(qm.view(), &[(1, r)], None).unwrap();
            for (q, &(_, exp)) in expected.iter().enumerate() {
                let within = exp.filter(|&(d1, _)| d1 as i64 <= r);
                assert_eq!(first_level(&kstop_file, q), within, "{tag} {mode:?} r {r} q{q} plain-file k-stop");
                assert_eq!(first_level(&kstop_mem, q), within, "{tag} r {r} q{q} bitmap k-stop");
            }
        }
    }
    for (q, &(_, exp)) in expected.iter().enumerate() {
        assert_eq!(first_level(&full, q), exp, "{tag} q{q} full histogram");
    }
    let _ = std::fs::remove_dir_all(&dir);
    expected.into_iter().map(|(_, e)| e).collect()
}

#[test]
fn d1_hand_cases() {
    // Feature 3 bin 2 is in the vocabulary (4 bins) but no reference row uses it.
    let counts = [3i64, 3, 3, 4];
    #[rustfmt::skip]
    let reference: Vec<i16> = vec![
        0, 0, 0, 0,
        0, 0, 0, 0, // duplicate of row 0
        1, 1, 1, 1,
        2, 2, 2, 3,
        0, 1, 2, 3,
    ];
    #[rustfmt::skip]
    let queries: Vec<i16> = vec![
        0, 0, 0, 0,     // identical: d1 0, two duplicate rows
        0, 0, 0, 1,     // one mismatch against both duplicates
        2, 2, 0, 0,     // two mismatches: tie of rows 0, 1 and 3
        -1, 0, -1, 0,   // missing values skipped: valid 2, d1 0 against rows 0 and 1
        5, 0, 0, 0,     // out-of-vocabulary bin: valid, never matches
        0, 0, 0, 2,     // in-vocabulary bin unused by the reference: valid, never matches
        -1, -1, -1, -1, // no valid feature
        2, 1, 0, 2,     // three mismatches against every row: all five rows tie
    ];
    let got = check("hand", &reference, 4, &counts, &queries);
    let expected = [Some((0, 2)), Some((1, 2)), Some((2, 3)), Some((0, 2)), Some((1, 2)), Some((1, 2)), None, Some((3, 5))];
    assert_eq!(got, expected);
}

fn random_case(tag: &str, rows: usize, d: usize, seed: u64) {
    let mut rng = Rng(seed);
    let counts: Vec<i64> = (0..d).map(|_| 2 + rng.below(9) as i64).collect();
    // Duplicate-heavy pool, so exact twins and large ties occur.
    let pool: Vec<Vec<i16>> = (0..1 + rows / 7).map(|_| counts.iter().map(|&c| rng.below(c as u64) as i16).collect()).collect();
    let mut reference = Vec::with_capacity(rows * d);
    for _ in 0..rows {
        reference.extend(pool[rng.below(pool.len() as u64) as usize].iter().copied());
    }
    let mut queries = Vec::new();
    for q in 0..29 {
        for f in 0..d {
            queries.push(match (q, rng.below(10)) {
                (0, _) => reference[(rows - 1) * d + f], // twin of the last row (last chunk)
                (1, _) => -1,                           // no valid feature
                (2, _) => counts[f] as i16 + 1,         // every bin out of range: d1 = valid
                (_, 0) => -1,
                (_, 1) => counts[f] as i16 + 2,
                _ => rng.below(counts[f] as u64) as i16,
            });
        }
    }
    let got = check(tag, &reference, d, &counts, &queries);
    assert_eq!(got[0].map(|x| x.0), Some(0), "twin query");
    assert_eq!(got[1], None, "all-missing query");
    assert_eq!(got[2], Some((d as u16, rows as u64)), "all rows tie at the maximum distance");
}

#[test]
fn d1_random_single_chunk() {
    random_case("single", 4_000, 11, 0x5eed_0001);
}

#[test]
fn d1_random_multi_chunk() {
    random_case("multi", 2 * CHUNK_ROWS + 333, 9, 0x5eed_0002);
}

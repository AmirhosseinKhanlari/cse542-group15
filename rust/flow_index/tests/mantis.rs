//! The streamed plain / RRR / Mantis class-table indexes (`flow_index::mantis`) against the existing exact
//! `BitmapKnnIndex::histogram_kstop`: identical class-by-distance cells and votes, exact segment reconstruction,
//! the exact token partition, heap and mmap loading, single- and multi-chunk references, and 1 or 2 classes.

use std::path::PathBuf;

use flow_index::mantis::{build, BuildSpec, Grouping, IndexFile, Layout, Mode, CHUNK_ROWS};
use flow_index::npy::{self, Npy};
use flow_index::{refine_partition_word, ArrayRef, BitmapKnnIndex, Matrix};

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
    let d = std::env::temp_dir().join(format!("mantis_test_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

struct Case {
    rows: usize,
    counts: Vec<i64>,
    reference: Vec<i16>,
    labels: Vec<i64>,
    queries: Vec<i16>,
    classes: usize,
}

/// Duplicate-heavy rows, two exactly dependent features (identical postings) and one derived feature, so
/// equivalence classes merge tokens; queries include twins, OOV bins and missing values.
fn case(rng: &mut Rng, rows: usize, d: usize, classes: usize) -> Case {
    let counts: Vec<i64> = (0..d).map(|_| 2 + rng.below(8) as i64).collect();
    let pool: Vec<Vec<i16>> = (0..1 + rows / 5).map(|_| counts.iter().map(|&c| rng.below(c as u64) as i16).collect()).collect();
    let mut reference = Vec::with_capacity(rows * d);
    for _ in 0..rows {
        let mut row = pool[rng.below(pool.len() as u64) as usize].clone();
        row[1] = (row[0] as i64 % counts[1]) as i16; // dependent feature
        if d > 3 {
            row[3] = (row[2] == 0) as i16; // indicator: shares a posting with feature 2's bin 0
        }
        reference.extend(row);
    }
    let mut counts = counts;
    if d > 3 {
        counts[3] = 2;
    }
    let labels = (0..rows).map(|_| rng.below(classes as u64) as i64).collect();
    let mut queries = Vec::new();
    for q in 0..9 {
        for f in 0..d {
            queries.push(match (q, rng.below(10)) {
                (0, _) if rows > 0 => reference[f],
                (_, 0) => -1,
                (_, 1) => counts[f] as i16 + 1,
                _ => rng.below(counts[f] as u64) as i16,
            });
        }
    }
    Case { rows, counts, reference, labels, queries, classes }
}

fn configs(d: usize) -> Vec<(i64, i64)> {
    let d = d as i64;
    vec![(1, 0), (1, d), (5, 1), (10, d / 2), (100, d), (3, -1), (1000, 2)]
}

fn check(c: &Case, d: usize, tag: &str) {
    let dir = tmpdir(tag);
    let (rp, lp) = (dir.join("reference.npy"), dir.join("labels.npy"));
    npy::write(&rp, &Npy::from_array(&[c.rows, d], ArrayRef::I16(&c.reference))).unwrap();
    npy::write(&lp, &Npy::from_array(&[c.rows], ArrayRef::I64(&c.labels))).unwrap();
    let reference = Matrix::new(c.rows, d, c.reference.clone()).unwrap();
    let queries = Matrix::new(c.queries.len() / d, d, c.queries.clone()).unwrap();
    let all = configs(d);
    for grouping in [Grouping::Tokens, Grouping::Classes, Grouping::ClassesCanonical] {
        let base = BitmapKnnIndex::new(reference.view(), &c.counts, &c.labels, c.classes, grouping != Grouping::Tokens).unwrap();
        for single in all.iter().map(|&x| vec![x]).chain([all.clone()]) {
            let expected = base.histogram_kstop(queries.view(), &single, None).unwrap();
            for layout in [Layout::Plain, Layout::Rrr] {
                let out = dir.join(format!("{grouping:?}_{layout:?}.idx"));
                if !out.exists() {
                    let labels = (c.classes > 1).then_some(lp.as_path());
                    let report = build(&BuildSpec {
                        reference: &rp, labels, counts: &c.counts, classes: c.classes, layout, grouping,
                        chunk_rows: CHUNK_ROWS, out: &out,
                    })
                    .unwrap();
                    assert_eq!(report.rows, c.rows);
                    let file = IndexFile::open(&out, Mode::Heap).unwrap();
                    let labels = (c.classes > 1).then_some(lp.as_path());
                    assert_eq!(file.view().verify_against(&rp, labels).unwrap(), 0, "{tag} {grouping:?} {layout:?} reconstruction");
                    if grouping != Grouping::Tokens {
                        // Exact partition: same group iff same refine_partition_word class; abundance ordered.
                        let offs: Vec<u32> = std::iter::once(0).chain(c.counts.iter().scan(0u32, |a, &x| { *a += x as u32; Some(*a) })).collect();
                        let part = refine_partition_word(reference.view(), &offs, 64).unwrap().token_class;
                        let map = file.view().map;
                        for a in 0..map.len() {
                            for b in 0..map.len() {
                                assert_eq!(map[a] == map[b], part[a] == part[b], "{tag} partition tokens {a} {b}");
                            }
                        }
                        let mut sizes = vec![0usize; file.groups];
                        for &g in map.iter().filter(|&&g| g != u32::MAX) {
                            sizes[g as usize] += 1;
                        }
                        if grouping == Grouping::Classes {
                            assert!(sizes.windows(2).all(|w| w[0] >= w[1]), "{tag} abundance order {sizes:?}");
                        } else {
                            // Canonical: class IDs appear in first-token order, as BitmapKnnIndex(color=true).
                            let firsts: Vec<u32> = map.iter().copied().filter(|&g| g != u32::MAX)
                                .fold(Vec::new(), |mut v, g| { if !v.contains(&g) { v.push(g); } v });
                            assert!(firsts.windows(2).all(|w| w[0] < w[1]), "{tag} canonical order {firsts:?}");
                        }
                    }
                }
                for mode in [Mode::Heap, Mode::Mmap] {
                    let file = IndexFile::open(&out, mode).unwrap();
                    let mut levels = 0u64;
                    let got = file.view().histogram_kstop(queries.view(), &single, Some(&mut levels)).unwrap();
                    assert_eq!(got, expected, "{tag} {grouping:?} {layout:?} {mode:?} {single:?}");
                    assert_eq!(got.votes(&single).unwrap(), expected.votes(&single).unwrap());
                    for batch in [2usize, 4, 9, 64] {
                        let batched = file.view().histogram_kstop_batched(queries.view(), &single, None, batch).unwrap();
                        assert_eq!(batched, expected, "{tag} {grouping:?} {layout:?} {mode:?} batch {batch}");
                    }
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn single_chunk_indexes_equal_bitmap_kstop() {
    let mut rng = Rng(0xa5a5_1234);
    for (i, &(rows, d, classes)) in [(1usize, 3usize, 1usize), (64, 5, 2), (65, 6, 1), (777, 9, 2), (4032, 22, 1), (5000, 40, 2)].iter().enumerate() {
        let c = case(&mut rng, rows, d, classes);
        check(&c, d, &format!("single{i}"));
    }
}

#[test]
fn multi_chunk_indexes_equal_bitmap_kstop() {
    // 140,000 rows = three 64,512-row chunks (the last partial); wide enough for 7 counter planes.
    let mut rng = Rng(0x77_5eed);
    let c = case(&mut rng, 140_000, 6, 2);
    check(&c, 6, "multi_a");
    let c = case(&mut rng, 70_000, 111, 1);
    check(&c, 111, "multi_b");
}

#[test]
fn compressed_layout_is_smaller_on_sparse_tokens_and_rejects_bad_input() {
    let mut rng = Rng(3);
    let c = case(&mut rng, 20_000, 12, 1);
    let dir = tmpdir("sizes");
    let rp = dir.join("reference.npy");
    npy::write(&rp, &Npy::from_array(&[c.rows, 12], ArrayRef::I16(&c.reference))).unwrap();
    let mut sizes = Vec::new();
    for layout in [Layout::Plain, Layout::Rrr] {
        let out = dir.join(format!("{layout:?}.idx"));
        let r = build(&BuildSpec { reference: &rp, labels: None, counts: &c.counts, classes: 1, layout, grouping: Grouping::Tokens, chunk_rows: CHUNK_ROWS, out: &out }).unwrap();
        assert_eq!(r.plain_payload_bytes, (r.groups * r.chunks * CHUNK_ROWS / 8) as u64);
        sizes.push(r.payload_bytes);
    }
    assert!(sizes[1] < sizes[0], "RRR payload {} should be below plain {}", sizes[1], sizes[0]);
    let bad = BuildSpec { reference: &rp, labels: None, counts: &c.counts, classes: 1, layout: Layout::Rrr, grouping: Grouping::Tokens, chunk_rows: 1000, out: &dir.join("x.idx") };
    assert!(build(&bad).is_err(), "chunk_rows must be a multiple of 64,512");
    let mut short = c.counts.clone();
    short.pop();
    let bad = BuildSpec { reference: &rp, labels: None, counts: &short, classes: 1, layout: Layout::Rrr, grouping: Grouping::Tokens, chunk_rows: CHUNK_ROWS, out: &dir.join("y.idx") };
    assert!(build(&bad).is_err(), "width mismatch");
    let _ = std::fs::remove_dir_all(&dir);
}

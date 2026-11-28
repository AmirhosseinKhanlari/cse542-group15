//! Distributed exactness of the Mantis plain-bitmap backend (`experiments/aws-mantis-integration`), without TCP:
//! the reference is partitioned like `distributed::staging` (one seeded permutation, balanced floor ranges), each
//! shard gets its own `mantis::build` Plain/Tokens index file, the per-shard k-stop histograms are summed with
//! `Histogram::add` exactly as the coordinator's `reduce_histograms` does, and the result is compared with an
//! independent scalar oracle (copied from `tests/kstop.rs`: direct comparisons, full sort, per-class counts).
//!
//! * R1: tie-inclusive votes of the summed Mantis shards equal the oracle and the summed `BitmapKnnIndex` (Ck) shards
//!   cell for cell; W in {1, 2, 3, 4, 8} including empty shards, 1 and 3 classes, heap and mmap, query batches
//!   1 / 4 / 32, and a shard larger than one 64,512-row chunk.
//! * R3: the global nearest distance d1 and its tie count are the first non-empty level of the merged cells; all-zero
//!   cells when no row lies within the radius or the query has no valid feature.
//! * R4: the mean of the k smallest distances from the merged cells equals the sorted brute-force distances.

use std::path::{Path, PathBuf};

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

fn distances(reference: &[Vec<i16>], q: &[i16]) -> Vec<i64> {
    reference.iter().map(|row| row.iter().zip(q).filter(|(&x, &v)| v >= 0 && x != v).count() as i64).collect()
}

/// Tie-inclusive votes (as `tests/kstop.rs::oracle`).
fn oracle(reference: &[Vec<i16>], labels: &[i64], queries: &[Vec<i16>], configs: &[(i64, i64)], classes: usize) -> Vec<i64> {
    let mut out = vec![0i64; configs.len() * queries.len() * classes];
    for (i, q) in queries.iter().enumerate() {
        if q.iter().all(|&v| v < 0) {
            continue;
        }
        let d = distances(reference, q);
        for (a, &(k, r)) in configs.iter().enumerate() {
            let mut eligible: Vec<i64> = d.iter().copied().filter(|&x| x <= r).collect();
            eligible.sort_unstable();
            if eligible.is_empty() {
                continue;
            }
            let cutoff = eligible[(k as usize).min(eligible.len()) - 1];
            for (&x, &c) in d.iter().zip(labels) {
                if x <= cutoff {
                    out[(a * queries.len() + i) * classes + c as usize] += 1;
                }
            }
        }
    }
    out
}

struct Case {
    reference: Vec<Vec<i16>>,
    labels: Vec<i64>,
    queries: Vec<Vec<i16>>,
    counts: Vec<i64>,
}

impl Case {
    /// Duplicate-heavy rows; queries with missing, out-of-vocabulary, all-missing, twin and near-twin rows.
    fn random(rng: &mut Rng, n: usize, d: usize, classes: usize) -> Self {
        let counts: Vec<i64> = (0..d).map(|_| 2 + rng.below(9) as i64).collect();
        let pool: Vec<Vec<i16>> = (0..1 + n / 4).map(|_| counts.iter().map(|&c| rng.below(c as u64) as i16).collect()).collect();
        let reference: Vec<Vec<i16>> = (0..n).map(|_| pool[rng.below(pool.len() as u64) as usize].clone()).collect();
        let labels: Vec<i64> = (0..n).map(|_| rng.below(classes as u64) as i64).collect();
        let mut queries: Vec<Vec<i16>> = (0..6)
            .map(|_| {
                counts
                    .iter()
                    .map(|&c| match rng.below(10) {
                        0 => -1,
                        1 => c as i16 + rng.below(3) as i16,
                        _ => rng.below(c as u64) as i16,
                    })
                    .collect()
            })
            .collect();
        if n > 0 {
            queries.push(reference[0].clone());
            let mut near = reference[n - 1].clone();
            near[0] = ((near[0] as i64 + 1) % counts[0]) as i16;
            queries.push(near);
        }
        queries.push(vec![-1; d]);
        Self { reference, labels, queries, counts }
    }
}

fn configs_for(n: usize, d: usize) -> Vec<(i64, i64)> {
    let (d, n) = (d as i64, n as i64);
    vec![(1, -1), (1, 0), (1, 1), (2, 2), (3, d / 2), (1, d), (n + 5, d), (n.max(1), 3), (7, d + 4), (1000, d),
         (5, d / 8), (10, d / 4), (50, d / 3), (100, d / 2)]
}

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("mantis_distributed_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Staging-like partition: one seeded Fisher-Yates permutation, shard i = permuted positions [floor(iN/W), floor((i+1)N/W)).
fn partition(n: usize, workers: usize, seed: u64) -> Vec<Vec<usize>> {
    let mut perm: Vec<usize> = (0..n).collect();
    let mut rng = Rng(seed | 1);
    for i in (1..n).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        perm.swap(i, j);
    }
    (0..workers).map(|i| perm[i * n / workers..(i + 1) * n / workers].to_vec()).collect()
}

/// One worker's Mantis file from its rows (the worker's own path: int16 reference npy + int64 labels npy).
fn mantis_shard(dir: &Path, tag: &str, case: &Case, rows: &[usize], classes: usize, mode: Mode) -> IndexFile {
    let d = case.counts.len();
    let reference: Vec<i16> = rows.iter().flat_map(|&r| case.reference[r].iter().copied()).collect();
    let labels: Vec<i64> = rows.iter().map(|&r| case.labels[r]).collect();
    let (rp, lp, out) = (dir.join(format!("{tag}.ref.npy")), dir.join(format!("{tag}.labels.npy")), dir.join(format!("{tag}.idx")));
    npy::write(&rp, &Npy::from_array(&[rows.len(), d], ArrayRef::I16(&reference))).unwrap();
    npy::write(&lp, &Npy::from_array(&[rows.len()], ArrayRef::I64(&labels))).unwrap();
    build(&BuildSpec { reference: &rp, labels: Some(&lp), counts: &case.counts, classes, layout: Layout::Plain,
                       grouping: Grouping::Tokens, chunk_rows: CHUNK_ROWS, out: &out }).unwrap();
    let file = IndexFile::open(&out, mode).unwrap();
    assert_eq!((file.rows, file.features, file.classes), (rows.len(), d, classes));
    file
}

fn query_matrix(case: &Case) -> Matrix<i16> {
    Matrix::new(case.queries.len(), case.counts.len(), case.queries.iter().flatten().copied().collect()).unwrap()
}

/// Merged Mantis cells and merged Ck cells for one partition (the coordinator's sum).
fn merged(dir: &Path, case: &Case, shards: &[Vec<usize>], classes: usize, configs: &[(i64, i64)], mode: Mode, batch: usize) -> (Histogram, Histogram) {
    let d = case.counts.len();
    let q = query_matrix(case);
    let radius = configs.iter().map(|c| c.1).max().unwrap().clamp(0, d as i64) as usize;
    let (mut mantis_sum, mut ck_sum) = (Histogram::empty(case.queries.len(), classes, radius, d), Histogram::empty(case.queries.len(), classes, radius, d));
    for (i, rows) in shards.iter().enumerate() {
        let file = mantis_shard(dir, &format!("s{i}"), case, rows, classes, mode);
        let local = file.view().histogram_kstop_batched(q.view(), configs, None, batch).unwrap();
        mantis_sum.add(&local).unwrap();
        let part: Vec<i16> = rows.iter().flat_map(|&r| case.reference[r].iter().copied()).collect();
        let labels: Vec<i64> = rows.iter().map(|&r| case.labels[r]).collect();
        let m = Matrix::new(rows.len(), d, part).unwrap();
        let ck = BitmapKnnIndex::new(m.view(), &case.counts, &labels, classes, false).unwrap();
        ck_sum.add(&ck.histogram_kstop(q.view(), configs, None).unwrap()).unwrap();
    }
    (mantis_sum, ck_sum)
}

#[test]
fn r1_summed_mantis_shards_equal_the_oracle_and_ck() {
    let mut rng = Rng(0x0a5_542);
    let dir = tmpdir("r1");
    let mut trial = 0;
    for &n in &[0usize, 1, 2, 63, 64, 65, 200, 1025] {
        for &workers in &[1usize, 2, 3, 4, 8] {
            let d = 4 + trial % 7;
            let classes = if trial % 2 == 0 { 1 } else { 3 };
            let case = Case::random(&mut rng, n, d, classes);
            let configs = configs_for(n, d);
            let expected = oracle(&case.reference, &case.labels, &case.queries, &configs, classes);
            let shards = partition(n, workers, 542 + trial as u64);
            let (mode, batch) = match trial % 3 { 0 => (Mode::Heap, 1), 1 => (Mode::Mmap, 4), _ => (Mode::Heap, 32) };
            let (m, ck) = merged(&dir, &case, &shards, classes, &configs, mode, batch);
            assert_eq!(m.votes(&configs).unwrap().data, expected, "n {n} W {workers} trial {trial}");
            assert_eq!(m, ck, "Mantis and Ck merged cells differ: n {n} W {workers} trial {trial}");
            trial += 1;
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn r1_multi_chunk_shards() {
    // Two shards of about 64,700 rows each: every shard spans two 64,512-row chunks.
    let mut rng = Rng(0xc4_0c4);
    let n = 2 * CHUNK_ROWS + 333;
    let case = Case::random(&mut rng, n, 6, 3);
    let configs = vec![(1, 6), (10, 6), (1, 1), (500, 2), (3, 0)];
    let expected = oracle(&case.reference, &case.labels, &case.queries, &configs, 3);
    let dir = tmpdir("chunks");
    let (m, ck) = merged(&dir, &case, &partition(n, 2, 77), 3, &configs, Mode::Mmap, 8);
    assert_eq!(m.votes(&configs).unwrap().data, expected);
    assert_eq!(m, ck);
    let _ = std::fs::remove_dir_all(&dir);
}

/// First non-empty level and its count, per query, from merged single-class or multi-class cells.
fn first_level(h: &Histogram, q: usize) -> Option<(usize, u64)> {
    let width = h.max_distance + 1;
    (0..width).find_map(|lvl| {
        let n: u64 = (0..h.classes).map(|c| h.counts[(q * h.classes + c) * width + lvl]).sum();
        (n > 0).then_some((lvl, n))
    })
}

#[test]
fn r3_global_d1_and_ties_from_merged_cells() {
    let mut rng = Rng(0xd1_d1);
    let dir = tmpdir("r3");
    for (trial, &(n, workers)) in [(300usize, 4usize), (65, 8), (1, 3), (1025, 2)].iter().enumerate() {
        let d = 7;
        let case = Case::random(&mut rng, n, d, 2);
        let shards = partition(n, workers, 9 + trial as u64);
        for radius in [d as i64, 1] {
            let configs = vec![(1, radius)];
            let (m, _) = merged(&dir, &case, &shards, 2, &configs, Mode::Heap, 8);
            for (i, q) in case.queries.iter().enumerate() {
                let got = first_level(&m, i);
                if q.iter().all(|&v| v < 0) {
                    assert_eq!(got, None, "all-missing query must give all-zero cells");
                    continue;
                }
                let dist = distances(&case.reference, q);
                let d1 = dist.iter().copied().min().unwrap();
                let ties = dist.iter().filter(|&&x| x == d1).count() as u64;
                let expected = (d1 <= radius).then_some((d1 as usize, ties));
                assert_eq!(got, expected, "trial {trial} radius {radius} query {i}");
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn r4_mean_top_k_from_merged_cells() {
    let mut rng = Rng(0x70_9010);
    let dir = tmpdir("r4");
    let (n, d, k) = (900usize, 9usize, 10u64);
    let case = Case::random(&mut rng, n, d, 1);
    let configs = vec![(k as i64, d as i64)];
    let (m, _) = merged(&dir, &case, &partition(n, 4, 3), 1, &configs, Mode::Heap, 8);
    let width = m.max_distance + 1;
    for (i, q) in case.queries.iter().enumerate() {
        if q.iter().all(|&v| v < 0) {
            continue;
        }
        let mut dist = distances(&case.reference, q);
        dist.sort_unstable();
        let want: f64 = dist[..k as usize].iter().sum::<i64>() as f64 / k as f64;
        let (mut taken, mut total) = (0u64, 0u64);
        for lvl in 0..width {
            let take = m.counts[i * width + lvl].min(k - taken);
            taken += take;
            total += take * lvl as u64;
            if taken == k {
                break;
            }
        }
        assert_eq!(taken, k);
        assert_eq!(total as f64 / k as f64, want, "query {i}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

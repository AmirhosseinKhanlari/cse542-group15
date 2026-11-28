//! The opt-in k-aware bitmap extraction (Ck / Dk) against an independent scalar oracle: direct bin
//! comparisons, a full sort of eligible distances and per-class counting. The oracle shares no code with
//! any index. Ported from experiment/local-research-followups (tests/kstop_weighted.rs @ 60dc3ad) without the
//! weighted (Bw) cases, and extended to CESNET-TLS22 widths (up to 120 features, i.e. 7 counter planes).

use flow_index::{BitmapKnnIndex, Histogram, KnnIndex, Matrix, Method, RetrievalStats};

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

/// Distances of every reference row to one query (mismatches over query-valid features).
fn distances(reference: &[Vec<i16>], q: &[i16]) -> Vec<i64> {
    reference.iter().map(|row| row.iter().zip(q).filter(|(&x, &v)| v >= 0 && x != v).count() as i64).collect()
}

/// Tie-inclusive votes: keep d <= r, cutoff = k-th smallest eligible distance (largest if fewer),
/// count every row with d <= cutoff per class. Queries without a valid feature get zero votes.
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
    /// Few distinct rows drawn with replacement (heavy duplication, many exact ties), labels drawn
    /// independently so one vector can carry several classes; queries include missing (-1), OOV and
    /// all-missing rows and an exact twin.
    fn random(rng: &mut Rng, n: usize, d: usize, classes: usize) -> Self {
        let counts: Vec<i64> = (0..d).map(|_| 2 + rng.below(9) as i64).collect();
        let pool: Vec<Vec<i16>> = (0..1 + n / 4)
            .map(|_| counts.iter().map(|&c| rng.below(c as u64) as i16).collect())
            .collect();
        let reference: Vec<Vec<i16>> = (0..n).map(|_| pool[rng.below(pool.len() as u64) as usize].clone()).collect();
        let labels: Vec<i64> = (0..n).map(|_| rng.below(classes as u64) as i64).collect();
        let mut queries: Vec<Vec<i16>> = (0..6)
            .map(|_| {
                counts
                    .iter()
                    .map(|&c| match rng.below(10) {
                        0 => -1,
                        1 => c as i16 + rng.below(3) as i16, // out of vocabulary
                        _ => rng.below(c as u64) as i16,
                    })
                    .collect()
            })
            .collect();
        if n > 0 {
            queries.push(reference[0].clone()); // exact twin
            // A near twin: one feature changed, so distance-1 ties exist.
            let mut near = reference[n - 1].clone();
            near[0] = ((near[0] as i64 + 1) % counts[0]) as i16;
            queries.push(near);
        }
        queries.push(vec![-1; d]);
        Self { reference, labels, queries, counts }
    }

    fn matrix(rows: &[Vec<i16>], d: usize) -> Matrix<i16> {
        Matrix::new(rows.len(), d, rows.iter().flatten().copied().collect()).unwrap()
    }
}

fn configs_for(n: usize, d: usize) -> Vec<(i64, i64)> {
    let d = d as i64;
    let n = n as i64;
    vec![(1, -1), (1, 0), (1, 1), (2, 2), (3, d / 2), (1, d), (n + 5, d), (n.max(1), 3), (7, d + 4), (1000, d),
         (5, d / 8), (10, d / 4), (50, d / 3), (100, d / 2)]
}

#[test]
fn kstop_votes_equal_the_scalar_oracle() {
    let mut rng = Rng(0x5eed_542);
    for trial in 0..160 {
        let n = [0usize, 1, 2, 63, 64, 65, 200, 1025, 1500][trial % 9];
        let d = 3 + (trial % 7) * 3; // 3..21 features, so up to 5 counter planes
        let classes = 1 + trial % 4;
        check(&mut rng, n, d, classes, trial);
    }
}

#[test]
fn kstop_votes_equal_the_scalar_oracle_at_cesnet_widths() {
    // FS-A has 22 features (5 planes) and FS-B 111 (7 planes); cover 22..120 including plane boundaries.
    let mut rng = Rng(0xce5_7e7);
    for (trial, &d) in [22usize, 31, 32, 63, 64, 65, 100, 111, 120].iter().enumerate() {
        for &n in &[1usize, 64, 65, 700] {
            check(&mut rng, n, d, 1 + trial % 3, trial);
        }
    }
}

fn check(rng: &mut Rng, n: usize, d: usize, classes: usize, trial: usize) {
    let case = Case::random(rng, n, d, classes);
    let reference = Case::matrix(&case.reference, d);
    let queries = Case::matrix(&case.queries, d);
    let all = configs_for(n, d);
    let expected = oracle(&case.reference, &case.labels, &case.queries, &all, classes);
    for color in [false, true] {
        let index = BitmapKnnIndex::new(reference.view(), &case.counts, &case.labels, classes, color).unwrap();
        assert_eq!(index.retrieve_many(queries.view(), &all).unwrap().data, expected, "baseline trial {trial} d {d}");
        assert_eq!(index.retrieve_many_kstop(queries.view(), &all).unwrap().data, expected, "kstop trial {trial} d {d} color {color}");
        // Each configuration alone (the one-configuration-per-run usage) as well as the whole grid.
        for (a, &cfg) in all.iter().enumerate() {
            let got = index.retrieve_many_kstop(queries.view(), &[cfg]).unwrap().data;
            let block = case.queries.len() * classes;
            assert_eq!(got, expected[a * block..(a + 1) * block], "kstop trial {trial} d {d} config {cfg:?}");
        }
    }
    let mut packed = KnnIndex::new(reference.view(), &case.counts, &case.labels, Some(classes as u64), 3, 64, 10).unwrap();
    let mut stats = RetrievalStats::default();
    assert_eq!(packed.retrieve_many(queries.view(), &all, Method::Histogram, None, &mut stats).unwrap().data, expected,
               "packed histogram trial {trial} d {d}");
}

#[test]
fn cells_up_to_each_cutoff_equal_packed_cells() {
    // The exact-distance check used by the CESNET benchmark: every bitmap arm's class-by-distance cells
    // equal the packed histogram's up to the configuration's cutoff (k-stop leaves cells above it zero).
    let mut rng = Rng(9_001);
    for trial in 0..30 {
        let n = 1 + trial * 53;
        let d = [22usize, 111, 7, 40][trial % 4];
        let classes = 1 + trial % 2;
        let case = Case::random(&mut rng, n, d, classes);
        let reference = Case::matrix(&case.reference, d);
        let queries = Case::matrix(&case.queries, d);
        let mut packed = KnnIndex::new(reference.view(), &case.counts, &case.labels, Some(classes as u64), 3, 64, 10).unwrap();
        for &(k, r) in &configs_for(n, d) {
            if r < 0 {
                continue;
            }
            let full = packed.histogram(queries.view(), Some(r)).unwrap();
            let width = full.max_distance + 1;
            for color in [false, true] {
                let index = BitmapKnnIndex::new(reference.view(), &case.counts, &case.labels, classes, color).unwrap();
                let plain = index.histogram(queries.view(), (r as usize).min(d)).unwrap();
                assert_eq!(plain, full, "bitmap cells trial {trial} r {r} color {color}");
                let cut = index.histogram_kstop(queries.view(), &[(k, r)], None).unwrap();
                for (qi, q) in case.queries.iter().enumerate() {
                    let valid = q.iter().filter(|&&v| v >= 0).count();
                    let row = |h: &Histogram, c: usize| h.counts[(qi * classes + c) * width..(qi * classes + c + 1) * width].to_vec();
                    // Cutoff: first level where the running total reaches k, capped at min(r, valid).
                    let mut cum = 0u64;
                    let mut cutoff = (r as usize).min(valid).min(width - 1);
                    for lvl in 0..width {
                        cum += (0..classes).map(|c| full.counts[(qi * classes + c) * width + lvl]).sum::<u64>();
                        if cum >= k as u64 {
                            cutoff = cutoff.min(lvl);
                            break;
                        }
                    }
                    for c in 0..classes {
                        assert_eq!(row(&cut, c)[..=cutoff], row(&full, c)[..=cutoff], "kstop cells trial {trial} q {qi} k {k} r {r}");
                    }
                }
            }
        }
    }
}

#[test]
fn kstop_evaluates_fewer_levels_and_keeps_needed_cells() {
    // 300 copies of 4 vectors: every query has many exact twins, so (1, d) settles at level 0.
    let d = 12;
    let base: Vec<Vec<i16>> = (0..4).map(|v| (0..d).map(|f| ((v + f) % 3) as i16).collect()).collect();
    let rows: Vec<Vec<i16>> = (0..1200).map(|r| base[r % 4].clone()).collect();
    let labels: Vec<i64> = (0..1200).map(|r| (r % 2) as i64).collect();
    let reference = Case::matrix(&rows, d);
    let queries = Case::matrix(&base, d);
    let index = BitmapKnnIndex::new(reference.view(), &vec![3; d], &labels, 2, false).unwrap();
    let full = index.histogram(queries.view(), d).unwrap();
    let mut levels = 0;
    let cut = index.histogram_kstop(queries.view(), &[(1, d as i64)], Some(&mut levels)).unwrap();
    assert_eq!(levels, 4, "one level per query");
    for q in 0..4 {
        for c in 0..2 {
            let at = (q * 2 + c) * (d + 1);
            assert_eq!(cut.counts[at], full.counts[at]); // level 0 exact
            assert!(cut.counts[at + 1..at + d + 1].iter().all(|&x| x == 0)); // above the cutoff: untouched
        }
    }
    assert_eq!(cut.votes(&[(1, d as i64)]).unwrap(), full.votes(&[(1, d as i64)]).unwrap());
    // A radius-bounded configuration that never reaches k evaluates exactly min(r, valid) + 1 levels.
    let mut levels = 0;
    index.histogram_kstop(queries.view(), &[(100_000, 3)], Some(&mut levels)).unwrap();
    assert_eq!(levels, 4 * 4);
}

#[test]
fn invalid_kstop_configurations_are_rejected() {
    let reference = Matrix::new(2, 2, vec![0i16, 1, 1, 0]).unwrap();
    let index = BitmapKnnIndex::new(reference.view(), &[2, 2], &[0, 1], 2, true).unwrap();
    let q = Matrix::new(1, 2, vec![0i16, 0]).unwrap();
    assert!(index.retrieve_many_kstop(q.view(), &[]).is_err());
    assert!(index.retrieve_many_kstop(q.view(), &[(0, 1)]).is_err());
}

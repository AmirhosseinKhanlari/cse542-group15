//! The opt-in k-aware bitmap extraction and the weighted (deduplicated) backend against an independent
//! scalar oracle: direct bin comparisons, a full sort of eligible distances and per-class counting.
//! The oracle shares no code with any index.

use flow_index::{BitmapKnnIndex, Histogram, KnnIndex, Matrix, Method, RetrievalStats, WeightedKnnIndex, WeightedLayout};

const LAYOUTS: [WeightedLayout; 2] = [WeightedLayout::Pairs, WeightedLayout::Vectors];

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

/// Tie-inclusive votes: keep d <= r, cutoff = k-th smallest eligible distance (largest if fewer),
/// count every row with d <= cutoff per class. Queries without a valid feature get zero votes.
fn oracle(reference: &[Vec<i16>], labels: &[i64], queries: &[Vec<i16>], configs: &[(i64, i64)], classes: usize) -> Vec<i64> {
    let mut out = vec![0i64; configs.len() * queries.len() * classes];
    for (i, q) in queries.iter().enumerate() {
        if q.iter().all(|&v| v < 0) {
            continue;
        }
        let pairs: Vec<(i64, usize)> = reference
            .iter()
            .zip(labels)
            .map(|(row, &c)| (row.iter().zip(q).filter(|(&x, &v)| v >= 0 && x != v).count() as i64, c as usize))
            .collect();
        for (a, &(k, r)) in configs.iter().enumerate() {
            let mut eligible: Vec<i64> = pairs.iter().map(|p| p.0).filter(|&d| d <= r).collect();
            eligible.sort_unstable();
            if eligible.is_empty() {
                continue;
            }
            let cutoff = eligible[(k as usize).min(eligible.len()) - 1];
            for &(d, c) in &pairs {
                if d <= cutoff {
                    out[(a * queries.len() + i) * classes + c] += 1;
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
    /// all-missing rows.
    fn random(rng: &mut Rng, n: usize, d: usize, classes: usize) -> Self {
        let counts: Vec<i64> = (0..d).map(|_| 2 + rng.below(4) as i64).collect();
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
    vec![(1, -1), (1, 0), (1, 1), (2, 2), (3, d / 2), (1, d), (n + 5, d), (n.max(1), 3), (7, d + 4), (1000, d)]
}

#[test]
fn kstop_and_weighted_votes_equal_the_scalar_oracle() {
    let mut rng = Rng(0x5eed_542);
    for trial in 0..160 {
        let n = [0usize, 1, 2, 63, 64, 65, 200, 1025, 1500][trial % 9];
        let d = 3 + (trial % 7) * 3; // 3..21 features, so up to 5 counter planes
        let classes = 1 + trial % 4;
        let case = Case::random(&mut rng, n, d, classes);
        let reference = Case::matrix(&case.reference, d);
        let queries = Case::matrix(&case.queries, d);
        let all = configs_for(n, d);
        let expected = oracle(&case.reference, &case.labels, &case.queries, &all, classes);
        for color in [false, true] {
            let index = BitmapKnnIndex::new(reference.view(), &case.counts, &case.labels, classes, color).unwrap();
            assert_eq!(index.retrieve_many(queries.view(), &all).unwrap().data, expected, "baseline trial {trial}");
            assert_eq!(index.retrieve_many_kstop(queries.view(), &all).unwrap().data, expected, "kstop trial {trial} color {color}");
            // Each configuration alone (the factorial-sweep usage) as well as the whole grid.
            for (a, &cfg) in all.iter().enumerate() {
                let got = index.retrieve_many_kstop(queries.view(), &[cfg]).unwrap().data;
                let block = case.queries.len() * classes;
                assert_eq!(got, expected[a * block..(a + 1) * block], "kstop trial {trial} config {cfg:?}");
            }
        }
        for layout in LAYOUTS {
            let weighted = WeightedKnnIndex::with_layout(reference.view(), &case.counts, &case.labels, classes, layout).unwrap();
            assert_eq!(weighted.rows(), n);
            assert!(weighted.distinct_rows() <= n && weighted.distinct_pairs() <= n);
            assert_eq!(weighted.retrieve_many(queries.view(), &all).unwrap().data, expected, "weighted {layout:?} trial {trial}");
        }
    }
}

#[test]
fn weighted_cells_equal_unweighted_packed_cells() {
    let mut rng = Rng(77);
    for trial in 0..40 {
        let n = 1 + trial * 37;
        let d = 5 + trial % 11;
        let classes = 1 + trial % 3;
        let case = Case::random(&mut rng, n, d, classes);
        let reference = Case::matrix(&case.reference, d);
        let queries = Case::matrix(&case.queries, d);
        let mut packed = KnnIndex::new(reference.view(), &case.counts, &case.labels, Some(classes as u64), 3, 64, 10).unwrap();
        let distinct: std::collections::HashSet<&Vec<i16>> = case.reference.iter().collect();
        let pairs: std::collections::HashSet<(&Vec<i16>, i64)> = case.reference.iter().zip(case.labels.iter().copied()).collect();
        for layout in LAYOUTS {
            let weighted = WeightedKnnIndex::with_layout(reference.view(), &case.counts, &case.labels, classes, layout).unwrap();
            for radius in [0usize, 1, d / 2, d] {
                let expected = packed.histogram(queries.view(), Some(radius as i64)).unwrap();
                assert_eq!(weighted.histogram(queries.view(), radius).unwrap(), expected, "{layout:?} trial {trial} radius {radius}");
            }
            let scanned = if layout == WeightedLayout::Pairs { pairs.len() } else { distinct.len() };
            assert_eq!(weighted.distinct_rows(), scanned);
            assert_eq!(weighted.distinct_pairs(), pairs.len());
        }
    }
}

#[test]
fn summed_shard_summaries_stay_exact() {
    // Shards of one reference: per-shard k-stop histograms (each stops at its own local cutoff) and
    // per-shard weighted histograms (each deduplicates only its own rows) are summed, then votes are
    // extracted once, as the TCP coordinator does.
    let mut rng = Rng(4242);
    for trial in 0..60 {
        let n = 50 + trial * 23;
        let d = 4 + trial % 9;
        let classes = 1 + trial % 3;
        let case = Case::random(&mut rng, n, d, classes);
        let reference = Case::matrix(&case.reference, d);
        let queries = Case::matrix(&case.queries, d);
        let nq = case.queries.len();
        let all = configs_for(n, d);
        let expected = oracle(&case.reference, &case.labels, &case.queries, &all, classes);
        let radius = all.iter().map(|c| c.1).max().unwrap().clamp(0, d as i64) as usize;
        let cuts = [0, n / 5, n / 2, n / 2, n];
        for color in [false, true] {
            let mut kstop = Histogram::empty(nq, classes, radius, d);
            let mut weighted = Histogram::empty(nq, classes, radius, d);
            for pair in cuts.windows(2) {
                let (a, b) = (pair[0], pair[1]);
                let part = reference.view().slice_rows(a, b);
                let shard = BitmapKnnIndex::new(part, &case.counts, &case.labels[a..b], classes, color).unwrap();
                kstop.add(&shard.histogram_kstop(queries.view(), &all, None).unwrap()).unwrap();
                let layout = LAYOUTS[usize::from(color)];
                let shard = WeightedKnnIndex::with_layout(part, &case.counts, &case.labels[a..b], classes, layout).unwrap();
                weighted.add(&shard.histogram(queries.view(), radius).unwrap()).unwrap();
            }
            assert_eq!(kstop.votes(&all).unwrap().data, expected, "kstop shards trial {trial}");
            assert_eq!(weighted.votes(&all).unwrap().data, expected, "weighted shards trial {trial}");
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
fn invalid_inputs_are_rejected() {
    let reference = Matrix::new(2, 2, vec![0i16, 1, 1, 0]).unwrap();
    assert!(WeightedKnnIndex::new(reference.view(), &[2, 2], &[0, 2], 2).is_err()); // label >= classes
    assert!(WeightedKnnIndex::new(reference.view(), &[2, 16], &[0, 1], 2).is_err()); // > 15 bins
    let missing = Matrix::new(1, 2, vec![0i16, -1]).unwrap();
    assert!(WeightedKnnIndex::new(missing.view(), &[2, 2], &[0], 1).is_err()); // incomplete reference
    let index = BitmapKnnIndex::new(reference.view(), &[2, 2], &[0, 1], 2, true).unwrap();
    let q = Matrix::new(1, 2, vec![0i16, 0]).unwrap();
    assert!(index.retrieve_many_kstop(q.view(), &[]).is_err());
    assert!(index.retrieve_many_kstop(q.view(), &[(0, 1)]).is_err());
    let mut stats = RetrievalStats::default();
    let mut packed = KnnIndex::new(reference.view(), &[2, 2], &[0, 1], Some(2), 2, 2, 2).unwrap();
    let expected = packed.retrieve_many(q.view(), &[(1, 2)], Method::Histogram, None, &mut stats).unwrap();
    let weighted = WeightedKnnIndex::new(reference.view(), &[2, 2], &[0, 1], 2).unwrap();
    assert_eq!(weighted.retrieve_many(q.view(), &[(1, 2)]).unwrap(), expected);
}

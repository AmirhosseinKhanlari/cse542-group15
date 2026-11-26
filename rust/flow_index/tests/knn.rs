//! kNN checks against an independent scalar oracle: direct bin comparisons, a full sort of eligible
//! distances and per-class counting. It shares no code with either arm or the packed kernel.

use flow_index::knn_wire::{Frame, HEADER_SIZE};
use flow_index::{
    contiguous_shards, interleaved_shards, merge_histograms, KnnIndex, Matrix, Method, RetrievalStats, Shard, TopK,
};

fn oracle(reference: &[Vec<i64>], labels: &[i64], queries: &[Vec<i64>], configs: &[(i64, i64)], classes: usize) -> Vec<i64> {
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

/// Scalar `(class, distance)` cells for every query, distance capped at `limit`.
fn oracle_cells(reference: &[Vec<i64>], labels: &[i64], queries: &[Vec<i64>], classes: usize, limit: usize) -> Vec<u64> {
    let width = limit + 1;
    let mut out = vec![0u64; queries.len() * classes * width];
    for (i, q) in queries.iter().enumerate() {
        if q.iter().all(|&v| v < 0) {
            continue;
        }
        for (row, &c) in reference.iter().zip(labels) {
            let d = row.iter().zip(q).filter(|(&x, &v)| v >= 0 && x != v).count();
            if d <= limit {
                out[(i * classes + c as usize) * width + d] += 1;
            }
        }
    }
    out
}

fn matrix(rows: &[Vec<i64>], cols: usize) -> Matrix<i64> {
    let data: Vec<i64> = rows.iter().flatten().copied().collect();
    Matrix::new(rows.len(), cols, data).unwrap()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

#[allow(clippy::too_many_arguments)]
fn assert_methods(
    reference: &[Vec<i64>],
    labels: &[i64],
    queries: &[Vec<i64>],
    configs: &[(i64, i64)],
    classes: usize,
    bins: i64,
    blocks: (usize, usize),
    shards: Option<&[Shard]>,
) {
    let cols = queries.first().or(reference.first()).map_or(1, Vec::len);
    let counts = vec![bins; cols];
    let r = matrix(reference, cols);
    let q = matrix(queries, cols);
    let expected = oracle(reference, labels, queries, configs, classes);
    let mut index = KnnIndex::new(r.view(), &counts, labels, Some(classes as u64), blocks.0, blocks.1, 3).unwrap();
    // Partition also with selection after every 1 or 2 excess candidates (mid-stream boundary drops).
    for (method, extra) in [(Method::Histogram, None), (Method::Partition, None), (Method::Partition, Some(1)), (Method::Partition, Some(2))] {
        index.set_selection_extra(extra);
        let mut stats = RetrievalStats::default();
        let got = index.retrieve_many(q.view(), configs, method, shards, &mut stats).unwrap();
        assert_eq!(got.data, expected, "{method:?} extra {extra:?} configs {configs:?} shards {shards:?}");
        assert_eq!((got.configs, got.queries, got.classes), (configs.len(), queries.len(), classes));
    }
}

#[test]
fn boundary_evictions_and_resets() {
    // k=3: overflow at 4, evictions still at 4, drop to 3, overflow at 3, then a drop to 1.
    let ds = [4, 4, 4, 4, 4, 3, 3, 3, 3, 1, 1, 1, 1, 0];
    let reference: Vec<Vec<i64>> = ds.iter().map(|&d| (0..5).map(|f| (f < d) as i64).collect()).collect();
    let labels: Vec<i64> = (0..ds.len() as i64).map(|i| i % 4).collect();
    let queries = vec![vec![0; 5], vec![99, -1, 1, -1, 0], vec![-1; 5]];
    for stop in 1..=ds.len() {
        assert_methods(&reference[..stop], &labels[..stop], &queries[..1], &[(3, 4)], 4, 4, (2, 2), None);
    }
    let mut rng = Rng(542);
    let mut orders: Vec<Vec<usize>> = vec![(0..ds.len()).collect(), (0..ds.len()).rev().collect()];
    let mut shuffled: Vec<usize> = (0..ds.len()).collect();
    for i in (1..shuffled.len()).rev() {
        shuffled.swap(i, rng.below(i as u64 + 1) as usize);
    }
    orders.push(shuffled);
    for order in orders {
        let r: Vec<Vec<i64>> = order.iter().map(|&i| reference[i].clone()).collect();
        let y: Vec<i64> = order.iter().map(|&i| labels[i]).collect();
        for chunk in [1, 5] {
            assert_methods(&r, &y, &queries, &[(3, 4)], 4, 4, (2, chunk), None);
            assert_methods(&r, &y, &queries, &[(1, -1), (1, 0), (2, 1), (3, 4), (90, 99)], 4, 4, (2, chunk), None);
        }
    }
}

#[test]
fn global_boundary_not_local_vote_sum() {
    let reference = vec![vec![1, 1], vec![1, 1], vec![1, 0], vec![0, 1], vec![0, 1]];
    let labels = [0, 0, 1, 1, 2];
    let queries = vec![vec![0, 0]];
    assert_eq!(oracle(&reference, &labels, &queries, &[(1, 2)], 3), vec![0, 2, 1]);
    let uneven = [Shard::new(0, 2, 1).unwrap(), Shard::new(2, 2, 1).unwrap(), Shard::new(2, 5, 1).unwrap()];
    let reversed: Vec<Shard> = uneven.iter().rev().copied().collect();
    for shards in [&uneven[..], &reversed[..]] {
        assert_methods(&reference, &labels, &queries, &[(1, 2)], 3, 4, (2, 3), Some(shards));
        assert_methods(&reference, &labels, &queries, &[(1, 0), (2, 1), (13, 2)], 3, 4, (2, 3), Some(shards));
    }
}

#[test]
fn tied_records_on_multiple_full_shards() {
    let reference = vec![vec![0]; 21];
    let labels: Vec<i64> = (0..21).map(|i| i % 3).collect();
    let shards = interleaved_shards(21, 4).unwrap();
    for k in [1, 3, 6] {
        assert_methods(&reference, &labels, &reference[..1], &[(k, 0)], 3, 4, (2, 3), Some(&shards));
    }
}

#[test]
fn reduction_of_already_merged_summaries() {
    let d = [4u32, 4, 2, 3, 3, 2, 2, 1, 1, 1, 0, 2, 2, 3, 4, 1];
    let y: Vec<u32> = (0..d.len() as u32).map(|i| i % 5).collect();
    let configs = [(1i64, 4i64), (3, 4), (2, 1)];
    let reference: Vec<Vec<i64>> = d.iter().map(|&x| (0..4).map(|f| (f < x) as i64).collect()).collect();
    let labels: Vec<i64> = y.iter().map(|&c| c as i64).collect();
    let expected = oracle(&reference, &labels, &[vec![0; 4]], &configs, 5);
    let mut nodes = Vec::new();
    for s in contiguous_shards(d.len(), 4).unwrap() {
        let mut leaf = TopK::new(3, 4, 5).unwrap().with_extra(1);
        leaf.update(&d[s.start..s.stop], &y[s.start..s.stop]);
        nodes.push(leaf);
    }
    let (mut a, b, c, mut e) = (nodes[0].clone(), nodes[1].clone(), nodes[2].clone(), nodes[3].clone());
    a.merge(&b).unwrap();
    e.merge(&c).unwrap();
    e.merge(&a).unwrap();
    let got: Vec<i64> = configs.iter().flat_map(|&(k, r)| e.counts(k as u64, r).unwrap()).collect();
    assert_eq!(got, expected);
}

#[test]
fn empty_missing_and_shards() {
    let reference = vec![vec![0, 0]; 3];
    let labels = [0, 2, 1];
    let queries = [vec![-1, -1], vec![9, -1], vec![0, 0]];
    for n in [0, 3] {
        for q in [&queries[..], &queries[..0]] {
            let parts = contiguous_shards(n, 4).unwrap();
            for shards in [None, Some(&parts[..])] {
                assert_methods(&reference[..n], &labels[..n], q, &[(3, 1), (1, -1)], 4, 4, (2, 3), shards);
            }
        }
    }
}

#[test]
fn randomized_against_scalar_oracle() {
    let mut rng = Rng(0x0517_0057);
    for trial in 0..250 {
        let features = 1 + rng.below(40) as usize;
        let rows = rng.below(120) as usize;
        let bins = 1 + rng.below(15) as i64;
        let classes = 1 + rng.below(4) as usize;
        let mut reference: Vec<Vec<i64>> = (0..rows).map(|_| (0..features).map(|_| rng.below(bins as u64) as i64).collect()).collect();
        // Duplicate references and cross-class ties.
        for i in 0..rows / 5 {
            let src = rng.below(rows as u64) as usize;
            reference[i] = reference[src].clone();
        }
        let labels: Vec<i64> = (0..rows).map(|_| rng.below(classes as u64) as i64).collect();
        let nq = rng.below(9) as usize;
        let queries: Vec<Vec<i64>> = (0..nq)
            .map(|_| {
                let base = if rows > 0 && rng.below(2) == 0 { reference[rng.below(rows as u64) as usize].clone() } else { vec![0; features] };
                base.iter()
                    .map(|&x| match rng.below(8) {
                        0 => -1,
                        1 => bins + rng.below(3) as i64, // unseen
                        2 => rng.below(bins as u64) as i64,
                        _ => x,
                    })
                    .collect()
            })
            .collect();
        let n_cfg = 1 + rng.below(4) as usize;
        let configs: Vec<(i64, i64)> = (0..n_cfg)
            .map(|_| {
                let scale = [2, 10, 200][rng.below(3) as usize];
                (1 + rng.below(scale) as i64, rng.below(features as u64 + 4) as i64 - 2)
            })
            .collect();
        let blocks = (1 + rng.below(5) as usize, 1 + rng.below(40) as usize);
        let count = 1 + rng.below(6) as usize;
        let mut layouts = vec![contiguous_shards(rows, count).unwrap(), interleaved_shards(rows, count).unwrap()];
        let mut rev = layouts[1].clone();
        rev.reverse();
        layouts.push(rev);
        let ctx = format!("trial {trial}");
        let _ = ctx;
        assert_methods(&reference, &labels, &queries, &configs, classes, bins, blocks, None);
        for parts in &layouts {
            assert_methods(&reference, &labels, &queries, &configs, classes, bins, blocks, Some(parts));
        }

        // Histogram cells against the scalar oracle, direct and merged from shards.
        if nq > 0 {
            let q = matrix(&queries, features);
            let r = matrix(&reference, features);
            let counts = vec![bins; features];
            let mut index = KnnIndex::new(r.view(), &counts, &labels, Some(classes as u64), blocks.0, blocks.1, 7).unwrap();
            let limit = rng.below(features as u64 + 1) as usize;
            let direct = index.histogram(q.view(), Some(limit as i64)).unwrap();
            assert_eq!(direct.counts, oracle_cells(&reference, &labels, &queries, classes, limit), "{trial}");
            let merged = merge_histograms(index.shard_histograms(q.view(), &layouts[1], Some(limit as i64)).unwrap()).unwrap();
            assert_eq!(merged, direct);
        }
    }
}

#[test]
fn wide_symbols_many_classes_and_u16_accumulator() {
    let reference = vec![vec![0; 257], vec![1; 257], vec![1; 257]];
    let labels = [0, 299, 299];
    let shards = contiguous_shards(3, 2).unwrap();
    assert_methods(&reference, &labels, &reference[..1], &[(1, 0), (2, 257)], 300, 2, (32, 2048), Some(&shards));
    assert_methods(&reference, &labels, &reference[..1], &[(1, 0), (2, 257)], 300, 2, (1, 1), None);
}

#[test]
fn wire_sizes_match_the_python_fixture() {
    // One query, one shard, 300 rows, 57 features, two classes, radius 57, all 116 cells occupied.
    let ds: Vec<usize> = (0..269).map(|i| i % 57).chain(std::iter::repeat_n(57, 31)).collect();
    let reference: Vec<Vec<i64>> = ds.iter().map(|&d| (0..57).map(|f| (f < d) as i64).collect()).collect();
    let mut labels: Vec<i64> = (0..300).map(|i| (i / 57) % 2).collect();
    for (i, y) in labels[269..].iter_mut().enumerate() {
        *y = i as i64 % 2;
    }
    let r = matrix(&reference, 57);
    let q = matrix(&reference[..1], 57);
    let mut index = KnnIndex::new(r.view(), &[2; 57], &labels, None, 32, 2048, 4096).unwrap();
    let whole = [Shard::new(0, 300, 1).unwrap()];
    for (k, top_bytes) in [(1i64, 1 + 1 + 1 + 2 * 2), (270, 2 + 270 + 1 + 2 * 2)] {
        for method in [Method::Histogram, Method::Partition] {
            let mut stats = RetrievalStats::default();
            let votes = index.retrieve_many(q.view(), &[(k, 57)], method, Some(&whole), &mut stats).unwrap();
            let cutoff = if k == 1 { 0 } else { 57 };
            let mut expected = [0i64; 2];
            for (&d, &y) in ds.iter().zip(&labels) {
                if d <= cutoff {
                    expected[y as usize] += 1;
                }
            }
            assert_eq!(votes.data, expected);
            let payload = if method == Method::Histogram { 1 + 2 * 58 * 2 } else { top_bytes };
            assert_eq!(stats.wire_bytes as usize, HEADER_SIZE + payload, "{method:?} k={k}");
            assert_eq!(stats.messages, 1);
        }
    }
}

#[test]
fn grouped_boundary_roundtrip_keeps_only_k_representatives() {
    let k = 200u32;
    let frame = Frame { queries: 1, classes: 2, rows: 10000, k, radius: 5 };
    let state = TopK::from_parts(k, 5, &vec![3; k as usize], &vec![1; k as usize], vec![5000, 4800]).unwrap();
    let packet = frame.pack_top(&[state]).unwrap();
    assert_eq!(packet.len(), HEADER_SIZE + 1 + 1 + 1 + 1 + 2 * 2);
    let other = frame.unpack_top(&packet).unwrap().remove(0);
    assert_eq!(other.len(), k as usize);
    assert_eq!(other.counts(1, 3).unwrap(), vec![5000, 5000]);
    assert_eq!(other.counts(k as u64, 2).unwrap(), vec![0, 0]);
}

#[test]
fn invalid_frames_are_rejected() {
    let frame = Frame { queries: 1, classes: 2, rows: 3, k: 1, radius: 1 };
    let state = TopK::from_parts(1, 1, &[1], &[0], vec![0, 2]).unwrap();
    let packet = frame.pack_top(&[state]).unwrap();
    let mut bad_tag = packet[..HEADER_SIZE].to_vec();
    bad_tag.push(2);
    let mut longer = packet.clone();
    longer.push(b'x');
    for bad in [&packet[..packet.len() - 1], &longer[..], b"bad", &bad_tag[..]] {
        assert!(frame.unpack_top(bad).is_err());
    }
    let hist = Frame { queries: 1, classes: 1, rows: 3, k: 0, radius: 1 };
    let ok = hist.pack_hist(&[1, 2]).unwrap();
    assert_eq!(hist.unpack_hist(&ok).unwrap(), vec![1, 2]);
    assert!(hist.unpack_hist(&ok[..ok.len() - 1]).is_err());
    let too_many = hist.pack_hist(&[3, 3]).unwrap(); // 6 > 3 rows
    assert!(hist.unpack_hist(&too_many).is_err());
}

#[test]
fn rejects_invalid_inputs_and_partitions() {
    let missing = Matrix::new(1, 1, vec![-1i64]).unwrap();
    assert!(KnnIndex::new(missing.view(), &[4], &[0], None, 32, 2048, 4096).is_err());
    let wide = Matrix::new(1, 1, vec![0i64]).unwrap();
    assert!(KnnIndex::new(wide.view(), &[16], &[0], None, 32, 2048, 4096).is_err());
    let r = Matrix::new(2, 1, vec![0i64, 1]).unwrap();
    assert!(KnnIndex::new(r.view(), &[2], &[-1, 0], None, 32, 2048, 4096).is_err());
    assert!(KnnIndex::new(r.view(), &[2], &[0], None, 32, 2048, 4096).is_err());
    assert!(KnnIndex::new(r.view(), &[2], &[0, 2], Some(2), 32, 2048, 4096).is_err());
    let mut index = KnnIndex::new(r.view(), &[2], &[0, 2], None, 32, 2048, 4096).unwrap();
    let ok = Matrix::new(1, 1, vec![1i64]).unwrap();
    let below = Matrix::new(1, 1, vec![-2i64]).unwrap();
    let mut stats = RetrievalStats::default();
    let half = [Shard::new(1, 2, 1).unwrap()];
    let overlap = [Shard::new(0, 2, 1).unwrap(), Shard::new(1, 2, 1).unwrap()];
    let mixed = [Shard::new(0, 2, 2).unwrap(), Shard::new(1, 2, 1).unwrap()];
    for method in [Method::Histogram, Method::Partition] {
        assert!(index.retrieve_many(below.view(), &[(1, 0)], method, None, &mut stats).is_err());
        assert!(index.retrieve_many(ok.view(), &[(0, 0)], method, None, &mut stats).is_err());
        assert!(index.retrieve_many(ok.view(), &[], method, None, &mut stats).is_err());
        for shards in [&half[..], &overlap[..], &mixed[..], &[]] {
            assert!(index.retrieve_many(ok.view(), &[(1, 0)], method, Some(shards), &mut stats).is_err());
        }
    }
    assert!(Shard::new(0, 1, 0).is_err());
    assert!(merge_histograms(Vec::new()).is_err());
}

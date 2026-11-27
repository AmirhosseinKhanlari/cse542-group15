use flow_index::{BitmapKnnIndex, Histogram, KnnIndex, Matrix, Method, RetrievalStats};

#[test]
fn bitmap_cells_votes_and_physical_shards_match_packed() {
    for n in [0usize, 1, 63, 64, 65, 129, 1025] {
        let d = 17;
        let mut data = Vec::new();
        let mut labels = Vec::new();
        for r in 0..n {
            // First eight features share postings, exercising color multiplicity.
            for f in 0..d { data.push(if f < 8 { (r % 3) as i16 } else { ((r * 7 + f) % 3) as i16 }); }
            labels.push((r % 3) as i64);
        }
        let reference = Matrix::new(n, d, data).unwrap();
        let queries = Matrix::new(3, d, [vec![0i16; d], vec![-1; d], vec![9; d]].concat()).unwrap();
        let configs = [(1, -1), (1, 0), (3, 5), (2000, 17), (1, 17)];
        let mut packed = KnnIndex::new(reference.view(), &vec![3; d], &labels, Some(3), 3, 64, 10).unwrap();
        let expected = packed.histogram(queries.view(), None).unwrap();
        let votes = packed.retrieve_many(queries.view(), &configs, Method::Partition, None, &mut RetrievalStats::default()).unwrap();
        let tops = packed.partition_summaries(queries.view(), 2000, d as i64).unwrap();
        for (a, &(k, radius)) in configs.iter().enumerate() {
            for (q, top) in tops.iter().enumerate() {
                let offset = (a * tops.len() + q) * 3;
                assert_eq!(top.counts(k as u64, radius).unwrap(), votes.data[offset..offset + 3]);
            }
        }
        for color in [false, true] {
            let index = BitmapKnnIndex::new(reference.view(), &vec![3; d], &labels, 3, color).unwrap();
            assert_eq!(index.histogram(queries.view(), d).unwrap(), expected, "n={n}, color={color}");
            assert_eq!(index.retrieve_many(queries.view(), &configs).unwrap(), votes);
            let split = n / 3;
            let mut sum = Histogram::empty(3, 3, d, d);
            for (a, b) in [(0, split), (split, split), (split, n)] {
                let shard = BitmapKnnIndex::new(reference.view().slice_rows(a, b), &vec![3; d], &labels[a..b], 3, color).unwrap();
                sum.add(&shard.histogram(queries.view(), d).unwrap()).unwrap();
            }
            assert_eq!(sum, expected);
        }
    }
}

#[test]
fn histogram_overflow_does_not_partially_mutate() {
    let mut lhs = Histogram::empty(1, 1, 1, 1);
    lhs.counts = vec![1, u64::MAX];
    let mut rhs = Histogram::empty(1, 1, 1, 1);
    rhs.counts = vec![1, 1];
    let before = lhs.clone();
    assert!(lhs.add(&rhs).is_err());
    assert_eq!(lhs, before);
    rhs.counts.pop();
    assert!(lhs.add(&rhs).is_err());
    assert_eq!(lhs, before);
}

#[test]
fn bitmap_histogram_matches_independent_scalar_cells() {
    let mut state = 542u64;
    let mut next = || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state };
    for n in 0..80 {
        let d = 9;
        let reference: Vec<i16> = (0..n*d).map(|_| (next() % 3) as i16).collect();
        let labels: Vec<i64> = (0..n).map(|_| (next() % 3) as i64).collect();
        let queries: Vec<i16> = (0..5*d).map(|_| (next() % 7) as i16 - 1).collect();
        let r = Matrix::new(n, d, reference.clone()).unwrap();
        let q = Matrix::new(5, d, queries.clone()).unwrap();
        let mut expected = Histogram::empty(5, 3, d, d);
        for qi in 0..5 {
            let query = &queries[qi*d..(qi+1)*d];
            if query.iter().all(|&x| x == -1) { continue; }
            for row in 0..n {
                let distance = (0..d).filter(|&f| query[f] >= 0 && query[f] != reference[row*d+f]).count();
                expected.counts[(qi*3 + labels[row] as usize)*(d+1) + distance] += 1;
            }
        }
        for color in [false, true] {
            let index = BitmapKnnIndex::new(r.view(), &vec![3; d], &labels, 3, color).unwrap();
            assert_eq!(index.histogram(q.view(), d).unwrap(), expected, "n={n}, color={color}");
        }
    }
}

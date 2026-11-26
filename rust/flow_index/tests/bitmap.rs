//! Bitmap index checks against the exact brute-force oracle (Python `tests/test_bitmap_indexing.py` and
//! `tests/test_optimized_bitmap_indexing.py`).

use flow_index::{ArrayRef, BitmapIndex, BruteForce, InvertedIndex, Matrix, Work};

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

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn matrix(rows: usize, cols: usize, data: Vec<i64>) -> Matrix<i64> {
    Matrix::new(rows, cols, data).unwrap()
}

fn array<'a>(index: &'a BitmapIndex, name: &str) -> (Vec<usize>, ArrayRef<'a>) {
    index.arrays().into_iter().find(|(n, _, _)| *n == name).map(|(_, s, a)| (s, a)).unwrap()
}

fn assert_matches_oracle(reference: &Matrix<i64>, counts: &[i64], queries: &Matrix<i64>, chunks: &[(usize, usize)]) {
    let expected = BruteForce::new(reference.view(), counts).unwrap().score(queries.view()).unwrap();
    let inverted = InvertedIndex::new(reference.view(), counts, false).unwrap();
    let mut expected_work = Work::default();
    inverted.score(queries.view(), Some(&mut expected_work)).unwrap();
    let mut sizes = Vec::new();
    for &(build_chunk, word_chunk) in chunks {
        let index = BitmapIndex::new(reference.view(), counts, build_chunk, word_chunk).unwrap();
        let mut work = Work::default();
        assert_eq!(bits(&index.score(queries.view(), Some(&mut work)).unwrap()), bits(&expected));
        assert_eq!(bits(&index.score(queries.view(), None).unwrap()), bits(&expected));
        assert_eq!(work, expected_work);
        // Padding bits of the final partial word stay zero in every bitmap.
        let rows = reference.rows();
        if !rows.is_multiple_of(64) {
            let padding = !((1u64 << (rows % 64)) - 1);
            for name in ["bitmaps", "missing_bitmaps"] {
                let (shape, a) = array(&index, name);
                let ArrayRef::U64(words) = a else { panic!("u64 bitmaps") };
                for row in words.chunks(shape[1].max(1)) {
                    assert_eq!(row.last().copied().unwrap_or(0) & padding, 0, "{name}");
                }
            }
        }
        sizes.push(flow_index::resident_bytes(&index.arrays()));
    }
    assert!(sizes.windows(2).all(|w| w[0] == w[1]), "configuration changed persistent bytes");
}

#[test]
fn word_boundaries_and_partial_words() {
    let mut rng = Rng(7441);
    let counts = [4i64, 3, 5, 2];
    let queries = matrix(4, 4, vec![0, 1, 2, 0, 3, 2, 1, 1, -1, -1, -1, -1, 99, 0, -1, 1]);
    for rows in [0usize, 1, 63, 64, 65, 127, 128, 129, 255, 256, 257, 320] {
        let mut data: Vec<i64> = (0..rows * 4).map(|i| rng.below(counts[i % 4] as u64) as i64).collect();
        for r in (0..rows).step_by(11) {
            data[r * 4 + 1] = -1;
        }
        for r in (0..rows).step_by(17) {
            data[r * 4 + 3] = -1;
        }
        let reference = matrix(rows, 4, data.clone());
        assert_matches_oracle(&reference, &counts, &queries, &[(1, 1), (13, 2), (4096, 3)]);
        // Complete reference: the bit-plane maximum path.
        let complete: Vec<i64> = data.iter().map(|&v| v.max(0)).collect();
        assert_matches_oracle(&matrix(rows, 4, complete), &counts, &queries, &[(4096, 256)]);
    }
}

#[test]
fn missing_unseen_duplicate_lists() {
    let reference = matrix(
        5,
        6,
        vec![0, 0, 1, 2, -1, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, -1, 0, 0, 0, 1, 2, 2, 1, -1, -1, -1, -1, 1, -1],
    );
    let queries = matrix(4, 6, vec![0, 0, 1, 2, 2, 1, 1, 1, 0, 0, 1, 0, 9, 0, -1, 2, 9, 1, -1, -1, -1, -1, -1, -1]);
    assert_matches_oracle(&reference, &[2, 2, 2, 3, 3, 2], &queries, &[(1, 1), (2, 2), (4096, 256)]);
}

#[test]
fn randomized_adversarial_and_many_features() {
    let mut rng = Rng(991);
    for (rows, features, missing) in [(2, 1, 17), (64, 7, 17), (65, 11, 17), (193, 16, 17), (300, 12, 0), (129, 57, 0), (70, 300, 3)] {
        let counts: Vec<i64> = (0..features).map(|_| 2 + rng.below(5) as i64).collect();
        let mut data: Vec<i64> = (0..rows * features).map(|i| rng.below(counts[i % features] as u64) as i64).collect();
        for v in data.iter_mut() {
            if rng.below(100) < missing {
                *v = -1;
            }
        }
        let max = *counts.iter().max().unwrap();
        let q: Vec<i64> = (0..31 * features).map(|_| rng.below(max as u64 + 4) as i64 - 1).collect();
        assert_matches_oracle(&matrix(rows, features, data), &counts, &matrix(31, features, q), &[(3, 1), (32, 2), (257, 5)]);
    }
    let all_same = matrix(65, 9, vec![0; 65 * 9]);
    let zeros = matrix(4, 9, vec![0; 36]);
    assert_matches_oracle(&all_same, &[2; 9], &zeros, &[(1, 1), (64, 2)]);
    assert_eq!(BitmapIndex::new(all_same.view(), &[2; 9], 4096, 256).unwrap().bitmap_count(), 9);
}

#[test]
fn empty_reference_queries_and_validation() {
    let counts = [2i64, 3];
    let empty = matrix(0, 2, vec![]);
    let queries = matrix(2, 2, vec![0, 1, -1, -1]);
    assert_matches_oracle(&empty, &counts, &queries, &[(1, 1), (4096, 256)]);
    let index = BitmapIndex::new(empty.view(), &counts, 4096, 256).unwrap();
    assert!(index.score(matrix(0, 2, vec![]).view(), None).unwrap().is_empty());
    let all_missing = matrix(65, 2, vec![-1; 130]);
    assert_matches_oracle(&all_missing, &counts, &queries, &[(5, 1)]);
    let one = matrix(1, 2, vec![0, 0]);
    assert!(BitmapIndex::new(one.view(), &counts, 0, 256).is_err());
    assert!(BitmapIndex::new(one.view(), &counts, 4096, 0).is_err());
    let index = BitmapIndex::new(one.view(), &counts, 4096, 256).unwrap();
    assert!(index.score(matrix(1, 1, vec![0]).view(), None).is_err());
    assert!(index.score(matrix(1, 2, vec![-2, 0]).view(), None).is_err());
}

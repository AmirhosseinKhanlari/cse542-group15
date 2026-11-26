//! Self-contained checks of the port (no Python needed). Byte parity with Python itself is checked by
//! `flow-index parity` on fixtures from `experiments/rust_parity.py`.

use flow_index::npy::{self, Npy};
use flow_index::{
    canonical_summary, merge_summaries, refine_partition_direct, refine_partition_word, summarize_partition,
    AnyIndex, ArrayRef, BoundedBruteForce, BoundedInvertedIndex, BruteForce, InvertedIndex, Matrix, MatrixRef,
    Params, PartitionSummary, Strategy, Work, METHODS,
};

const MAX: u32 = u32::MAX;

fn m(rows: &[Vec<i64>]) -> Matrix<i64> {
    Matrix::from_rows(rows.first().map_or(0, Vec::len), rows).unwrap()
}

fn offsets(counts: &[i64]) -> Vec<u32> {
    let mut out = vec![0u32];
    for &c in counts {
        out.push(out.last().unwrap() + c as u32);
    }
    out
}

/// xorshift64*: deterministic, dependency-free.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// (method, arrays, work) of an original arm.
type Original = (&'static str, Vec<(String, Npy)>, Work);

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn owned_arrays(index: &AnyIndex) -> Vec<(String, Npy)> {
    index.arrays().into_iter().map(|(n, s, a)| (n.to_string(), Npy::from_array(&s, a))).collect()
}

#[test]
fn repeated_color_classes_preserve_canonical_order() {
    let reference = m(&[vec![0, 0, 1], vec![1, 1, 0], vec![1, 1, 0]]);
    let layout = offsets(&[2, 2, 2]);
    for strategy in [Strategy::Direct, Strategy::Word] {
        let s = summarize_partition(reference.view(), &layout, strategy).unwrap();
        assert_eq!(s.token_class, vec![0, 1, 0, 1, 1, 0]);
        assert_eq!(s.token_count, vec![1, 2, 1, 2, 2, 1]);
    }
    let color = InvertedIndex::new(reference.view(), &[2, 2, 2], true).unwrap();
    let map = color.arrays().into_iter().find(|(n, _, _)| *n == "token_to_color").unwrap().2;
    assert_eq!(Npy::from_array(&[6], map).bytes, Npy::from_array(&[6], ArrayRef::U32(&[0, 1, 0, 1, 1, 0])).bytes);
}

#[test]
fn canonical_summary_uses_first_nonempty_token() {
    let s = canonical_summary(&[5, 7, 5, 7, 9], &[1, 1, 1, 0, 1]).unwrap();
    assert_eq!(s.token_class, vec![0, 1, 0, MAX, 2]);
}

#[test]
fn rejections_match_python() {
    let bad: Vec<(Vec<Vec<i64>>, Vec<i64>)> = vec![
        (vec![vec![2]], vec![2]),
        (vec![vec![-2]], vec![3]),
        (vec![vec![0, 1]], vec![2]),
        (vec![vec![0]], vec![0]),
        (vec![vec![0]], vec![70000]),
        (vec![vec![0]], vec![]),
    ];
    for (rows, counts) in &bad {
        let r = m(rows);
        for method in METHODS {
            assert!(AnyIndex::build(method, r.view(), counts, Params::default()).is_err(), "{method} {rows:?} {counts:?}");
        }
    }
    let one = m(&[vec![0]]);
    assert!(BoundedBruteForce::new(one.view(), &[2], 32, 0, 4096).is_err());
    assert!(BoundedBruteForce::new(one.view(), &[2], 0, 2048, 4096).is_err());
    assert!(BoundedBruteForce::new(one.view(), &[2], 32, 2048, 0).is_err());
    assert!(BoundedInvertedIndex::new(one.view(), &[2], true, 0, Strategy::Word).is_err());
    assert!(Strategy::parse("invalid").is_err());
    for word_bits in [0, 65] {
        assert!(refine_partition_word(one.view(), &[0, 2], word_bits).is_err());
    }
    let mut brute = BoundedBruteForce::new(one.view(), &[2], 32, 2048, 4096).unwrap();
    assert!(brute.score(m(&[vec![1, 2]]).view()).is_err());
    assert!(brute.score(m(&[vec![-2]]).view()).is_err());
    assert!(brute.score(m(&[vec![1]]).view()).is_ok());
}

#[test]
fn merge_rejects_overflow_and_mismatched_vocabularies() {
    let left = PartitionSummary { token_class: vec![0], token_count: vec![MAX] };
    let right = PartitionSummary { token_class: vec![0], token_count: vec![1] };
    assert!(merge_summaries(&left, &right).is_err());
    let wide = PartitionSummary { token_class: vec![0, 0], token_count: vec![1, 1] };
    assert!(merge_summaries(&right, &wide).is_err());
}

#[test]
fn missing_denominator_and_unseen_query_values() {
    let reference = m(&[vec![0, -1, 0], vec![0, 1, 1], vec![-1, -1, -1], vec![-1, 0, -1]]);
    let queries = m(&[vec![0, 1, 2], vec![-1, 0, -1], vec![-1, 1, -1], vec![2, -1, -1], vec![-1, -1, -1], vec![91000, -1, -1]]);
    // Hand-computed maximum agreement over references sharing a valid feature.
    let expected = [2.0 / 3.0, 1.0, 1.0, 0.0, f64::NAN, 0.0];
    for method in METHODS {
        let mut index = AnyIndex::build(method, reference.view(), &[3, 2, 3], Params::default()).unwrap();
        let got = index.score(queries.view(), None).unwrap();
        assert_eq!(bits(&got), bits(&expected), "{method}");
    }
}

/// Random references with duplicated columns (shared color classes), missing cells, empty and unseen tokens.
fn random_case(rng: &mut Rng) -> (Matrix<i16>, Vec<i64>, Matrix<i64>) {
    let features = 1 + rng.below(12) as usize;
    let rows = rng.below(150) as usize;
    let counts: Vec<i64> = (0..features)
        .map(|_| {
            let width = if rng.below(4) == 0 { 40 } else { 8 };
            1 + rng.below(width) as i64
        })
        .collect();
    let missing_rate = [0, 0, 5, 20][rng.below(4) as usize];
    let mut data = vec![0i16; rows * features];
    for r in 0..rows {
        for f in 0..features {
            let skewed = rng.below(counts[f] as u64).min(rng.below(counts[f] as u64));
            data[r * features + f] = if rng.below(100) < missing_rate { -1 } else { skewed as i16 };
        }
    }
    if features > 3 && counts[1] == counts[3] {
        for r in 0..rows {
            data[r * features + 3] = data[r * features + 1];
        }
    }
    let nq = rng.below(40) as usize;
    let mut q = vec![0i64; nq * features];
    for i in 0..nq {
        for f in 0..features {
            q[i * features + f] = match rng.below(10) {
                0 => -1,
                1 => counts[f] + rng.below(3) as i64, // unseen
                _ if rows > 0 && rng.below(2) == 0 => data[(rng.below(rows as u64) as usize) * features + f] as i64,
                _ => rng.below(counts[f] as u64) as i64,
            };
        }
    }
    (Matrix::new(rows, features, data).unwrap(), counts, Matrix::new(nq, features, q).unwrap())
}

#[test]
fn randomized_cross_check_of_all_arms_and_strategies() {
    let mut rng = Rng(0x05ee_d542);
    for trial in 0..400 {
        let (reference, counts, queries) = random_case(&mut rng);
        let layout = offsets(&counts);
        let ctx = format!("trial {trial}: {}x{} counts {counts:?}", reference.rows(), reference.cols());

        // Refinement: direct == word at every width == the original dictionary grouping; merge == sequential.
        let direct = refine_partition_direct(reference.view(), &layout).unwrap();
        for word_bits in [1, 7, 63, 64] {
            assert_eq!(refine_partition_word(reference.view(), &layout, word_bits).unwrap(), direct, "{ctx} bits {word_bits}");
        }
        let color = InvertedIndex::new(reference.view(), &counts, true).unwrap();
        let map = color.arrays().into_iter().find(|(n, _, _)| *n == "token_to_color").unwrap().2;
        assert_eq!(map.to_le_bytes(), ArrayRef::U32(&direct.token_class).to_le_bytes(), "{ctx}");
        let cut = rng.below(reference.rows() as u64 + 1) as usize;
        let v = reference.view();
        let merged = merge_summaries(
            &refine_partition_word(v.slice_rows(0, cut), &layout, 64).unwrap(),
            &refine_partition_direct(v.slice_rows(cut, v.rows()), &layout).unwrap(),
        )
        .unwrap();
        assert_eq!(merged, direct, "{ctx} cut {cut}");

        // Indexes: every exact arm gives bit-identical scores; bounded layouts equal their originals.
        let mut reference_scores = None;
        let mut originals: Vec<Original> = Vec::new();
        for method in METHODS {
            let params = Params {
                query_block: Some(1 + rng.below(40) as usize),
                ref_chunk: Some(1 + rng.below(300) as usize),
                build_chunk: Some(1 + rng.below(300) as usize),
                query_word_chunk: Some(1 + rng.below(9) as usize),
            };
            let mut index = AnyIndex::build(method, reference.view(), &counts, params).unwrap();
            let mut work = Work::default();
            let scores = index.score(queries.view(), Some(&mut work)).unwrap();
            // Batching does not change scores (the harness scores 200-row windows and single rows).
            let mut windowed = Vec::new();
            for start in (0..queries.rows()).step_by(7) {
                windowed.extend(index.score(queries.view().slice_rows(start, start + 7), None).unwrap());
            }
            assert_eq!(bits(&windowed), bits(&scores), "{ctx} {method} windows");
            match &reference_scores {
                None => reference_scores = Some(bits(&scores)),
                Some(expected) => assert_eq!(&bits(&scores), expected, "{ctx} {method}"),
            }
            let original = match method {
                "bounded" => Some("brute"),
                "bounded-inverted" => Some("inverted"),
                "bounded-color-word" | "bounded-color-direct" => Some("color"),
                _ => None,
            };
            let arrays = owned_arrays(&index);
            if method == "bitmap-opt" {
                // Python `test_bitmap_indexing`: the conventional inverted index's traversal counters.
                let (_, _, want_work) = originals.iter().find(|(n, _, _)| *n == "inverted").unwrap();
                assert_eq!(&work, want_work, "{ctx} bitmap work");
            }
            match original {
                None => originals.push((method, arrays, work)),
                Some(name) => {
                    let (_, want, want_work) = originals.iter().find(|(n, _, _)| *n == name).unwrap();
                    assert_eq!(&arrays, want, "{ctx} {method} arrays");
                    if index.counts_work() {
                        assert_eq!(&work, want_work, "{ctx} {method} work");
                    }
                }
            }
        }
    }
}

#[test]
fn bounded_scratch_ignores_reference_rows() {
    let mut rng = Rng(78);
    let make = |rows: usize, rng: &mut Rng| {
        let data: Vec<i16> = (0..rows * 9).map(|_| rng.below(4) as i16).collect();
        Matrix::new(rows, 9, data).unwrap()
    };
    let (small, large) = (make(64, &mut rng), make(4096, &mut rng));
    for (colors, strategy) in [(false, Strategy::Word), (true, Strategy::Word), (true, Strategy::Direct)] {
        let a = BoundedInvertedIndex::new(small.view(), &[4; 9], colors, 37, strategy).unwrap();
        let b = BoundedInvertedIndex::new(large.view(), &[4; 9], colors, 37, strategy).unwrap();
        assert_eq!(a.scratch_bytes(), b.scratch_bytes());
        assert!(a.scratch_bytes() > 0);
    }
    let queries = Matrix::new(3, 9, vec![1i64; 27]).unwrap();
    let mut s = BoundedBruteForce::new(small.view(), &[4; 9], 32, 512, 1024).unwrap();
    let mut l = BoundedBruteForce::new(large.view(), &[4; 9], 32, 512, 1024).unwrap();
    assert_eq!(s.scratch_bytes(), 0);
    s.score(queries.view()).unwrap();
    l.score(queries.view()).unwrap();
    assert!(s.scratch_bytes() <= l.scratch_bytes() && l.scratch_bytes() == 32 * 512 + 32 * 8);
}

#[test]
fn packed_layout_matches_between_original_and_bounded() {
    let mut rng = Rng(790);
    let data: Vec<i16> = (0..2053 * 57).map(|_| rng.below(10) as i16).collect();
    let reference = Matrix::new(2053, 57, data).unwrap();
    let original = BruteForce::new(reference.view(), &[10; 57]).unwrap();
    let bounded = BoundedBruteForce::new(reference.view(), &[10; 57], 3, 7, 5).unwrap();
    assert!(original.packed() && bounded.packed());
    let shapes: Vec<_> = original.arrays().into_iter().map(|(n, s, _)| (n, s)).collect();
    assert_eq!(shapes, vec![("bin_counts", vec![57]), ("packed", vec![4, 2053])]);
    assert_eq!(
        original.arrays().iter().map(|(_, _, a)| a.to_le_bytes()).collect::<Vec<_>>(),
        bounded.arrays().iter().map(|(_, _, a)| a.to_le_bytes()).collect::<Vec<_>>()
    );
}

#[test]
fn npy_round_trip_and_fortran_order() {
    let values = [3u32, 1, 4, 1, 5, 9];
    let npy = Npy::from_array(&[2, 3], ArrayRef::U32(&values));
    assert_eq!(npy::parse(&npy::to_bytes(&npy)).unwrap(), npy);
    assert_eq!(npy::to_bytes(&npy).len() % 64, 24); // header padded to 64 bytes, then 24 data bytes
    let scalar = Npy::from_array(&[], ArrayRef::U32(&[7]));
    assert_eq!(npy::parse(&npy::to_bytes(&scalar)).unwrap().shape, Vec::<usize>::new());
    // Fortran-order 2x3 int16 [[1,2,3],[4,5,6]] stored column-major.
    let mut raw = npy::to_bytes(&Npy::from_array(&[2, 3], ArrayRef::I16(&[1, 4, 2, 5, 3, 6])));
    let header_len = u16::from_le_bytes([raw[8], raw[9]]) as usize;
    let header = std::str::from_utf8(&raw[10..10 + header_len]).unwrap().replace("False", "True ");
    raw[10..10 + header_len].copy_from_slice(header.as_bytes());
    let parsed = npy::parse(&raw).unwrap();
    assert_eq!(parsed.to_i64().unwrap(), vec![1, 2, 3, 4, 5, 6]);
    assert!(Npy::from_array(&[2], ArrayRef::F64(&[1.0, 2.0])).to_matrix().is_err());
    let _: MatrixRef<'_, i64> = MatrixRef::new(0, 5, &[]).unwrap();
}

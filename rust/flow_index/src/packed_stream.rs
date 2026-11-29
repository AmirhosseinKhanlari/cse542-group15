//! Bounded-memory builder and heap loader for the existing 4-bit packed-row kNN representation.
//!
//! The on-disk payload remains `words x rows`, exactly as `BoundedBruteForce` stores it. Construction
//! reads the row-major staged `.npy` in fixed chunks, writing each packed word plane to a temporary file
//! before assembling the final index. The decoded reference matrix is never retained.

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::error::{err, Error, Result};
use crate::knn::KnnIndex;
use crate::matrix::MatrixRef;
use crate::stream::{Dtype, NpyRows};
use crate::{brute::words_for, validate};

const MAGIC: &[u8; 8] = b"EAPACK01";
const VERSION: u32 = 1;
const HEADER_BYTES: u64 = 32;

#[derive(Debug, Default, Clone)]
pub struct BuildReport {
    pub rows: usize,
    pub features: usize,
    pub chunks: usize,
    pub chunk_rows: usize,
    pub build_ns: u128,
    pub index_bytes: u64,
    pub temporary_bytes_peak: u64,
    pub temporary_disk_peak_bytes: u64,
}

#[derive(Debug)]
pub struct PackedFile {
    pub rows: usize,
    pub classes: usize,
    pub counts: Vec<u32>,
    pub labels: Vec<u8>,
    pub data: Vec<u64>,
    pub file_bytes: u64,
}

fn unique_temp(out: &Path, suffix: &str) -> PathBuf {
    PathBuf::from(format!(
        "{}.{}.{}.tmp",
        out.display(),
        std::process::id(),
        suffix
    ))
}

#[derive(Default)]
struct TempFiles(Vec<PathBuf>);

impl TempFiles {
    fn create(&mut self, path: &Path) -> Result<File> {
        let file = OpenOptions::new().write(true).create_new(true).open(path)?;
        self.0.push(path.to_path_buf());
        Ok(file)
    }
}

impl Drop for TempFiles {
    fn drop(&mut self) {
        for path in &self.0 {
            let _ = fs::remove_file(path);
        }
    }
}

fn write_u64s(w: &mut impl Write, words: &[u64]) -> Result<()> {
    if cfg!(target_endian = "little") {
        let bytes = unsafe {
            std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), std::mem::size_of_val(words))
        };
        w.write_all(bytes)?;
    } else {
        for &word in words {
            w.write_all(&word.to_le_bytes())?;
        }
    }
    Ok(())
}

/// Stream and pack the complete, at-most-15-bin reference. Labels are row-aligned metadata and are
/// stored separately from the packed feature words. The E-A1 workload uses a single label class.
pub fn build(
    reference: &Path,
    counts_i64: &[i64],
    labels_path: Option<&Path>,
    classes: usize,
    chunk_rows: usize,
    out: &Path,
) -> Result<BuildReport> {
    if chunk_rows == 0 {
        return err("chunk_rows must be positive");
    }
    if classes == 0 || classes > 256 {
        return err("packed streaming index supports 1..=256 classes");
    }
    let counts = validate::bin_counts(counts_i64)?;
    if counts.iter().any(|&count| count > 15) {
        return err("4-bit packed rows require at most 15 bins per feature");
    }
    if out.exists() {
        return err(format!(
            "refusing to overwrite existing index {}",
            out.display()
        ));
    }
    if let Some(parent) = out.parent() {
        fs::create_dir_all(parent)?;
    }

    let started = Instant::now();
    let mut rows = NpyRows::open(reference)?;
    if rows.dtype != Dtype::I8 || rows.cols != counts.len() {
        return err("packed streaming requires an int8 reference matrix matching the bin counts");
    }
    let nrows = rows.rows;
    if nrows
        .checked_mul(counts.len())
        .is_none_or(|n| n >= u32::MAX as usize)
    {
        return err("reference is too large for the packed kNN index");
    }
    let mut label_reader = labels_path.map(NpyRows::open).transpose()?;
    if let Some(y) = &label_reader {
        if y.dtype != Dtype::I64 || y.cols != 1 || y.rows != nrows {
            return err("labels must be a row-aligned int64 vector");
        }
    }

    let words = words_for(counts.len());
    let word_paths: Vec<PathBuf> = (0..words)
        .map(|w| unique_temp(out, &format!("word{w}")))
        .collect();
    let labels_tmp = unique_temp(out, "labels");
    let final_tmp = unique_temp(out, "index");
    let mut temporary_files = TempFiles::default();
    let mut word_writers = Vec::with_capacity(words);
    for path in &word_paths {
        word_writers.push(BufWriter::new(temporary_files.create(path)?));
    }
    let mut labels_writer = BufWriter::new(temporary_files.create(&labels_tmp)?);
    let (mut reference_chunk, mut labels_chunk) = (Vec::new(), Vec::new());
    let mut packed = vec![
        0u64;
        words
            .checked_mul(chunk_rows)
            .ok_or_else(|| Error("packed chunk overflow".into()))?
    ];
    let (mut at, mut chunks, mut temporary_peak) = (0usize, 0usize, 0u64);
    while rows.remaining() > 0 {
        let n = rows.next_i8(chunk_rows, &mut reference_chunk)?;
        let view = MatrixRef::new(n, counts.len(), &reference_chunk)?;
        if !validate::reference(view, &counts, "reference bin out of range")? {
            return err("4-bit packed kNN requires a complete reference (no missing cells)");
        }
        if let Some(y) = &mut label_reader {
            let read = y.next_i64(chunk_rows, &mut labels_chunk)?;
            if read != n
                || labels_chunk
                    .iter()
                    .any(|&label| label < 0 || label >= classes as i64)
            {
                return err("label outside 0..classes or label row count mismatch");
            }
        } else {
            labels_chunk.clear();
            labels_chunk.resize(n, 0);
        }
        for (row_id, row) in reference_chunk.chunks_exact(counts.len()).enumerate() {
            for (word_id, (features, bins)) in row.chunks(16).zip(counts.chunks(16)).enumerate() {
                let mut word = 0u64;
                for (offset, (&value, &count)) in features.iter().zip(bins).enumerate() {
                    if value < 0 || value as u32 >= count {
                        return err("reference bin outside 0..bin_count");
                    }
                    word |= (value as u64) << (offset * 4);
                }
                packed[word_id * chunk_rows + row_id] = word;
            }
        }
        for word_id in 0..words {
            write_u64s(
                &mut word_writers[word_id],
                &packed[word_id * chunk_rows..word_id * chunk_rows + n],
            )?;
        }
        for &label in &labels_chunk {
            labels_writer.write_all(&[label as u8])?;
        }
        at += n;
        chunks += 1;
        temporary_peak = temporary_peak.max(
            (reference_chunk.capacity() * 1 + labels_chunk.capacity() * 8 + packed.capacity() * 8)
                as u64,
        );
    }
    if at != nrows {
        return err("streamed row count changed while building packed index");
    }
    for w in &mut word_writers {
        w.flush()?;
    }
    labels_writer.flush()?;
    drop(word_writers);
    drop(labels_writer);

    let mut output = BufWriter::new(temporary_files.create(&final_tmp)?);
    output.write_all(MAGIC)?;
    output.write_all(&VERSION.to_le_bytes())?;
    output.write_all(&(nrows as u64).to_le_bytes())?;
    output.write_all(&(counts.len() as u32).to_le_bytes())?;
    output.write_all(&(words as u32).to_le_bytes())?;
    output.write_all(&(classes as u32).to_le_bytes())?;
    for &count in &counts {
        output.write_all(&count.to_le_bytes())?;
    }
    std::io::copy(&mut File::open(&labels_tmp)?, &mut output)?;
    for path in &word_paths {
        std::io::copy(&mut File::open(path)?, &mut output)?;
    }
    output.flush()?;
    drop(output);
    let file_bytes = fs::metadata(&final_tmp)?.len();
    let temporary_disk_peak_bytes = file_bytes
        + fs::metadata(&labels_tmp)?.len()
        + word_paths
            .iter()
            .map(|path| fs::metadata(path).map(|m| m.len()))
            .collect::<std::io::Result<Vec<_>>>()?
            .iter()
            .sum::<u64>();
    fs::rename(&final_tmp, out)?;
    for path in word_paths.iter().chain(std::iter::once(&labels_tmp)) {
        fs::remove_file(path)?;
    }
    Ok(BuildReport {
        rows: nrows,
        features: counts.len(),
        chunks,
        chunk_rows,
        build_ns: started.elapsed().as_nanos(),
        index_bytes: file_bytes,
        temporary_bytes_peak: temporary_peak,
        temporary_disk_peak_bytes,
    })
}

pub fn open(path: &Path) -> Result<PackedFile> {
    let mut file = File::open(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    let file_bytes = file.metadata()?.len();
    let mut header = [0u8; HEADER_BYTES as usize];
    file.read_exact(&mut header)?;
    if &header[..8] != MAGIC || u32::from_le_bytes(header[8..12].try_into().unwrap()) != VERSION {
        return err("bad E-A1 packed index header/version");
    }
    let rows = u64::from_le_bytes(header[12..20].try_into().unwrap()) as usize;
    let features = u32::from_le_bytes(header[20..24].try_into().unwrap()) as usize;
    let words = u32::from_le_bytes(header[24..28].try_into().unwrap()) as usize;
    let classes = u32::from_le_bytes(header[28..32].try_into().unwrap()) as usize;
    if features == 0 || words != words_for(features) || classes == 0 || classes > 256 {
        return err("invalid E-A1 packed index dimensions");
    }
    let expected = HEADER_BYTES
        .checked_add(
            (features as u64)
                .checked_mul(4)
                .ok_or_else(|| Error("packed index size overflow".into()))?,
        )
        .and_then(|x| x.checked_add(rows as u64))
        .and_then(|x| x.checked_add((words as u64).checked_mul(rows as u64)?.checked_mul(8)?))
        .ok_or_else(|| Error("packed index size overflow".into()))?;
    if expected != file_bytes {
        return err("packed index file size does not match its header");
    }
    let mut counts = vec![0u32; features];
    for count in &mut counts {
        let mut b = [0u8; 4];
        file.read_exact(&mut b)?;
        *count = u32::from_le_bytes(b);
    }
    if counts.iter().any(|&count| count == 0 || count > 15) {
        return err("invalid bin counts in E-A1 packed index");
    }
    let mut labels = vec![0u8; rows];
    file.read_exact(&mut labels)?;
    if labels.iter().any(|&label| label as usize >= classes) {
        return err("invalid labels in E-A1 packed index");
    }
    let len = words
        .checked_mul(rows)
        .ok_or_else(|| Error("packed index allocation overflow".into()))?;
    let mut data = vec![0u64; len];
    let bytes = unsafe {
        std::slice::from_raw_parts_mut(
            data.as_mut_ptr().cast::<u8>(),
            std::mem::size_of_val(data.as_slice()),
        )
    };
    file.read_exact(bytes)?;
    if cfg!(target_endian = "big") {
        for word in &mut data {
            *word = u64::from_le(*word);
        }
    }
    Ok(PackedFile {
        rows,
        classes,
        counts,
        labels,
        data,
        file_bytes,
    })
}

impl PackedFile {
    pub fn into_index(self, query_block: usize, ref_chunk: usize) -> Result<KnnIndex> {
        KnnIndex::from_packed_parts(
            self.counts,
            self.rows,
            self.data,
            self.labels,
            self.classes,
            query_block,
            ref_chunk,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("e-a1-packed-{}-{tag}.idx", std::process::id()))
    }

    fn write_i8_matrix(path: &Path, rows: usize, cols: usize, values: &[i8]) {
        assert_eq!(values.len(), rows * cols);
        let mut header =
            format!("{{'descr': '|i1', 'fortran_order': False, 'shape': ({rows}, {cols}), }}");
        while (10 + header.len() + 1) % 16 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut file = File::create(path).unwrap();
        file.write_all(b"\x93NUMPY\x01\x00").unwrap();
        file.write_all(&(header.len() as u16).to_le_bytes())
            .unwrap();
        file.write_all(header.as_bytes()).unwrap();
        file.write_all(unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len())
        })
        .unwrap();
    }

    #[test]
    fn empty_tiny_and_partial_multichunk_round_trip() {
        let reference = temp_path("reference");
        let counts_path = temp_path("counts");
        let labels_path = temp_path("labels");
        let out = temp_path("index");
        let _ = fs::remove_file(&out);
        let values = vec![
            0i8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5,
            4, 3, 2, 1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 0,
        ];
        write_i8_matrix(&reference, 3, 15, &values);
        let counts: Vec<i64> = vec![15; 15];
        crate::npy::write(
            &counts_path,
            &crate::npy::Npy::from_array(&[15], crate::ArrayRef::I64(&counts)),
        )
        .unwrap();
        let labels = vec![0i64, 0, 0];
        crate::npy::write(
            &labels_path,
            &crate::npy::Npy::from_array(&[3], crate::ArrayRef::I64(&labels)),
        )
        .unwrap();
        let rep = build(&reference, &counts, Some(&labels_path), 1, 2, &out).unwrap();
        assert_eq!((rep.rows, rep.features, rep.chunks), (3, 15, 2));
        let first = fs::read(&out).unwrap();
        let second_path = temp_path("index2");
        let second = build(&reference, &counts, Some(&labels_path), 1, 2, &second_path).unwrap();
        assert_eq!(second.index_bytes, rep.index_bytes);
        assert_eq!(first, fs::read(&second_path).unwrap());
        let loaded = open(&out).unwrap();
        assert_eq!(loaded.rows, 3);
        assert_eq!(loaded.labels, [0, 0, 0]);
        assert_eq!(loaded.data.len(), words_for(15) * 3);
        for p in [&reference, &counts_path, &labels_path, &out, &second_path] {
            let _ = fs::remove_file(p);
        }
    }

    #[test]
    fn streamed_packed_matches_in_memory_and_bitmap_oracles() {
        let reference_path = temp_path("parity-reference");
        let labels_path = temp_path("parity-labels");
        let out = temp_path("parity-index");
        let _ = fs::remove_file(&out);
        let reference = vec![0i8, 1, 2, 1, 1, 0, 2, 2, 1, 0, 0, 2];
        write_i8_matrix(&reference_path, 4, 3, &reference);
        let labels = vec![0i64, 1, 1, 0];
        crate::npy::write(
            &labels_path,
            &crate::npy::Npy::from_array(&[4], crate::ArrayRef::I64(&labels)),
        )
        .unwrap();
        let counts = [3i64, 3, 3];
        build(&reference_path, &counts, Some(&labels_path), 2, 3, &out).unwrap();
        let mut streamed = open(&out).unwrap().into_index(2, 2).unwrap();
        let mut ordinary = crate::knn::KnnIndex::new(
            MatrixRef::new(4, 3, &reference).unwrap(),
            &counts,
            &labels,
            Some(2),
            2,
            2,
            2,
        )
        .unwrap();
        let bitmap = crate::bitmap_knn::BitmapKnnIndex::new(
            MatrixRef::new(4, 3, &reference).unwrap(),
            &counts,
            &labels,
            2,
            false,
        )
        .unwrap();
        let queries = vec![0i8, 1, 2, -1, 1, 2, 3, 2, -1, 2, 0, 1, 1, 1, 1];
        let q = MatrixRef::new(5, 3, &queries).unwrap();
        let configs = [(1, 0), (2, 1), (3, 3), (10, 2)];
        let expected = ordinary
            .retrieve_many(
                q,
                &configs,
                crate::knn::Method::Histogram,
                None,
                &mut crate::knn::RetrievalStats::default(),
            )
            .unwrap();
        let got = streamed
            .retrieve_many(
                q,
                &configs,
                crate::knn::Method::Histogram,
                None,
                &mut crate::knn::RetrievalStats::default(),
            )
            .unwrap();
        assert_eq!(got, expected);
        assert_eq!(bitmap.retrieve_many_kstop(q, &configs).unwrap(), expected);
        let expected_cells = ordinary.histogram(q, Some(3)).unwrap();
        let streamed_cells = streamed.histogram(q, Some(3)).unwrap();
        assert_eq!(streamed_cells.counts, expected_cells.counts);
        let bitmap_cells = bitmap.histogram_kstop(q, &configs, None).unwrap();
        for qi in 0..q.rows() {
            let mut required = 0usize;
            for &(k, radius) in &configs {
                let mut cumulative = 0u64;
                let mut cutoff = radius.min(3).max(0) as usize;
                for d in 0..=cutoff {
                    cumulative += expected_cells.counts[qi * 2 * 4 + d]
                        + expected_cells.counts[qi * 2 * 4 + 4 + d];
                    if cumulative >= k as u64 {
                        cutoff = d;
                        break;
                    }
                }
                required = required.max(cutoff);
            }
            for d in 0..=required {
                assert_eq!(
                    streamed_cells.counts[qi * 2 * 4 + d],
                    bitmap_cells.counts[qi * 2 * 4 + d]
                );
                assert_eq!(
                    streamed_cells.counts[qi * 2 * 4 + 4 + d],
                    bitmap_cells.counts[qi * 2 * 4 + 4 + d]
                );
            }
        }
        for p in [&reference_path, &labels_path, &out] {
            let _ = fs::remove_file(p);
        }
    }

    #[test]
    fn empty_reference_round_trips_with_zero_votes() {
        let reference_path = temp_path("empty-reference");
        let labels_path = temp_path("empty-labels");
        let out = temp_path("empty-index");
        let _ = fs::remove_file(&out);
        write_i8_matrix(&reference_path, 0, 3, &[]);
        let labels: [i64; 0] = [];
        crate::npy::write(
            &labels_path,
            &crate::npy::Npy::from_array(&[0], crate::ArrayRef::I64(&labels)),
        )
        .unwrap();
        build(&reference_path, &[2, 2, 2], Some(&labels_path), 1, 2, &out).unwrap();
        let mut index = open(&out).unwrap().into_index(2, 2).unwrap();
        let queries = [0i8, -1, 2];
        let votes = index
            .retrieve_many(
                MatrixRef::new(1, 3, &queries).unwrap(),
                &[(1, 0)],
                crate::knn::Method::Histogram,
                None,
                &mut crate::knn::RetrievalStats::default(),
            )
            .unwrap();
        assert_eq!(votes.data, [0]);
        for p in [&reference_path, &labels_path, &out] {
            let _ = fs::remove_file(p);
        }
    }

    #[test]
    fn rejects_missing_or_out_of_domain_reference_and_invalid_chunk() {
        let reference = temp_path("bad-reference");
        let out = temp_path("bad-index");
        let _ = fs::remove_file(&out);
        let values = vec![0i8, -1, 3];
        write_i8_matrix(&reference, 1, 3, &values);
        assert!(build(&reference, &[2, 2, 2], None, 1, 1, &out).is_err());
        assert!(build(&reference, &[2, 2, 2], None, 1, 0, &out).is_err());
        write_i8_matrix(&reference, 1, 3, &[0, 2, 0]);
        assert!(build(&reference, &[2, 2, 2], None, 1, 1, &out).is_err());
        let _ = fs::remove_file(reference);
    }
}

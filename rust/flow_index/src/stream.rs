//! Bounded-memory streaming reader for C-order `.npy` arrays: reads row chunks into a caller-owned buffer
//! with plain `read()` (no memory map, no whole-array copy), so peak memory is one chunk, not the input.
//! Supports `|i1` / `<i2` matrices (reference bins) and `<i8` vectors (labels).

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use crate::error::{err, Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    I8,
    I16,
    I64,
}

impl Dtype {
    pub fn itemsize(self) -> usize {
        match self {
            Dtype::I8 => 1,
            Dtype::I16 => 2,
            Dtype::I64 => 8,
        }
    }
}

pub struct NpyRows {
    reader: BufReader<File>,
    pub rows: usize,
    pub cols: usize,
    pub dtype: Dtype,
    next: usize,
    raw: Vec<u8>,
}

fn header_field<'a>(header: &'a str, key: &str) -> Result<&'a str> {
    let at = header.find(&format!("'{key}'")).ok_or_else(|| Error(format!("npy header lacks {key}")))?;
    let rest = &header[at + key.len() + 2..];
    let colon = rest.find(':').ok_or_else(|| Error("bad npy header".into()))?;
    Ok(rest[colon + 1..].trim_start())
}

impl NpyRows {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        let mut reader = BufReader::with_capacity(1 << 16, file);
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        if &magic[..6] != b"\x93NUMPY" {
            return err("not an npy file");
        }
        let len = if magic[6] == 1 {
            let mut b = [0u8; 2];
            reader.read_exact(&mut b)?;
            u16::from_le_bytes(b) as usize
        } else {
            let mut b = [0u8; 4];
            reader.read_exact(&mut b)?;
            u32::from_le_bytes(b) as usize
        };
        let mut h = vec![0u8; len];
        reader.read_exact(&mut h)?;
        let header = String::from_utf8_lossy(&h).to_string();
        let descr = header_field(&header, "descr")?;
        let dtype = if descr.starts_with("'|i1'") || descr.starts_with("'i1'") {
            Dtype::I8
        } else if descr.starts_with("'<i2'") {
            Dtype::I16
        } else if descr.starts_with("'<i8'") {
            Dtype::I64
        } else {
            return err(format!("unsupported npy dtype {}", &descr[..descr.len().min(8)]));
        };
        if header_field(&header, "fortran_order")?.starts_with("True") {
            return err("Fortran-order npy is not supported for streaming");
        }
        let shape = header_field(&header, "shape")?;
        let inner = &shape[shape.find('(').ok_or_else(|| Error("bad shape".into()))? + 1
            ..shape.find(')').ok_or_else(|| Error("bad shape".into()))?];
        let dims: Vec<usize> = inner.split(',').map(str::trim).filter(|s| !s.is_empty())
            .map(|s| s.parse().map_err(|_| Error(format!("bad shape {s}")))).collect::<Result<_>>()?;
        let (rows, cols) = match dims.as_slice() {
            [r] => (*r, 1),
            [r, c] => (*r, *c),
            _ => return err("expected a 1-D or 2-D array"),
        };
        Ok(Self { reader, rows, cols, dtype, next: 0, raw: Vec::new() })
    }

    pub fn remaining(&self) -> usize {
        self.rows - self.next
    }

    fn read_raw(&mut self, max_rows: usize) -> Result<usize> {
        let n = max_rows.min(self.remaining());
        let bytes = n * self.cols * self.dtype.itemsize();
        self.raw.resize(bytes, 0);
        self.reader.read_exact(&mut self.raw[..bytes])?;
        self.next += n;
        Ok(n)
    }

    /// Next `max_rows` rows as `i8` (row-major) into `out`; returns the number of rows read. An `i1` file is
    /// read straight into `out` (no intermediate byte buffer).
    pub fn next_i8(&mut self, max_rows: usize, out: &mut Vec<i8>) -> Result<usize> {
        if self.dtype == Dtype::I8 {
            let n = max_rows.min(self.remaining());
            out.resize(n * self.cols, 0);
            let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, out.len()) };
            self.reader.read_exact(bytes)?;
            self.next += n;
            return Ok(n);
        }
        let n = self.read_raw(max_rows)?;
        out.clear();
        match self.dtype {
            Dtype::I8 => unreachable!(),
            Dtype::I16 => {
                for c in self.raw.chunks_exact(2) {
                    let v = i16::from_le_bytes([c[0], c[1]]);
                    if !(i8::MIN as i16..=i8::MAX as i16).contains(&v) {
                        return err("bin value does not fit in i8");
                    }
                    out.push(v as i8);
                }
            }
            Dtype::I64 => return err("expected an integer bin matrix, found int64"),
        }
        Ok(n)
    }

    /// Next `max_rows` values of a 1-D `<i8` vector (labels).
    pub fn next_i64(&mut self, max_rows: usize, out: &mut Vec<i64>) -> Result<usize> {
        if self.dtype != Dtype::I64 || self.cols != 1 {
            return err("expected a 1-D int64 vector");
        }
        let n = self.read_raw(max_rows)?;
        out.clear();
        out.extend(self.raw.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes"))));
        Ok(n)
    }
}

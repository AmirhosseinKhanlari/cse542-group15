//! Minimal NumPy `.npy` reader/writer (format versions 1-3, little-endian numeric dtypes).

use std::fs;
use std::io::Write;
use std::path::Path;

use crate::arrays::ArrayRef;
use crate::error::{err, Error, Result};
use crate::matrix::Matrix;

/// A loaded array: NumPy dtype `descr`, C-order shape and raw little-endian element bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Npy {
    pub descr: String,
    pub shape: Vec<usize>,
    pub bytes: Vec<u8>,
}

/// An integer matrix of any NumPy integer dtype.
#[derive(Debug, Clone)]
pub enum AnyMatrix {
    I8(Matrix<i8>),
    I16(Matrix<i16>),
    I32(Matrix<i32>),
    I64(Matrix<i64>),
    U8(Matrix<u8>),
    U16(Matrix<u16>),
    U32(Matrix<u32>),
    U64(Matrix<u64>),
}

/// Run `$body` with `$m` bound to the typed `MatrixRef` inside an [`AnyMatrix`].
#[macro_export]
macro_rules! with_matrix {
    ($any:expr, |$m:ident| $body:expr) => {
        match $any {
            $crate::npy::AnyMatrix::I8(x) => { let $m = x.view(); $body }
            $crate::npy::AnyMatrix::I16(x) => { let $m = x.view(); $body }
            $crate::npy::AnyMatrix::I32(x) => { let $m = x.view(); $body }
            $crate::npy::AnyMatrix::I64(x) => { let $m = x.view(); $body }
            $crate::npy::AnyMatrix::U8(x) => { let $m = x.view(); $body }
            $crate::npy::AnyMatrix::U16(x) => { let $m = x.view(); $body }
            $crate::npy::AnyMatrix::U32(x) => { let $m = x.view(); $body }
            $crate::npy::AnyMatrix::U64(x) => { let $m = x.view(); $body }
        }
    };
}

fn itemsize(descr: &str) -> Result<usize> {
    if !descr.is_ascii() || descr.len() < 3 {
        return err("invalid npy dtype");
    }
    let kind = &descr[1..];
    let size: usize = kind[1..].parse().map_err(|_| Error(format!("unsupported dtype {descr}")))?;
    let order = descr.as_bytes()[0];
    if !(order == b'<' || order == b'|' || (order == b'=' && cfg!(target_endian = "little"))) {
        return err(format!("unsupported byte order in dtype {descr}"));
    }
    if !matches!(&kind[..1], "i" | "u" | "f" | "b") || !matches!(size, 1 | 2 | 4 | 8) {
        return err(format!("unsupported dtype {descr}"));
    }
    Ok(size)
}

fn normalize(descr: &str) -> String {
    // NumPy writes '|' for one-byte types and '<' otherwise; keep that convention.
    let size = &descr[2..];
    let kind = &descr[1..2];
    if size == "1" {
        format!("|{kind}{size}")
    } else {
        format!("<{kind}{size}")
    }
}

fn field<'a>(header: &'a str, key: &str) -> Result<&'a str> {
    let pos = header.find(&format!("'{key}'")).ok_or_else(|| Error(format!("npy header missing {key}")))?;
    let rest = &header[pos + key.len() + 2..];
    let colon = rest.find(':').ok_or_else(|| Error("bad npy header".into()))?;
    Ok(rest[colon + 1..].trim_start())
}

pub fn parse(raw: &[u8]) -> Result<Npy> {
    if raw.len() < 10 || &raw[..6] != b"\x93NUMPY" {
        return err("not a .npy file");
    }
    let (header_len, start) = match raw[6] {
        1 => (u16::from_le_bytes([raw[8], raw[9]]) as usize, 10),
        2 | 3 => {
            if raw.len() < 12 {
                return err("truncated .npy header");
            }
            (u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize, 12)
        }
        v => return err(format!("unsupported .npy version {v}")),
    };
    let end = start + header_len;
    if raw.len() < end {
        return err("truncated .npy header");
    }
    let header = std::str::from_utf8(&raw[start..end]).map_err(|_| Error("non-UTF-8 npy header".into()))?;

    let descr_field = field(header, "descr")?;
    let quote = descr_field.chars().next().ok_or_else(|| Error("bad descr".into()))?;
    if quote != '\'' && quote != '"' { return err("bad npy dtype delimiter"); }
    let descr_end = descr_field[1..].find(quote).ok_or_else(|| Error("bad descr".into()))?;
    let descr = &descr_field[1..1 + descr_end];
    if descr.len() < 3 {
        return err(format!("unsupported dtype {descr}"));
    }
    let size = itemsize(descr)?;
    let fortran = match field(header, "fortran_order")?.split([',', '}']).next().map(str::trim) {
        Some("True") => true,
        Some("False") => false,
        _ => return err("invalid npy fortran_order"),
    };
    let shape_field = field(header, "shape")?;
    if !shape_field.starts_with('(') { return err("bad npy shape"); }
    let close = shape_field.find(')').ok_or_else(|| Error("bad shape".into()))?;
    let shape: Vec<usize> = shape_field[1..close]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().map_err(|_| Error(format!("bad shape {s}"))))
        .collect::<Result<_>>()?;

    let data = &raw[end..];
    if shape.iter().try_fold(size, |n, &d| n.checked_mul(d)) != Some(data.len()) {
        return err("npy data length does not match its shape");
    }
    let mut bytes = data.to_vec();
    if fortran && shape.len() > 1 {
        if shape.len() != 2 {
            return err("only 1-D and 2-D Fortran-order arrays are supported");
        }
        let (rows, cols) = (shape[0], shape[1]);
        let mut c = vec![0u8; bytes.len()];
        for r in 0..if cols == 0 { 0 } else { rows } {
            for k in 0..cols {
                let src = (k * rows + r) * size;
                let dst = (r * cols + k) * size;
                c[dst..dst + size].copy_from_slice(&bytes[src..src + size]);
            }
        }
        bytes = c;
    }
    Ok(Npy { descr: normalize(descr), shape, bytes })
}

pub fn read(path: impl AsRef<Path>) -> Result<Npy> {
    let path = path.as_ref();
    let raw = fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    parse(&raw).map_err(|e| Error(format!("{}: {e}", path.display())))
}

macro_rules! decode {
    ($bytes:expr, $t:ty) => {
        $bytes
            .chunks_exact(std::mem::size_of::<$t>())
            .map(|c| <$t>::from_le_bytes(c.try_into().expect("exact chunk")))
            .collect::<Vec<$t>>()
    };
}

impl Npy {
    /// NumPy itemsize in bytes.
    pub fn itemsize(&self) -> Result<usize> {
        itemsize(&self.descr)
    }

    /// Number of rows of a 1-D or 2-D array.
    pub fn rows(&self) -> Result<usize> {
        match self.shape.len() {
            1 | 2 => Ok(self.shape[0]),
            _ => err("expected a 1-D or 2-D array"),
        }
    }

    /// Copy selected rows, preserving the dtype, C order and (for 2-D) the column count.
    /// Indices must be in range; repeated indices are allowed so synthetic copies remain distinct.
    pub fn slice_rows(&self, indices: &[u64]) -> Result<Npy> {
        let size = self.itemsize()?;
        let (rows, row_bytes) = match self.shape.len() {
            1 => (self.shape[0], size),
            2 => (
                self.shape[0],
                self.shape[1]
                    .checked_mul(size)
                    .ok_or_else(|| Error("npy row size overflow".into()))?,
            ),
            _ => return err("expected a 1-D or 2-D array"),
        };
        let length = indices.len().checked_mul(row_bytes).ok_or_else(|| Error("npy slice too large".into()))?;
        let mut bytes = Vec::with_capacity(length);
        for &index in indices {
            let index = usize::try_from(index).map_err(|_| Error("npy row index out of range".into()))?;
            if index >= rows {
                return err(format!("npy row index {index} outside {rows} rows"));
            }
            let start = index
                .checked_mul(row_bytes)
                .ok_or_else(|| Error("npy row offset overflow".into()))?;
            bytes.extend_from_slice(&self.bytes[start..start + row_bytes]);
        }
        let shape = if self.shape.len() == 1 {
            vec![indices.len()]
        } else {
            vec![indices.len(), self.shape[1]]
        };
        Ok(Npy { descr: self.descr.clone(), shape, bytes })
    }

    /// The elements of an integer array as `i64` (any shape), e.g. `bin_counts`.
    pub fn to_i64(&self) -> Result<Vec<i64>> {
        Ok(match &self.descr[1..] {
            "i1" => decode!(self.bytes, i8).into_iter().map(i64::from).collect(),
            "i2" => decode!(self.bytes, i16).into_iter().map(i64::from).collect(),
            "i4" => decode!(self.bytes, i32).into_iter().map(i64::from).collect(),
            "i8" => decode!(self.bytes, i64),
            "u1" => decode!(self.bytes, u8).into_iter().map(i64::from).collect(),
            "u2" => decode!(self.bytes, u16).into_iter().map(i64::from).collect(),
            "u4" => decode!(self.bytes, u32).into_iter().map(i64::from).collect(),
            "u8" => decode!(self.bytes, u64).into_iter().map(|v| v.min(i64::MAX as u64) as i64).collect(),
            _ => return err(format!("expected an integer array, got dtype {}", self.descr)),
        })
    }

    /// A 2-D integer array as a typed matrix (floating-point or other shapes are rejected, as Python does).
    pub fn to_matrix(&self) -> Result<AnyMatrix> {
        if self.shape.len() != 2 {
            return err(crate::validate::MSG_MATRIX);
        }
        let (r, c) = (self.shape[0], self.shape[1]);
        Ok(match &self.descr[1..] {
            "i1" => AnyMatrix::I8(Matrix::new(r, c, decode!(self.bytes, i8))?),
            "i2" => AnyMatrix::I16(Matrix::new(r, c, decode!(self.bytes, i16))?),
            "i4" => AnyMatrix::I32(Matrix::new(r, c, decode!(self.bytes, i32))?),
            "i8" => AnyMatrix::I64(Matrix::new(r, c, decode!(self.bytes, i64))?),
            "u1" => AnyMatrix::U8(Matrix::new(r, c, decode!(self.bytes, u8))?),
            "u2" => AnyMatrix::U16(Matrix::new(r, c, decode!(self.bytes, u16))?),
            "u4" => AnyMatrix::U32(Matrix::new(r, c, decode!(self.bytes, u32))?),
            "u8" => AnyMatrix::U64(Matrix::new(r, c, decode!(self.bytes, u64))?),
            _ => return err(crate::validate::MSG_MATRIX),
        })
    }

    pub fn from_array(shape: &[usize], array: ArrayRef<'_>) -> Self {
        Npy { descr: array.descr().to_string(), shape: shape.to_vec(), bytes: array.to_le_bytes() }
    }
}

/// Serialize as format version 1.0 with the header NumPy writes (padded to a 64-byte boundary).
pub fn to_bytes(npy: &Npy) -> Vec<u8> {
    let mut out = header(&npy.descr, &npy.shape);
    out.extend_from_slice(&npy.bytes);
    out
}

pub(crate) fn header(descr: &str, dims: &[usize]) -> Vec<u8> {
    let shape = match dims.len() {
        0 => "()".to_string(),
        1 => format!("({},)", dims[0]),
        _ => format!("({})", dims.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(", ")),
    };
    let mut header = format!("{{'descr': '{}', 'fortran_order': False, 'shape': {}, }}", descr, shape);
    let total = 10 + header.len() + 1;
    header.push_str(&" ".repeat((64 - total % 64) % 64));
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len());
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out
}

pub fn write(path: impl AsRef<Path>, npy: &Npy) -> Result<()> {
    let path = path.as_ref();
    let mut file = fs::File::create(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    file.write_all(&to_bytes(npy))?;
    Ok(())
}

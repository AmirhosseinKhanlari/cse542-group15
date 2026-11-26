//! Row-major integer bin matrices. `-1` is the missing marker, as in the Python code.

use crate::error::{err, Result};

/// An integer element type accepted for references and queries (NumPy accepts any integer dtype).
pub trait Bin: Copy + Send + Sync + 'static {
    /// NumPy itemsize of the dtype.
    const ITEMSIZE: usize;
    fn get(self) -> i64;
}

macro_rules! bin {
    ($($t:ty),*) => {$(
        impl Bin for $t {
            const ITEMSIZE: usize = std::mem::size_of::<$t>();
            #[inline(always)]
            fn get(self) -> i64 { self as i64 }
        }
    )*};
}
bin!(i8, i16, i32, i64, u8, u16, u32);

impl Bin for u64 {
    const ITEMSIZE: usize = 8;
    #[inline(always)]
    fn get(self) -> i64 {
        // Values above i64::MAX are out of range for every bin domain; saturating keeps them so.
        self.min(i64::MAX as u64) as i64
    }
}

/// Borrowed row-major matrix (`rows x cols`).
#[derive(Debug, Clone, Copy)]
pub struct MatrixRef<'a, T> {
    rows: usize,
    cols: usize,
    data: &'a [T],
}

impl<'a, T: Copy> MatrixRef<'a, T> {
    pub fn new(rows: usize, cols: usize, data: &'a [T]) -> Result<Self> {
        match rows.checked_mul(cols) {
            Some(n) if n == data.len() => Ok(Self { rows, cols, data }),
            _ => err("matrix shape does not match its data length"),
        }
    }

    #[inline(always)]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline(always)]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[inline(always)]
    pub fn size(&self) -> usize {
        self.data.len()
    }

    #[inline(always)]
    pub fn data(&self) -> &'a [T] {
        self.data
    }

    #[inline(always)]
    pub fn row(&self, r: usize) -> &'a [T] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    /// Rows `start..end` (clamped to the matrix), like NumPy slicing `m[start:end]`.
    pub fn slice_rows(&self, start: usize, end: usize) -> MatrixRef<'a, T> {
        let end = end.min(self.rows);
        let start = start.min(end);
        MatrixRef { rows: end - start, cols: self.cols, data: &self.data[start * self.cols..end * self.cols] }
    }
}

/// Owned row-major matrix.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix<T> {
    rows: usize,
    cols: usize,
    data: Vec<T>,
}

impl<T: Copy> Matrix<T> {
    pub fn new(rows: usize, cols: usize, data: Vec<T>) -> Result<Self> {
        MatrixRef::new(rows, cols, &data)?;
        Ok(Self { rows, cols, data })
    }

    /// Build from nested rows (all rows must have `cols` entries).
    pub fn from_rows(cols: usize, rows: &[Vec<T>]) -> Result<Self> {
        let mut data = Vec::with_capacity(rows.len() * cols);
        for row in rows {
            if row.len() != cols {
                return err("ragged matrix rows");
            }
            data.extend_from_slice(row);
        }
        Self::new(rows.len(), cols, data)
    }

    pub fn view(&self) -> MatrixRef<'_, T> {
        MatrixRef { rows: self.rows, cols: self.cols, data: &self.data }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn data(&self) -> &[T] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [T] {
        &mut self.data
    }
}

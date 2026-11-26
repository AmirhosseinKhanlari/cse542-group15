//! Borrowed views of an index's persistent arrays, mirroring the Python `arrays()` dictionaries.

/// One persistent array: NumPy dtype, shape and little-endian elements.
#[derive(Debug, Clone, Copy)]
pub enum ArrayRef<'a> {
    U16(&'a [u16]),
    I32(&'a [i32]),
    U32(&'a [u32]),
    U64(&'a [u64]),
    I16(&'a [i16]),
    I64(&'a [i64]),
    F64(&'a [f64]),
}

/// `(name, shape, data)` in the same order and with the same keys as the Python `arrays()`.
pub type NamedArray<'a> = (&'static str, Vec<usize>, ArrayRef<'a>);

impl ArrayRef<'_> {
    /// NumPy `descr` of the dtype (as written by `np.save`).
    pub fn descr(&self) -> &'static str {
        match self {
            ArrayRef::U16(_) => "<u2",
            ArrayRef::I32(_) => "<i4",
            ArrayRef::U32(_) => "<u4",
            ArrayRef::U64(_) => "<u8",
            ArrayRef::I16(_) => "<i2",
            ArrayRef::I64(_) => "<i8",
            ArrayRef::F64(_) => "<f8",
        }
    }

    pub fn len(&self) -> usize {
        match self {
            ArrayRef::U16(v) => v.len(),
            ArrayRef::I32(v) => v.len(),
            ArrayRef::U32(v) => v.len(),
            ArrayRef::U64(v) => v.len(),
            ArrayRef::I16(v) => v.len(),
            ArrayRef::I64(v) => v.len(),
            ArrayRef::F64(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Same as NumPy `nbytes`.
    pub fn nbytes(&self) -> usize {
        match self {
            ArrayRef::U16(v) => v.len() * 2,
            ArrayRef::I32(v) => v.len() * 4,
            ArrayRef::U32(v) => v.len() * 4,
            ArrayRef::U64(v) => v.len() * 8,
            ArrayRef::I16(v) => v.len() * 2,
            ArrayRef::I64(v) => v.len() * 8,
            ArrayRef::F64(v) => v.len() * 8,
        }
    }

    /// Little-endian element bytes (NumPy `tobytes()` of the `<`-ordered dtype).
    pub fn to_le_bytes(&self) -> Vec<u8> {
        fn le<const N: usize, T: Copy>(v: &[T], f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
            let mut out = Vec::with_capacity(v.len() * N);
            for &x in v {
                out.extend_from_slice(&f(x));
            }
            out
        }
        match self {
            ArrayRef::U16(v) => le(v, u16::to_le_bytes),
            ArrayRef::I32(v) => le(v, i32::to_le_bytes),
            ArrayRef::U32(v) => le(v, u32::to_le_bytes),
            ArrayRef::U64(v) => le(v, u64::to_le_bytes),
            ArrayRef::I16(v) => le(v, i16::to_le_bytes),
            ArrayRef::I64(v) => le(v, i64::to_le_bytes),
            ArrayRef::F64(v) => le(v, f64::to_le_bytes),
        }
    }
}

/// Total persistent bytes, as the benchmark's `resident layout bytes`.
pub fn resident_bytes(arrays: &[NamedArray<'_>]) -> usize {
    arrays.iter().map(|(_, _, a)| a.nbytes()).sum()
}

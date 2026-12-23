//! Copies of matrices with a few bits a weight, which stream faster than the
//! weights they stand in for.

use crate::{
    gpu::{Buffer, Gpu, check, fits_nvfp4, int},
    model::{Format, MEDIA_HEADROOM, Matrix},
};
use anyhow::{Result, bail, ensure};
use std::{ffi::c_void, marker::PhantomData, ptr::null};

// `safe` are those that only compute a size.
unsafe extern "C" {
    safe fn dr_lowbit_bytes(bits: i32, rows: i32, k: i32) -> usize;
    fn dr_lowbit_fit(
        bits: i32,
        w: *const c_void,
        scales: *const c_void,
        global: f32,
        records: *mut c_void,
        rows: i32,
        k: i32,
    ) -> i32;
    safe fn dr_lowbit_operand_bytes(columns: i32, k: i32) -> usize;
    fn dr_lowbit_multiply(
        bits: i32,
        terms: *const LowbitTerm,
        count: i32,
        x: *const c_void,
        operands: *mut c_void,
        columns: i32,
        k: i32,
    ) -> i32;
}

pub struct Lowbit {
    records: Buffer,
    bits: i32,
    rows: usize,
    cols: usize,
}
#[repr(C)]
struct LowbitTerm {
    records: *const c_void,
    out: *mut c_void,
    rows: i32,
}
impl Lowbit {
    fn bytes(m: &Matrix, bits: i32) -> Result<usize> {
        Ok(dr_lowbit_bytes(bits, int(m.rows)?, int(m.cols)?))
    }
    pub fn fit(m: &Matrix, bits: i32) -> Result<Self> {
        // Without scales the kernel takes the weights for BF16, four times the size.
        let scales = match (&m.format, &m.scales) {
            (Format::Nvfp4, Some(scales)) => {
                fits_nvfp4(&m.weight, scales, m.rows * m.cols)?;
                scales.p().cast_const()
            }
            (Format::Bf16, None) => {
                ensure!(
                    m.weight.byte_len() >= m.rows * m.cols * 2,
                    "invalid BF16 matrix"
                );
                null()
            }
            _ => bail!("only NVFP4 weights with their scales and BF16 ones have low-bit copies"),
        };
        let records = Buffer::new(Self::bytes(m, bits)?)?;
        // SAFETY: the weights and scales of the format, checked above, and records that
        // C has sized for the same shape.
        check(unsafe {
            dr_lowbit_fit(
                bits,
                m.weight.p(),
                scales,
                m.global,
                records.p(),
                int(m.rows)?,
                int(m.cols)?,
            )
        })?;
        Ok(Self {
            records,
            bits,
            rows: m.rows,
            cols: m.cols,
        })
    }
    /// What `multiply` needs for `n` rows of `cols` values, more than a buffer can have
    /// if the kernels cannot count them.
    pub fn operand_bytes(n: usize, cols: usize) -> usize {
        match (int(n), int(cols)) {
            (Ok(n), Ok(cols)) => dr_lowbit_operand_bytes(n, cols),
            _ => usize::MAX,
        }
    }
    /// Products of `n` BF16 rows at `x` with copies of one width and code size.
    pub fn multiply<const N: usize>(
        copies: [(&Self, &Buffer); N],
        x: &Buffer,
        operands: &Buffer,
        n: usize,
    ) -> Result<()> {
        let (bits, cols) = (copies[0].0.bits, copies[0].0.cols);
        ensure!(
            x.byte_len() >= n * cols * 2
                && operands.byte_len() >= Self::operand_bytes(n, cols)
                && copies.iter().all(|(m, out)| {
                    (m.bits, m.cols) == (bits, cols) && out.byte_len() >= n * m.rows * 2
                }),
            "invalid low-bit product"
        );
        let mut terms = copies.map(|(m, out)| LowbitTerm {
            records: m.records.p(),
            out: out.p(),
            rows: 0,
        });
        for (term, (m, _)) in terms.iter_mut().zip(copies) {
            term.rows = int(m.rows)?;
        }
        // SAFETY: `n` rows of `x`, of each output and of operands, checked above, and
        // `N` terms, whose records `fit` made for their rows and this width.
        check(unsafe {
            dr_lowbit_multiply(
                bits,
                terms.as_ptr(),
                int(N)?,
                x.p(),
                operands.p(),
                int(n)?,
                int(cols)?,
            )
        })
    }
}

/// A copy of the output head that lists the rows worth an exact logit.
pub struct HeadCopy(Lowbit);
impl HeadCopy {
    /// `None` when media would not keep their room.
    pub fn fit(gpu: &Gpu, head: &Matrix, bits: i32) -> Result<Option<Self>> {
        let bytes = Lowbit::bytes(head, bits)?;
        if gpu.free_bytes()? < bytes + MEDIA_HEADROOM {
            tracing::info!(bits, bytes, "no room for a copy of the head");
            return Ok(None);
        }
        let copy = Lowbit::fit(head, bits)?;
        tracing::info!(bits, bytes, "fitted a copy of the head");
        Ok(Some(Self(copy)))
    }
}

/// A head and the copy that lists its rows, or none to list them by the head.
#[repr(C)]
pub struct ScreenedHead<'a> {
    copy: *const c_void,
    bits: i32,
    weight: *const c_void,
    scales: *const c_void,
    global: f32,
    rows: i32,
    vocab: i32,
    _matrices: PhantomData<&'a Matrix>,
}
impl<'a> ScreenedHead<'a> {
    /// Columns of the heads that the kernels multiply.
    const COLS: usize = 6656;

    /// The head of a W4A16 checkpoint, for tokens below `vocab`.
    pub fn new(head: &'a Matrix, copy: Option<&'a HeadCopy>, vocab: usize) -> Result<Self> {
        let shape = (head.rows, head.cols);
        ensure!(
            head.cols == Self::COLS && copy.is_none_or(|HeadCopy(c)| (c.rows, c.cols) == shape),
            "unsupported output head or copy of it"
        );
        let scales = head.scales()?;
        fits_nvfp4(&head.weight, scales, head.rows * head.cols)?;
        Ok(Self {
            copy: copy.map_or(null(), |c| c.0.records.p().cast_const()),
            bits: copy.map_or(1, |c| c.0.bits),
            weight: head.weight.p(),
            scales: scales.p(),
            global: head.global,
            rows: int(head.rows)?,
            vocab: int(vocab)?,
            _matrices: PhantomData,
        })
    }
}

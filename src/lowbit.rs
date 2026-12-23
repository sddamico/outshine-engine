//! Copies of matrices with a few bits a weight, which stream faster than the
//! weights they stand in for.

use crate::{
    gpu::{Buffer, Gpu, check},
    model::{Format, MEDIA_HEADROOM, Matrix},
};
use anyhow::{Result, ensure};
use std::{ffi::c_void, ptr::null};

unsafe extern "C" {
    fn dr_lowbit_bytes(bits: i32, rows: i32, k: i32) -> usize;
    fn dr_lowbit_fit(
        bits: i32,
        w: *const c_void,
        scales: *const c_void,
        global: f32,
        records: *mut c_void,
        rows: i32,
        k: i32,
    ) -> i32;
    fn dr_lowbit_operand_bytes(columns: i32, k: i32) -> usize;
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
    fn bytes(m: &Matrix, bits: i32) -> usize {
        unsafe { dr_lowbit_bytes(bits, m.rows as _, m.cols as _) }
    }
    pub fn fit(m: &Matrix, bits: i32) -> Result<Self> {
        ensure!(
            m.format != Format::Mxfp8,
            "no low-bit copy of MXFP8 weights"
        );
        let records = Buffer::new(Self::bytes(m, bits))?;
        let scales = m.scales.as_ref().map_or(null(), |s| s.p().cast_const());
        check(unsafe {
            dr_lowbit_fit(
                bits,
                m.weight.p(),
                scales,
                m.global,
                records.p(),
                m.rows as _,
                m.cols as _,
            )
        })?;
        Ok(Self {
            records,
            bits,
            rows: m.rows,
            cols: m.cols,
        })
    }
    /// What `multiply` needs for `n` rows of `cols` values.
    pub fn operand_bytes(n: usize, cols: usize) -> usize {
        unsafe { dr_lowbit_operand_bytes(n as _, cols as _) }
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
                && copies.iter().all(|(m, out)| {
                    (m.bits, m.cols) == (bits, cols) && out.byte_len() >= n * m.rows * 2
                }),
            "invalid low-bit product"
        );
        let terms = copies.map(|(m, out)| LowbitTerm {
            records: m.records.p(),
            out: out.p(),
            rows: m.rows as _,
        });
        check(unsafe {
            dr_lowbit_multiply(
                bits,
                terms.as_ptr(),
                N as _,
                x.p(),
                operands.p(),
                n as _,
                cols as _,
            )
        })
    }
}

/// A copy of the output head that lists the rows worth an exact logit.
pub struct HeadCopy(Lowbit);
impl HeadCopy {
    /// `None` when media would not keep their room.
    pub fn fit(gpu: &Gpu, head: &Matrix, bits: i32) -> Result<Option<Self>> {
        let bytes = Lowbit::bytes(head, bits);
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
pub struct ScreenedHead {
    copy: *const c_void,
    bits: i32,
    weight: *const c_void,
    scales: *const c_void,
    global: f32,
    rows: i32,
    vocab: i32,
}
impl ScreenedHead {
    /// The head of a W4A16 checkpoint, for tokens below `vocab`.
    pub fn new(head: &Matrix, copy: Option<&HeadCopy>, vocab: usize) -> Self {
        Self {
            copy: copy.map_or(null(), |c| c.0.records.p().cast_const()),
            bits: copy.map_or(1, |c| c.0.bits),
            weight: head.weight.p(),
            scales: head.scales.as_ref().map_or(null(), |s| s.p().cast_const()),
            global: head.global,
            rows: head.rows as _,
            vocab: vocab as _,
        }
    }
}

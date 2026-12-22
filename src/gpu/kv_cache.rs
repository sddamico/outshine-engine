//! The keys and values of a layer, and the bytes that batched attention reads in
//! their place.

use super::{Buffer, Ring, gl_history_codes};
use anyhow::Result;
use std::{cell::Cell, ffi::c_void};

/// What a caller does with the buffers of a `KvCache`.
#[derive(Clone, Copy)]
pub enum Access {
    Read,
    /// Writes no position before this one.
    WriteFrom(usize),
}

/// Codes of the positions `first..end`, as the kernels declare it. Attention adds
/// the positions that it reads and that are missing.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct HistoryCodes {
    tiles: *mut c_void,
    slots: i32,
    first: i32,
    end: i32,
}
pub struct KeptCodes {
    state: Cell<HistoryCodes>,
    _tiles: Buffer,
}

/// The buffers are private to this file, so nothing can write to them without
/// saying where, and the codes end there.
pub struct KvCache {
    keys: Buffer,
    values: Buffer,
    ring: Ring,
    pub(crate) codes: Option<KeptCodes>,
}
impl KvCache {
    /// `width` elements for the key of a position, and for its value.
    pub fn new(ring: Ring, width: usize) -> Result<Self> {
        Ok(Self {
            keys: Buffer::zeros(ring.slots * width)?,
            values: Buffer::zeros(ring.slots * width)?,
            ring,
            codes: None,
        })
    }
    pub fn ring(&self) -> Ring {
        self.ring
    }
    pub fn buffers(&self, access: Access) -> [&Buffer; 2] {
        if let (Access::WriteFrom(position), Some(codes)) = (access, &self.codes) {
            let mut state = codes.state.get();
            state.end = state.end.min(position as i32);
            codes.state.set(state);
        }
        [&self.keys, &self.values]
    }
    fn code_layout(&self, rows: usize) -> (HistoryCodes, usize) {
        let positions = (self.ring.window + rows).min(self.ring.slots);
        let mut codes = HistoryCodes {
            tiles: std::ptr::null_mut(),
            slots: 0,
            first: 0,
            end: 0,
        };
        let bytes = unsafe { gl_history_codes(&mut codes, positions as _) };
        (codes, bytes)
    }
    /// Bytes that `keep_codes` allocates.
    pub fn code_bytes(&self, rows: usize) -> usize {
        self.code_layout(rows).1
    }
    /// Keeps the codes of what passes of up to `rows` rows read.
    pub fn keep_codes(&mut self, rows: usize) -> Result<()> {
        let (mut codes, bytes) = self.code_layout(rows);
        let tiles = Buffer::new(bytes)?;
        codes.tiles = tiles.p();
        self.codes = Some(KeptCodes {
            state: Cell::new(codes),
            _tiles: tiles,
        });
        Ok(())
    }
    pub fn keeps_codes(&self) -> bool {
        self.codes.is_some()
    }
    /// For the attention kernels, which move the ends. Null without kept codes.
    pub(super) fn codes(&self) -> *mut HistoryCodes {
        self.codes
            .as_ref()
            .map_or(std::ptr::null_mut(), |codes| codes.state.as_ptr())
    }
}

//! The keys and values of a layer, and the bytes that batched attention reads in
//! their place.

use super::{Buffer, Gpu, Ring, gl_history_codes, int};
use anyhow::{Context, Result, ensure};
use std::{
    cell::{Cell, RefCell},
    ffi::c_void,
    rc::Rc,
};

/// What a caller does with the buffers of a `KvCache`.
#[derive(Clone, Copy)]
pub enum Access {
    Read,
    /// Writes no position before this one.
    WriteFrom(usize),
}

/// Positions that attention encodes together, and the bytes of their keys or
/// values for one KV head.
const TILE: usize = 128;
const TILE_BYTES: usize = 128 * 128 + 128 * 4;
/// Tiles of keys and of values, for each of two KV heads.
const KINDS: usize = 4;
const PAGE_TILES: usize = 16;
/// Positions in a page.
pub const PAGE_TOKENS: usize = PAGE_TILES * TILE;
/// Global attention layers of the model, whose codes a page holds.
pub const PAGE_LAYERS: usize = 13;
pub const PAGE_BYTES: usize = PAGE_LAYERS * KINDS * PAGE_TILES * TILE_BYTES;
/// Pages of a conversation that the kernels can address.
const MOST_PAGES: usize = 512;

/// GPU memory for the codes of the global layers, which conversations share.
#[derive(Clone)]
pub struct PagePool {
    tiles: Rc<Buffer>,
    free: Rc<RefCell<Vec<u16>>>,
}
struct Page {
    index: u16,
    free: Rc<RefCell<Vec<u16>>>,
}
impl Drop for Page {
    fn drop(&mut self) {
        self.free.borrow_mut().push(self.index);
    }
}
impl PagePool {
    /// Room for `tokens` positions.
    pub fn new(tokens: usize) -> Result<Self> {
        let pages = tokens.div_ceil(PAGE_TOKENS);
        let free = (0..pages)
            .rev()
            .map(u16::try_from)
            .collect::<Result<_, _>>()
            .context("too many pages")?;
        Ok(Self {
            tiles: Rc::new(Buffer::new(pages * PAGE_BYTES)?),
            free: Rc::new(RefCell::new(free)),
        })
    }
    pub fn free(&self) -> usize {
        self.free.borrow().len()
    }
    /// All pages, free or not.
    pub fn size(&self) -> usize {
        self.tiles.byte_len() / PAGE_BYTES
    }
    fn take(&self) -> Result<Rc<Page>> {
        let index = self.free.borrow_mut().pop();
        let index = index.context("no free page for the KV cache")?;
        let free = Rc::clone(&self.free);
        Ok(Rc::new(Page { index, free }))
    }
}

/// The codes of a conversation's global layers, in the order of its positions.
///
/// Conversations with a common beginning hold its pages together. Nobody writes to such
/// a page: `reserve` gives a conversation its own before a pass can.
pub struct Pages {
    pool: PagePool,
    held: Vec<Rc<Page>>,
    /// Numbers of the pages held, where the kernels read them.
    table: Rc<[Cell<u16>]>,
}
impl Pages {
    pub fn new(pool: &PagePool, max_context: usize) -> Result<Self> {
        let most = max_context.div_ceil(PAGE_TOKENS);
        ensure!(most <= MOST_PAGES, "context exceeds the page table");
        Ok(Self {
            pool: pool.clone(),
            held: Vec::new(),
            table: vec![Cell::new(0); most].into(),
        })
    }
    /// Those of its pages up to position `tokens` that others hold too and that a pass
    /// which writes from position `first` on would change.
    fn shared(&self, first: usize, tokens: usize) -> impl Iterator<Item = usize> {
        let end = self.held.len().min(tokens.div_ceil(PAGE_TOKENS));
        (first / PAGE_TOKENS..end).filter(|&i| Rc::strong_count(&self.held[i]) > 1)
    }
    /// Free pages that `reserve` would take.
    pub fn lacking(&self, first: usize, tokens: usize) -> usize {
        let new = tokens.div_ceil(PAGE_TOKENS).saturating_sub(self.held.len());
        new + self.shared(first, tokens).count()
    }
    /// Holds the pages of the first `tokens` positions, and alone those that a pass which
    /// writes from position `first` on changes.
    pub fn reserve(&mut self, gpu: &Gpu, first: usize, tokens: usize) -> Result<()> {
        let shared: Vec<_> = self.shared(first, tokens).collect();
        for i in shared {
            let page = self.pool.take()?;
            if i * PAGE_TOKENS < first {
                let ((tiles, from), to) = (self.page(i), usize::from(page.index));
                gpu.copy(tiles, from, tiles, to * PAGE_BYTES / 2, PAGE_BYTES / 2)?;
            }
            self.table[i].set(page.index);
            self.held[i] = page;
        }
        while self.held.len() * PAGE_TOKENS < tokens {
            let page = self.pool.take()?;
            self.table[self.held.len()].set(page.index);
            self.held.push(page);
        }
        Ok(())
    }
    /// Holds the pages of the first `tokens` positions of `other` in place of its own.
    pub fn share(&mut self, other: &Self, tokens: usize) {
        self.held = other.held[..tokens.div_ceil(PAGE_TOKENS)].to_vec();
        for (entry, page) in self.table.iter().zip(&self.held) {
            entry.set(page.index);
        }
    }
    /// Keeps only the pages of the first `tokens` positions.
    pub fn release(&mut self, tokens: usize) {
        self.held.truncate(tokens.div_ceil(PAGE_TOKENS));
    }
    /// The numbers of the pages held.
    pub fn numbers(&self) -> impl ExactSizeIterator<Item = u16> {
        self.held.iter().map(|page| page.index)
    }
    /// The buffer of all pages, and where the page of positions `PAGE_TOKENS * i`
    /// on starts in it, in elements.
    pub fn page(&self, i: usize) -> (&Buffer, usize) {
        let page = &self.held[i];
        (&self.pool.tiles, usize::from(page.index) * PAGE_BYTES / 2)
    }
}

/// As the kernels declare it.
#[repr(C)]
#[derive(Clone, Copy)]
struct TilePages {
    tiles: *mut c_void,
    slots: i32,
    page_slots: i32,
    stride: i32,
}
/// Codes of the positions `first..end`, as the kernels declare it. Attention adds
/// the positions that it reads and that are missing.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct HistoryCodes {
    layout: TilePages,
    first: i32,
    end: i32,
    pages: *const u16,
}
impl HistoryCodes {
    const EMPTY: Self = Self {
        layout: TilePages {
            tiles: std::ptr::null_mut(),
            slots: 0,
            page_slots: 0,
            stride: 0,
        },
        first: 0,
        end: 0,
        pages: std::ptr::null(),
    };
}
/// What the pointers of a `HistoryCodes` lead to.
enum Tiles {
    Own {
        _tiles: Buffer,
    },
    Paged {
        _tiles: Rc<Buffer>,
        table: Rc<[Cell<u16>]>,
    },
}
struct KeptCodes {
    state: Cell<HistoryCodes>,
    tiles: Tiles,
}

/// A position as the kernels count. Codes end long before those that no `int` holds, so
/// the last one stands for them.
fn position(tokens: usize) -> i32 {
    i32::try_from(tokens).unwrap_or(i32::MAX)
}

/// The buffers are private to this file, so nothing can write to them without
/// saying where, and the codes end there.
///
/// A sliding layer's ring holds its window. A global layer has codes of its whole
/// history in `Pages`, and a ring of the latest positions from which attention
/// completes a tile and a sequence can step back.
pub struct KvCache {
    keys: Buffer,
    values: Buffer,
    ring: Ring,
    codes: KeptCodes,
}
impl KvCache {
    /// `width` elements for the key of a position, and for its value.
    fn new(ring: Ring, width: usize, codes: KeptCodes) -> Result<Self> {
        Ok(Self {
            keys: Buffer::zeros(ring.slots * width)?,
            values: Buffer::zeros(ring.slots * width)?,
            ring,
            codes,
        })
    }
    /// The cache of a sliding layer for passes of up to `rows` rows.
    pub fn sliding(ring: Ring, width: usize, rows: usize) -> Result<Self> {
        let mut codes = HistoryCodes::EMPTY;
        let positions = (ring.window + rows).min(ring.slots);
        let positions = int(positions)?;
        // SAFETY: writes one `HistoryCodes`, declared here as in C.
        let bytes = unsafe { gl_history_codes(&raw mut codes, positions) };
        let tiles = Buffer::new(bytes)?;
        codes.layout.tiles = tiles.p();
        let codes = KeptCodes {
            state: Cell::new(codes),
            tiles: Tiles::Own { _tiles: tiles },
        };
        Self::new(ring, width, codes)
    }
    /// The cache of global layer `layer`, counted among those.
    pub fn paged(ring: Ring, width: usize, pages: &Pages, layer: usize) -> Result<Self> {
        ensure!(layer < PAGE_LAYERS, "a page has no room for the layer");
        let share = KINDS * PAGE_TILES * TILE_BYTES;
        let layout = TilePages {
            tiles: pages.pool.tiles.bytes_at(layer * share, share)?,
            slots: int(pages.table.len() * PAGE_TILES)?,
            page_slots: int(PAGE_TILES)?,
            stride: int(PAGE_BYTES / TILE_BYTES)?,
        };
        let codes = KeptCodes {
            state: Cell::new(HistoryCodes {
                layout,
                pages: pages.table.as_ptr().cast(),
                ..HistoryCodes::EMPTY
            }),
            tiles: Tiles::Paged {
                _tiles: Rc::clone(&pages.pool.tiles),
                table: Rc::clone(&pages.table),
            },
        };
        Self::new(ring, width, codes)
    }
    pub const fn is_paged(&self) -> bool {
        matches!(self.codes.tiles, Tiles::Paged { .. })
    }
    /// A pass over `rows` tokens from `pos` on finds all that it reads, and the page
    /// table, of which C reads the pages up to its last row, goes that far.
    pub(super) fn holds(&self, pos: usize, rows: usize) -> bool {
        let Ring { slots, window } = self.ring;
        let end = pos + rows;
        let (read, listed) = match &self.codes.tiles {
            Tiles::Paged { table, .. } => (TILE, end <= table.len() * PAGE_TOKENS),
            Tiles::Own { .. } => (window, true),
        };
        listed && (end <= slots || read + rows <= slots)
    }
    /// End of the positions that have codes.
    pub fn coded(&self) -> usize {
        usize::try_from(self.codes.state.get().end).unwrap_or(0)
    }
    /// The pages hold the codes of the first `tokens` positions.
    pub fn set_coded(&self, tokens: usize) {
        let mut state = self.codes.state.get();
        (state.first, state.end) = (0, position(tokens));
        self.codes.state.set(state);
    }
    pub const fn ring(&self) -> Ring {
        self.ring
    }
    pub fn buffers(&self, access: Access) -> [&Buffer; 2] {
        if let Access::WriteFrom(first) = access {
            let mut state = self.codes.state.get();
            state.end = state.end.min(position(first));
            self.codes.state.set(state);
        }
        [&self.keys, &self.values]
    }
    /// For the attention kernels, which move the ends.
    pub(super) const fn codes(&self) -> *mut HistoryCodes {
        self.codes.state.as_ptr()
    }
}

use super::TextConfig;
use crate::{
    cache::Rows,
    gpu::{Access, Buffer, Gpu, KvCache, PAGE_LAYERS, PAGE_TOKENS, PagePool, Pages, Ring},
};
use anyhow::{Result, ensure};

/// The most of `tokens` that fill pages.
const fn whole_pages(tokens: usize) -> usize {
    tokens / PAGE_TOKENS * PAGE_TOKENS
}

/// The keys and values of one conversation on the GPU.
pub struct Sequence {
    /// Tokens it holds.
    pub position: usize,
    /// Older positions have left the rings.
    evicted: usize,
    /// One for each layer.
    pub(super) caches: Vec<KvCache>,
    /// The history of the global layers.
    pages: Pages,
    window: usize,
    width: usize,
}
impl Sequence {
    /// For passes of up to `rows` rows, with `slots` positions in every ring.
    pub(super) fn new(
        c: &TextConfig,
        pool: &PagePool,
        max_context: usize,
        slots: usize,
        rows: usize,
    ) -> Result<Self> {
        let pages = Pages::new(pool, max_context)?;
        let width = c.num_key_value_heads * c.head_dim;
        let ring = |window: usize| Ring {
            slots,
            window: max_context.min(window),
        };
        let mut paged = 0;
        let caches = c.layer_types.iter().map(|kind| {
            if kind == "sliding_attention" {
                return KvCache::sliding(ring(c.sliding_window), width, rows);
            }
            paged += 1;
            KvCache::paged(ring(max_context), width, &pages, paged - 1)
        });
        let caches = caches.collect::<Result<_>>()?;
        ensure!(paged == PAGE_LAYERS, "unsupported number of global layers");
        Ok(Self {
            position: 0,
            evicted: 0,
            caches,
            pages,
            window: c.sliding_window,
            width,
        })
    }
    pub(super) fn advance(&mut self, rows: usize) {
        if self.position == 0 {
            self.evicted = 0;
        }
        self.position += rows;
        let slots = self.caches[0].ring().slots;
        self.evicted = self.evicted.max(self.position.saturating_sub(slots));
    }
    /// The latest keys and values of every layer.
    pub(crate) fn ring_kv(&self, access: Access) -> impl Iterator<Item = Rows<'_>> {
        self.caches.iter().flat_map(move |kv| {
            kv.buffers(access).map(|buffer| Rows {
                buffer,
                slots: kv.ring().slots,
                width: self.width,
            })
        })
    }
    fn paged_kv(&self) -> impl Iterator<Item = &KvCache> {
        self.caches.iter().filter(|kv| kv.is_paged())
    }
    /// Positions whose codes the pages hold. The rings hold the ones after them.
    pub(crate) fn coded(&self) -> usize {
        let coded = self.paged_kv().map(KvCache::coded).min();
        coded.unwrap_or(0).min(self.position)
    }
    /// Holds pages for `tokens` positions, and alone those that the next passes write.
    pub(crate) fn reserve(&mut self, gpu: &Gpu, tokens: usize) -> Result<()> {
        self.pages.reserve(gpu, self.coded(), tokens)
    }
    /// Free pages that `reserve` would take.
    pub(crate) fn lacking(&self, tokens: usize) -> usize {
        self.pages.lacking(self.coded(), tokens)
    }
    /// Gives back the pages after those of the first `tokens` positions.
    pub(crate) fn release(&mut self, tokens: usize) {
        self.pages.release(tokens);
    }
    /// The numbers of the pages that it holds, in the order of its positions.
    pub(crate) fn pages(&self) -> impl ExactSizeIterator<Item = u16> {
        self.pages.numbers()
    }
    /// The buffer that holds page `i`, and where in it that starts, in elements.
    pub(crate) fn page(&self, i: usize) -> (&Buffer, usize) {
        self.pages.page(i)
    }
    pub(crate) const fn oldest_ring_token(&self) -> usize {
        self.evicted
    }
    /// The caches hold a sequence of `position` tokens whose rings start at
    /// `oldest`, and the pages the codes of the first `coded` tokens.
    pub(crate) fn resume_from(&mut self, position: usize, oldest: usize, coded: usize) {
        self.position = position;
        self.evicted = oldest;
        self.paged_kv()
            .for_each(|kv| kv.set_coded(coded.min(position)));
    }
    /// Takes over the first `tokens` tokens of `other`, which can resume there. Both hold
    /// the pages of these from then on.
    pub(crate) fn copy_from(&mut self, gpu: &Gpu, other: &Self, tokens: usize) -> Result<()> {
        ensure!(other.can_resume(tokens), "the rings start after the window");
        // A failed copy must not leave a sequence that mixes both.
        self.position = 0;
        let oldest = other.evicted;
        let rings = self.ring_kv(Access::WriteFrom(oldest));
        for (to, from) in rings.zip(other.ring_kv(Access::Read)) {
            gpu.copy(from.buffer, 0, to.buffer, 0, from.slots * from.width)?;
        }
        let coded = other.coded().min(tokens);
        self.pages.share(&other.pages, coded);
        self.resume_from(tokens, oldest, coded);
        Ok(())
    }
    /// Keeps only whole pages of codes, of the first `tokens` tokens at most. Nothing can
    /// go on from them before the rings are filled.
    pub(crate) fn keep_codes(&mut self, tokens: usize) {
        let tokens = whole_pages(tokens.min(self.coded()));
        self.release(tokens);
        self.resume_from(tokens, tokens, tokens);
    }
    /// `keep_codes` with those of `other`.
    pub(crate) fn share_codes(&mut self, other: &Self, tokens: usize) {
        let tokens = whole_pages(tokens.min(other.coded()));
        self.pages.share(&other.pages, tokens);
        self.resume_from(tokens, tokens, tokens);
    }
    /// The next token at `position` can still read its whole sliding window.
    pub const fn can_resume(&self, position: usize) -> bool {
        position <= self.position && (position + 1).saturating_sub(self.window) >= self.evicted
    }
    /// Has the next pass encode everything it reads again. The rings must still hold
    /// all positions.
    #[cfg(test)]
    pub(crate) fn forget_codes(&self) {
        self.caches.iter().for_each(|kv| kv.set_coded(0));
    }
}

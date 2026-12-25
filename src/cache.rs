//! Conversations displaced from the GPU, kept in pinned host memory.
//!
//! The GPU has slots for a few conversations. When another one takes a slot, the
//! history codes of its global layers move here in pages that conversations with a
//! common prefix share, together with the newest rows of every ring, which is all
//! that the next token can read from them. Bringing 50K tokens back takes tens
//! of milliseconds; recomputing them takes seconds.

mod file;

use crate::{
    gpu::{Access, Buffer, Gpu, PAGE_BYTES, PAGE_TOKENS, Storage},
    messages::GeneratedCalls,
    model::Model,
    prompt::Transcript,
    slot::Slot,
};
use anyhow::{Context, Result, ensure};
pub use file::CacheFile;
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, ops::Range, path::Path, rc::Rc};

/// Bytes of a host page, which holds a page of history codes or some rows of the
/// rings.
const PAGE: usize = PAGE_BYTES;
/// Tokens a restored conversation can step back, for a turn that the client
/// sends back in other words.
const MARGIN: usize = 1024;

/// A KV buffer whose slots are reused in turn, `width` elements each.
pub struct Rows<'a> {
    pub buffer: &'a Buffer,
    pub slots: usize,
    pub width: usize,
}

#[derive(Clone, Copy)]
enum Direction {
    ToHost(When),
    ToGpu,
}
/// Where a copy runs: before the next pass, or next to it.
#[derive(Clone, Copy)]
enum When {
    Before,
    Beside,
}
/// Copies `len` elements between the GPU and a page.
fn transfer(
    gpu: &Gpu,
    (buffer, at): (&Buffer, usize),
    (page, offset): (&Buffer, usize),
    len: usize,
    direction: Direction,
) -> Result<()> {
    match direction {
        Direction::ToHost(When::Before) => gpu.copy(buffer, at, page, offset, len),
        Direction::ToHost(When::Beside) => gpu.copy_aside(buffer, at, page, offset, len),
        Direction::ToGpu => gpu.copy(page, offset, buffer, at, len),
    }
}

/// The rows of the tokens `tokens` in all rings of a slot. Host pages hold them ring
/// after ring, so that few copies move them.
struct RingRows<'a> {
    rings: Vec<Rows<'a>>,
    tokens: Range<usize>,
}
impl<'a> RingRows<'a> {
    fn new(slot: &'a Slot, access: Access, tokens: Range<usize>) -> Self {
        let context = slot.context.iter().flat_map(super::draft::Context::ring_kv);
        let rings = slot.sequence.ring_kv(access).chain(context).collect();
        Self { rings, tokens }
    }
    fn pages(&self) -> usize {
        let width: usize = self.rings.iter().map(|r| r.width).sum();
        (self.tokens.len() * width).div_ceil(PAGE / 2)
    }
    /// Copies the rows that `select` picks of the tokens in a ring of so many slots.
    fn copy(
        &self,
        gpu: &Gpu,
        pages: &[Rc<Buffer>],
        direction: Direction,
        select: impl Fn(Range<usize>, usize) -> Vec<Range<usize>>,
    ) -> Result<()> {
        const LENGTH: usize = PAGE / 2;
        let mut ring_start = 0;
        for r in &self.rings {
            for tokens in select(self.tokens.clone(), r.slots) {
                let mut row = tokens.start;
                while row < tokens.end {
                    let slot = row % r.slots;
                    let rows = (tokens.end - row).min(r.slots - slot);
                    let first = ring_start + (row - self.tokens.start) * r.width;
                    let end = first + rows * r.width;
                    let mut at = first;
                    while at < end {
                        let len = (end - at).min(LENGTH - at % LENGTH);
                        let ring = (r.buffer, slot * r.width + at - first);
                        let page = (&*pages[at / LENGTH], at % LENGTH);
                        transfer(gpu, ring, page, len, direction)?;
                        at += len;
                    }
                    row += rows;
                }
            }
            ring_start += self.tokens.len() * r.width;
        }
        Ok(())
    }
}

/// Splits `tokens` of a ring into those whose slots the tokens `next` take over,
/// and the others.
fn split(tokens: Range<usize>, slots: usize, next: &Range<usize>) -> [Vec<Range<usize>>; 2] {
    let (mut taken, mut kept) = (Vec::new(), Vec::new());
    let mut at = tokens.start;
    while at < tokens.end {
        // Slots from the first of `next` to this one.
        let ahead = (at + slots - next.start % slots) % slots;
        let (part, n) = if ahead < next.len() {
            (&mut taken, next.len() - ahead)
        } else {
            (&mut kept, slots - ahead)
        };
        let end = tokens.end.min(at + n);
        part.push(at..end);
        at = end;
    }
    [taken, kept]
}

#[derive(Serialize, Deserialize)]
struct Conversation<Page = Rc<Buffer>> {
    transcript: Transcript,
    /// Codes of the first `coded` tokens.
    global: Vec<Page>,
    coded: usize,
    /// None after `save_ahead`. Then only `save` can use the codes.
    rings: Vec<Page>,
    /// Oldest token in `rings`.
    first: usize,
    /// Oldest token the drafter saw.
    draft_first: usize,
    /// A beginning that several conversations start from.
    shared: bool,
    used: u64,
}
impl<Page> Conversation<Page> {
    const fn position(&self) -> usize {
        self.transcript.ids.len()
    }
    const fn can_resume(&self, position: usize, window: usize) -> bool {
        (position + 1).saturating_sub(window) >= self.first
    }
    fn with_pages<T>(&self, mut page: impl FnMut(&Page) -> T) -> Conversation<T> {
        Conversation {
            transcript: self.transcript.clone(),
            global: self.global.iter().map(&mut page).collect(),
            coded: self.coded,
            rings: self.rings.iter().map(&mut page).collect(),
            first: self.first,
            draft_first: self.draft_first,
            shared: self.shared,
            used: self.used,
        }
    }
}
/// A conversation whose pages are partly still on the GPU only.
struct Move {
    conversation: Conversation,
    /// Pages of codes to copy.
    codes: Vec<usize>,
    /// The rows of the rings that the next pass writes are on the host.
    next: Range<usize>,
}

pub struct HostCache {
    pin: fn() -> Result<Buffer>,
    conversations: Vec<Conversation>,
    spare: Vec<Rc<Buffer>>,
    allocated: usize,
    limit: usize,
    clock: u64,
}

/// Copies the pages of codes `pages` between the GPU and `host`, which holds all of
/// a conversation.
fn copy_codes(
    gpu: &Gpu,
    slot: &Slot,
    pages: impl IntoIterator<Item = usize>,
    host: &[Rc<Buffer>],
    direction: Direction,
) -> Result<()> {
    pages.into_iter().try_for_each(|i| {
        let page = (&*host[i], 0);
        transfer(gpu, slot.sequence.page(i), page, PAGE / 2, direction)
    })
}

impl HostCache {
    pub fn new(bytes: usize) -> Self {
        Self {
            pin: || Buffer::allocate(PAGE, Storage::Pinned),
            conversations: Vec::new(),
            spare: Vec::new(),
            allocated: 0,
            limit: bytes / PAGE,
            clock: 0,
        }
    }
    pub fn transcripts(&self) -> impl Iterator<Item = &Transcript> {
        self.conversations.iter().map(|c| &c.transcript)
    }

    /// The conversation that saves the most of `prompt`, and how many of its
    /// tokens can stay.
    pub fn find(&self, model: &Model, prompt: &Transcript) -> Option<(usize, usize)> {
        let window = model.config.sliding_window;
        self.conversations
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let n = c.transcript.common(prompt).min(prompt.ids.len() - 1);
                (n > 0 && c.can_resume(n, window)).then_some((i, n))
            })
            .max_by_key(|&(_, n)| n)
    }

    /// The file at `path` for conversations of this model, from the directories
    /// `checkpoints`. They come from slots like `slot`.
    pub fn file(path: &Path, checkpoints: &[&Path], slot: &Slot) -> Result<CacheFile> {
        let rings = RingRows::new(slot, Access::Read, 0..0).rings;
        let layout: Vec<_> = rings.iter().map(|r| (r.slots, r.width)).collect();
        CacheFile::new(path, checkpoints, &layout)
    }
    /// Writes all conversations to `file`, with the tool calls they contain, unless it has
    /// them already.
    pub fn store(&self, gpu: &Gpu, file: &mut CacheFile, calls: &GeneratedCalls) -> Result<()> {
        if self.conversations.is_empty() || file.clock == Some(self.clock) {
            return Ok(());
        }
        gpu.sync()?;
        let mut pages = Vec::new();
        let mut numbers = HashMap::new();
        let mut number = |page: &Rc<Buffer>| {
            *numbers.entry(Rc::as_ptr(page)).or_insert_with(|| {
                pages.push(Rc::clone(page));
                pages.len() - 1
            })
        };
        let conversations = self.conversations.iter().map(|c| c.with_pages(&mut number));
        let conversations = conversations.collect();
        file.write(pages.iter().map(|p| p.host()), conversations, calls.clone())?;
        file.clock = Some(self.clock);
        tracing::info!(
            pages = pages.len(),
            "conversations written to the cache file"
        );
        Ok(())
    }
    /// Fills the empty cache from `file` and returns the tool calls in it.
    pub fn open(&mut self, file: &mut CacheFile) -> Result<GeneratedCalls> {
        let stored = file.open()?;
        let count = stored.checksums.len();
        ensure!(
            count <= self.limit,
            "the file is larger than the host cache"
        );
        let mut pages: Vec<Buffer> = (0..count).map(|_| (self.pin)()).collect::<Result<_>>()?;
        stored.read(pages.iter_mut().map(Buffer::host_mut))?;
        let pages: Vec<_> = pages.into_iter().map(Rc::new).collect();
        let conversations = stored.conversations.iter();
        self.conversations = conversations
            .map(|c| c.with_pages(|&n| Rc::clone(&pages[n])))
            .collect();
        self.clock = self.conversations.iter().map(|c| c.used).max().unwrap_or(0);
        self.allocated = count;
        file.clock = Some(self.clock);
        tracing::info!(pages = count, "conversations read from the cache file");
        Ok(stored.calls)
    }
    /// Pages no other conversation holds become free.
    fn recycle(&mut self, pages: impl IntoIterator<Item = Rc<Buffer>>) {
        self.spare
            .extend(pages.into_iter().filter(|page| Rc::strong_count(page) == 1));
    }
    fn release(&mut self, index: usize) {
        let c = self.conversations.swap_remove(index);
        self.recycle(c.global);
        self.recycle(c.rings);
    }
    /// Whole pages of codes of the saved conversation that shares the longest
    /// beginning with the first `coded` tokens of `transcript`.
    fn shared_pages(&self, transcript: &Transcript, coded: usize) -> &[Rc<Buffer>] {
        let common = |c: &Conversation| c.transcript.common(transcript).min(c.coded).min(coded);
        self.conversations
            .iter()
            .map(|c| (c, common(c) / PAGE_TOKENS))
            .max_by_key(|&(_, pages)| pages)
            .map_or(&[], |(c, pages)| &c.global[..pages])
    }
    /// Adds up to `most` pages while fewer than `count` are free and the limit allows it.
    /// The limit drops to what the host has if it runs out first. Returns whether more are
    /// to be added.
    fn allocate(&mut self, count: usize, most: usize) -> bool {
        for _ in 0..most {
            if self.spare.len() >= count || self.allocated >= self.limit {
                return false;
            }
            match (self.pin)() {
                Ok(page) => {
                    self.spare.push(Rc::new(page));
                    self.allocated += 1;
                }
                Err(error) => {
                    let pages = self.allocated;
                    tracing::warn!(%error, pages, "no more host memory for conversations");
                    self.limit = self.allocated;
                }
            }
        }
        true
    }
    /// Allocates up to `most` of the pages that saving `transcript` will need. Pinning
    /// memory takes longer than the copy itself, so the server does it while the
    /// GPU reads a prompt and between requests. False when nothing is left to
    /// allocate.
    pub fn prepare(
        &mut self,
        model: &Model,
        slot: &Slot,
        transcript: &Transcript,
        most: usize,
    ) -> bool {
        let tokens = transcript.ids.len();
        let Some(pages) = self.pages(model, slot, tokens) else {
            return false;
        };
        let shared = self.shared_pages(transcript, tokens).len();
        self.allocate(pages - shared, most)
    }
    /// Pages that `tokens` tokens of a conversation take, unless they exceed the limit.
    fn pages(&self, model: &Model, slot: &Slot, tokens: usize) -> Option<usize> {
        let recent = tokens.min(model.config.sliding_window + MARGIN);
        let rings = RingRows::new(slot, Access::Read, 0..recent);
        let pages = tokens.div_ceil(PAGE_TOKENS) + rings.pages();
        (pages <= self.limit).then_some(pages)
    }
    /// Free pages, displacing the least recently used conversations.
    fn take(&mut self, count: usize) -> Result<Vec<Rc<Buffer>>> {
        while self.spare.len() < count {
            let (oldest, _) = self
                .conversations
                .iter()
                .enumerate()
                .min_by_key(|(_, c)| c.used)
                .context("host cache lost pages")?;
            self.release(oldest);
        }
        Ok(self.spare.split_off(self.spare.len() - count))
    }

    /// Does a part of what `save` would: allocates a page, or if none is missing copies up
    /// to `most` pages of codes and waits for them. Only whole pages, as these stay the
    /// same while the conversation goes on. False when nothing is left to do.
    pub fn save_ahead(&mut self, model: &Model, slot: &Slot, most: usize) -> bool {
        self.copy_ahead(model, slot, most).unwrap_or_else(|error| {
            tracing::warn!(%error, "pages not saved to host memory");
            false
        })
    }
    fn copy_ahead(&mut self, model: &Model, slot: &Slot, most: usize) -> Result<bool> {
        if self.prepare(model, slot, &slot.live, 1) {
            return Ok(true);
        }
        let whole = slot.sequence.coded() / PAGE_TOKENS;
        let shared = self.shared_pages(&slot.live, whole * PAGE_TOKENS);
        let mut pages = shared.to_vec();
        let new = pages.len()..whole.min(pages.len() + most);
        if new.is_empty() || self.pages(model, slot, slot.live.ids.len()).is_none() {
            return Ok(false);
        }
        pages.extend(self.take(new.len())?);
        let gpu = &model.gpu;
        // The free pages may still receive an earlier conversation.
        let copied = gpu
            .wait_aside()
            .and_then(|()| copy_codes(gpu, slot, new, &pages, Direction::ToHost(When::Before)))
            .and_then(|()| gpu.sync());
        if let Err(error) = copied {
            self.recycle(pages);
            return Err(error);
        }
        let tokens = pages.len() * PAGE_TOKENS;
        let mut transcript = slot.live.clone();
        transcript.truncate(tokens);
        for i in (0..self.conversations.len()).rev() {
            let c = &self.conversations[i];
            if c.rings.is_empty() && c.transcript.common(&transcript) == c.position() {
                self.release(i);
            }
        }
        self.clock += 1;
        self.conversations.push(Conversation {
            transcript,
            global: pages,
            coded: tokens,
            rings: Vec::new(),
            first: tokens,
            draft_first: tokens,
            shared: false,
            used: self.clock,
        });
        Ok(true)
    }

    /// Keeps `transcript`, all that the sequence of `slot` holds, in place of its own
    /// earlier states.
    ///
    /// Only what a prompt pass at `next` overwrites in the slot is copied before that
    /// pass. The rest is copied next to it.
    pub fn save(
        &mut self,
        model: &Model,
        slot: &Slot,
        transcript: Transcript,
        shared: bool,
        next: usize,
    ) {
        let started = self.start_save(model, slot, transcript, shared, next);
        let saved = started.and_then(|started| {
            started.map_or(Ok(()), |started| {
                self.finish_save(&model.gpu, slot, started)
            })
        });
        if let Err(error) = saved {
            tracing::warn!(%error, "conversation not saved to host memory");
        }
    }
    /// Copies what the next pass overwrites. Nothing is left to do for a conversation
    /// that is on the host or that has no room there.
    fn start_save(
        &mut self,
        model: &Model,
        slot: &Slot,
        transcript: Transcript,
        shared: bool,
        next: usize,
    ) -> Result<Option<Move>> {
        let tokens = transcript.ids.len();
        ensure!(
            tokens == slot.sequence.position,
            "transcript differs from the KV cache"
        );
        let window = model.config.sliding_window;
        let coded = slot.sequence.coded();
        let count = coded.div_ceil(PAGE_TOKENS);
        let oldest = slot.sequence.oldest_ring_token();
        let first = oldest.max((tokens + 1).saturating_sub(window + MARGIN));
        let rings = RingRows::new(slot, Access::Read, first..tokens);
        let common: Vec<usize> = self.transcripts().map(|t| t.common(&transcript)).collect();
        if let Some(i) = (0..common.len())
            .find(|&i| common[i] == tokens && self.conversations[i].can_resume(tokens, window))
        {
            self.touch(i);
            self.conversations[i].shared |= shared;
            return Ok(None);
        }
        self.prepare(model, slot, &transcript, usize::MAX);
        if count + rings.pages() > self.limit {
            tracing::debug!(tokens, "conversation exceeds the host cache");
            return Ok(None);
        }
        let mut pages = self.shared_pages(&transcript, coded).to_vec();
        for i in (0..common.len()).rev() {
            let c = &self.conversations[i];
            if common[i] == c.position() && !c.shared {
                self.release(i);
            }
        }
        let shared_pages = pages.len();
        let mut ring_pages = self.take(count - shared_pages + rings.pages())?;
        pages.extend(ring_pages.drain(..count - shared_pages));
        let gpu = &model.gpu;
        let next = next..next + model.pass_rows();
        let written = next.start / PAGE_TOKENS..next.end.div_ceil(PAGE_TOKENS);
        let (taken, codes): (Vec<_>, Vec<_>) =
            (shared_pages..count).partition(|page| written.contains(page));
        let before = Direction::ToHost(When::Before);
        // The free pages may still receive an earlier conversation.
        let copy = gpu
            .wait_aside()
            .and_then(|()| copy_codes(gpu, slot, taken, &pages, before))
            .and_then(|()| {
                rings.copy(gpu, &ring_pages, before, |tokens, slots| {
                    let [taken, _] = split(tokens, slots, &next);
                    taken
                })
            })
            .and_then(|()| gpu.open_aside());
        if let Err(error) = copy {
            self.recycle(pages.into_iter().chain(ring_pages));
            return Err(error);
        }
        tracing::info!(
            tokens,
            copied_tokens = tokens - shared_pages * PAGE_TOKENS,
            conversations = self.conversations.len() + 1,
            mebibytes = (self.allocated - self.spare.len()) * (PAGE >> 20),
            "conversation saved to host memory"
        );
        self.clock += 1;
        let context = slot.context.as_ref();
        Ok(Some(Move {
            conversation: Conversation {
                transcript,
                global: pages,
                coded,
                rings: ring_pages,
                first,
                draft_first: context.map_or(tokens, |c| c.oldest(tokens).max(first)),
                shared,
                used: self.clock,
            },
            codes,
            next,
        }))
    }
    /// Copies the rest next to the pass that follows.
    fn finish_save(&mut self, gpu: &Gpu, slot: &Slot, started: Move) -> Result<()> {
        let Move {
            conversation: c,
            codes,
            next,
        } = started;
        let beside = Direction::ToHost(When::Beside);
        let rings = RingRows::new(slot, Access::Read, c.first..c.position());
        let copied = copy_codes(gpu, slot, codes, &c.global, beside).and_then(|()| {
            rings.copy(gpu, &c.rings, beside, |tokens, slots| {
                let [_, kept] = split(tokens, slots, &next);
                kept
            })
        });
        match copied {
            Ok(()) => self.conversations.push(c),
            Err(_) => self.recycle(c.global.into_iter().chain(c.rings)),
        }
        copied
    }
    fn touch(&mut self, index: usize) {
        self.clock += 1;
        self.conversations[index].used = self.clock;
    }

    /// Puts the first `tokens` tokens of a conversation from `find` into `slot`.
    pub fn restore(
        &mut self,
        model: &Model,
        slot: &mut Slot,
        index: usize,
        tokens: usize,
    ) -> Result<()> {
        let gpu = &model.gpu;
        gpu.wait_aside()?;
        self.touch(index);
        let c = &self.conversations[index];
        ensure!(
            c.can_resume(tokens, model.config.sliding_window),
            "the cached rings start after the window of token {tokens}"
        );
        let coded = c.coded.min(tokens);
        // Nothing can go on from this if a copy fails.
        let present = c.transcript.common(&slot.live).min(coded);
        slot.sequence.keep_codes(present);
        let missing = slot.sequence.pages().len()..coded.div_ceil(PAGE_TOKENS);
        slot.sequence.reserve(gpu, tokens)?;
        copy_codes(gpu, slot, missing, &c.global, Direction::ToGpu)?;
        let rows = c.first..c.position();
        RingRows::new(slot, Access::WriteFrom(c.first), rows).copy(
            gpu,
            &c.rings,
            Direction::ToGpu,
            |tokens, _| vec![tokens],
        )?;
        slot.sequence.resume_from(tokens, c.first, coded);
        if let Some(context) = &mut slot.context {
            context.resume_from(tokens, c.draft_first);
        }
        Ok(())
    }
}

/// GPU tests: `cargo test --release cache -- --ignored --test-threads=1`.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        draft::{Anchor, Draft},
        gpu::PagePool,
        model::TAPS,
        prompt::Prompt,
        speculative::Tree,
    };
    use std::path::Path;

    #[test]
    fn a_save_first_copies_the_slots_that_the_next_pass_takes() {
        const SLOTS: usize = 7;
        for start in 0..2 * SLOTS {
            for tokens in 0..=SLOTS {
                for next in 0..3 * SLOTS {
                    for rows in 0..=SLOTS + 1 {
                        let taken: Vec<_> = (next..next + rows).map(|t| t % SLOTS).collect();
                        let parts = split(start..start + tokens, SLOTS, &(next..next + rows));
                        let [before, beside] = parts.map(|p| p.into_iter().flatten());
                        let (first, rest): (Vec<_>, Vec<_>) =
                            (start..start + tokens).partition(|t| taken.contains(&(t % SLOTS)));
                        assert_eq!(before.collect::<Vec<_>>(), first);
                        assert_eq!(beside.collect::<Vec<_>>(), rest);
                    }
                }
            }
        }
    }

    struct Rig {
        model: Model,
        draft: Draft,
        slot: Slot,
        prompt: Prompt,
    }
    impl Rig {
        fn load(batch: usize) -> Result<Self> {
            let root = Path::new("models/Muse-Glimmer-1.5-30B-NVFP4");
            let mut model = Model::load(root, 32768, batch)?;
            model.enable_dflash()?;
            let draft = Draft::load(
                Path::new("models/Muse-Glimmer-1.5-30B-NVFP4-assistant"),
                &model,
            )?;
            let slot = Slot::new(&model, Some(&draft), &PagePool::new(32768)?)?;
            Ok(Self {
                model,
                draft,
                slot,
                prompt: Prompt::load(root)?,
            })
        }
        /// This repository's own source, starting at line `skip`.
        fn text(&self, skip: usize, tokens: usize) -> Result<Transcript> {
            let source = include_str!("../kernels/engine.cu").repeat(2);
            let text = source.lines().skip(skip).collect::<Vec<_>>().join("\n");
            let mut t = self.prompt.transcribe(&text, std::iter::empty())?;
            assert!(t.ids.len() >= tokens);
            t.ids.truncate(tokens);
            Ok(t)
        }
        /// Runs the model up to the end of `t` and returns the logits and
        /// drafts there.
        fn run(&mut self, t: &Transcript) -> Result<(Vec<f32>, Tree)> {
            let Slot {
                sequence,
                context,
                live,
            } = &mut self.slot;
            *live = t.clone();
            let context = context.as_mut().unwrap();
            let ids = &t.ids[sequence.position..];
            let logits = self.model.prefill_observed(
                sequence,
                ids,
                &vec![None; ids.len()],
                || false,
                |model, s, rows| {
                    let end = t.ids.len();
                    self.draft
                        .observe_prompt(context, model, s.position, rows, end)
                },
            )?;
            let greedy = crate::sampling::Sampler::new(0., 1., 1, 0);
            let at = sequence.position;
            let anchor = Anchor {
                context,
                position: at,
                token: 42,
                sampler: &greedy,
            };
            let mut drafts = self.draft.propose(&self.model, &[anchor])?;
            Ok((logits, drafts.remove(0)))
        }
        fn keep(&self, cache: &mut HostCache, t: &Transcript, shared: bool) {
            cache.save(&self.model, &self.slot, t.clone(), shared, 0);
        }
        /// Taps of a pass that reads codes in every layer. It leaves rows behind that
        /// the next pass has to overwrite.
        fn probe(&mut self) -> Result<Vec<u8>> {
            let drafts: Vec<u32> = (1000..1031).collect();
            let (model, sequence) = (&mut self.model, &mut self.slot.sequence);
            model.verify(sequence, &Tree::chain(999, &drafts))?;
            let (taps, rows) = model.draft_features()?;
            let bytes = rows * TAPS.len() * model.config.hidden_size * 2;
            let taps = taps.read(bytes)?;
            model.keep(sequence, 0, &[])?;
            Ok(taps)
        }
    }

    /// Kept codes must be those that the KV cache would give now, whatever wrote
    /// to it since. A pass encodes the tile of 128 positions that it starts in
    /// afresh, so what is written before it has to reach into an earlier one. The
    /// rings hold less than a restored conversation, whose codes must therefore be
    /// those it was saved with.
    #[test]
    #[ignore = "requires the 30B checkpoint and exclusive GPU access"]
    fn history_codes_follow_every_write_to_the_kv_cache() -> Result<()> {
        const TILE: usize = 128;
        let mut rig = Rig::load(512)?;
        let mut stale = Vec::new();
        let mut check = |rig: &mut Rig, write: &'static str| -> Result<()> {
            let kept = rig.probe()?;
            rig.slot.sequence.forget_codes();
            if kept != rig.probe()? {
                stale.push(write);
            }
            Ok(())
        };
        let long = rig.text(0, 71 * TILE - 3)?;
        rig.run(&long)?;
        check(&mut rig, "prompt")?;
        let mut cache = HostCache::new(4 << 30);
        rig.keep(&mut cache, &long, false);
        rig.slot.sequence.position = long.ids.len() - 1;
        let expected = rig.probe()?;
        rig.slot.sequence.position = long.ids.len();

        let mut tree = Tree::new(6000);
        for (row, token) in (1..16).zip(6001..) {
            tree.push(row / 2, token);
        }
        rig.model.verify(&mut rig.slot.sequence, &tree)?;
        rig.model
            .keep(&mut rig.slot.sequence, 0, &[0, 1, 3, 7, 15])?;
        check(&mut rig, "tree walk")?;
        rig.slot.sequence.position = long.ids.len();
        while !rig.slot.sequence.position.is_multiple_of(TILE) {
            rig.model.step(&mut rig.slot.sequence, 5000, None, false)?;
        }
        check(&mut rig, "single tokens")?;

        // Longer than the first text, so that its codes cover every position that
        // the restored one reads.
        let mut other = rig.text(700, 9500)?;
        rig.slot.sequence.position = 6001;
        let rows = &other.ids[..700];
        rig.model.prefill(
            &mut rig.slot.sequence,
            rows,
            &vec![None; rows.len()],
            || false,
        )?;
        check(&mut rig, "rewind")?;
        rig.slot.sequence.position = 0;
        rig.run(&other)?;
        check(&mut rig, "other prompt")?;

        let (index, tokens) = cache.find(&rig.model, &long).unwrap();
        assert_eq!(tokens, long.ids.len() - 1);
        cache.restore(&rig.model, &mut rig.slot, index, tokens)?;
        let restored = rig.probe()? == expected;
        // Only the rings come back whole when the texts share their beginning.
        other.ids = [&long.ids[..9000], &other.ids[9000..]].concat();
        rig.slot.sequence.position = 0;
        rig.run(&other)?;
        check(&mut rig, "common beginning")?;
        cache.restore(&rig.model, &mut rig.slot, index, tokens)?;
        let partly_restored = rig.probe()? == expected;
        assert_eq!((restored, partly_restored), (true, true));
        assert!(stale.is_empty(), "stale codes after {stale:?}");
        Ok(())
    }
    #[test]
    #[ignore = "requires the 30B checkpoint and exclusive GPU access"]
    fn a_copy_that_outlasts_a_pass_holds_the_next_one_back() -> Result<()> {
        const BATCH: usize = 512;
        const STALL: usize = 1 << 30;
        let mut rig = Rig::load(BATCH)?;
        let mut cache = HostCache::new(4 << 30);
        let kept = rig.text(0, 2 * BATCH + 1)?;
        let (logits, _) = rig.run(&kept)?;
        let started = cache.start_save(&rig.model, &rig.slot, kept.clone(), false, 0)?;
        // 8 GiB take the time of several passes, and the save queues up behind.
        // Few copies, as a full queue would make the CPU wait for them.
        let source = Buffer::zeros(STALL / 2)?;
        let host = Buffer::allocate(STALL, Storage::Pinned)?;
        for _ in 0..8 {
            rig.model.gpu.copy_aside(&source, 0, &host, 0, STALL / 2)?;
        }
        cache.finish_save(&rig.model.gpu, &rig.slot, started.unwrap())?;

        let other = rig.text(700, 4 * BATCH)?;
        rig.slot.rewind(0);
        rig.run(&other)?;
        let (index, tokens) = cache.find(&rig.model, &kept).unwrap();
        cache.restore(&rig.model, &mut rig.slot, index, tokens)?;
        assert!(rig.run(&kept)?.0 == logits, "a pass overwrote unsaved rows");
        Ok(())
    }

    #[test]
    #[ignore = "requires the 30B checkpoint and exclusive GPU access"]
    fn conversations_continue_after_rewinds_and_displacement() -> Result<()> {
        // Resuming where a cold run starts a batch repeats its arithmetic, so
        // the results must be equal to the bit.
        const BATCH: usize = 512;
        let mut rig = Rig::load(BATCH)?;
        let mut cache = HostCache::new(4 << 30);
        let long = rig.text(0, 38 * BATCH + 1)?;
        let expected = rig.run(&long)?;

        // The rings wrapped, but still hold the window of much earlier tokens.
        assert!(!rig.slot.sequence.can_resume(8 * BATCH));
        for position in [12 * BATCH, 36 * BATCH] {
            assert!(rig.slot.sequence.can_resume(position));
            let mut early = long.clone();
            early.ids.truncate(position + 300);
            rig.slot.sequence.position = position;
            // The drafter skipped the start of its window here, so its drafts
            // are not those of a cold run.
            let (continued, _) = rig.run(&early)?;
            rig.slot.sequence.position = 0;
            let (cold, _) = rig.run(&early)?;
            assert!(
                continued == cold,
                "logits differ after a rewind to {position}"
            );
            rig.slot.sequence.position = 0;
            rig.run(&long)?;
        }

        cache.prepare(&rig.model, &rig.slot, &long, usize::MAX);
        let prepared = cache.allocated;
        rig.keep(&mut cache, &long, false);
        assert_eq!(cache.allocated, prepared);
        let other = rig.text(700, 9000)?;
        rig.slot.sequence.position = 0;
        rig.run(&other)?;

        let (index, n) = cache.find(&rig.model, &long).unwrap();
        assert_eq!(n, long.ids.len() - 1);
        for tokens in [n, n - BATCH] {
            cache.restore(&rig.model, &mut rig.slot, index, tokens)?;
            let (logits, drafts) = rig.run(&long)?;
            assert!(
                logits == expected.0,
                "logits differ after restoring {tokens}"
            );
            assert_eq!(drafts, expected.1, "after restoring {tokens}");
            // Ruin the GPU's copy again.
            rig.slot.sequence.position = 0;
            rig.run(&other)?;
        }
        let mut distant = long.clone();
        distant.ids.truncate(9000);
        assert!(cache.find(&rig.model, &distant).is_none());
        Ok(())
    }

    #[test]
    #[ignore = "requires the 30B checkpoint and exclusive GPU access"]
    fn pages_copied_ahead_serve_only_the_text_they_came_from() -> Result<()> {
        const BATCH: usize = 512;
        const COMMON: usize = 3 * PAGE_TOKENS;
        let mut rig = Rig::load(BATCH)?;
        let mut cache = HostCache::new(4 << 30);
        let long = rig.text(0, 38 * BATCH + 1)?;
        let expected = rig.run(&long)?.0;
        let mut other = rig.text(700, 30 * BATCH)?;
        other.ids = [&long.ids[..COMMON], &other.ids[COMMON..]].concat();
        // Two pages at a time.
        let copy = |rig: &Rig, cache: &mut HostCache| {
            let copied = || cache.save_ahead(&rig.model, &rig.slot, 2);
            std::iter::repeat_with(copied)
                .take_while(|&more| more)
                .count()
        };

        rig.slot.sequence.position = 0;
        rig.run(&other)?;
        cache.prepare(&rig.model, &rig.slot, &other, usize::MAX);
        assert_eq!(copy(&rig, &mut cache), 4, "seven whole pages");
        assert!(cache.find(&rig.model, &other).is_none(), "it has no rings");

        rig.slot.sequence.position = COMMON;
        rig.run(&long)?;
        cache.prepare(&rig.model, &rig.slot, &long, usize::MAX);
        assert_eq!(copy(&rig, &mut cache), 3, "six pages after the common ones");
        rig.keep(&mut cache, &long, false);
        assert_eq!(cache.conversations.len(), 2, "one for each text");

        rig.slot.rewind(0);
        rig.run(&other)?;
        let (index, tokens) = cache.find(&rig.model, &long).unwrap();
        cache.restore(&rig.model, &mut rig.slot, index, tokens)?;
        assert!(rig.run(&long)?.0 == expected, "logits differ");
        Ok(())
    }

    #[test]
    #[ignore = "requires the 30B checkpoint and exclusive GPU access"]
    fn the_host_cache_shares_beginnings_and_drops_the_oldest() -> Result<()> {
        let mut rig = Rig::load(1024)?;
        let opening = rig.text(0, 6000)?;
        rig.run(&opening)?;
        let mut cache = HostCache::new(1 << 30);
        rig.keep(&mut cache, &opening, true);
        let alone = cache.allocated;
        let branch = |ids: Range<u32>| {
            let mut t = opening.clone();
            t.ids.extend(ids);
            t
        };
        let first = branch(1000..2000);
        rig.run(&first)?;
        rig.keep(&mut cache, &first, false);
        assert!(cache.allocated < 2 * alone);
        let grown = {
            let mut t = first.clone();
            t.ids.extend(5000..5100);
            t
        };
        rig.run(&grown)?;
        rig.keep(&mut cache, &grown, false);
        assert_eq!(cache.conversations.len(), 2, "the opening and one branch");
        for start in [3000, 7000, 11000, 15000] {
            rig.slot.sequence.position = opening.ids.len();
            let next = branch(start..start + 1000);
            rig.run(&next)?;
            rig.keep(&mut cache, &next, false);
            assert!(cache.allocated <= cache.limit);
            assert_eq!(cache.find(&rig.model, &next).unwrap().1, next.ids.len() - 1);
        }
        assert!(
            cache
                .find(&rig.model, &grown)
                .is_none_or(|(_, n)| n <= opening.ids.len())
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires the 30B checkpoint and exclusive GPU access"]
    fn exhausted_host_memory_displaces_conversations() -> Result<()> {
        let mut rig = Rig::load(1024)?;
        let texts = [(0, 6000), (700, 6000), (300, 14000)];
        let [first, second, long] = texts.map(|(skip, tokens)| rig.text(skip, tokens).unwrap());
        let mut cache = HostCache::new(4 << 30);
        let mut save = |cache: &mut HostCache, t: &Transcript| {
            rig.slot.sequence.position = 0;
            rig.run(t)?;
            rig.keep(cache, t, false);
            let found = cache.find(&rig.model, t);
            Ok::<_, anyhow::Error>(found.is_some_and(|(_, n)| n == t.ids.len() - 1))
        };
        assert!(save(&mut cache, &first)?);
        let pinned = cache.allocated;
        cache.pin = || anyhow::bail!("out of host memory");
        assert!(save(&mut cache, &second)?);
        assert_eq!((cache.allocated, cache.limit), (pinned, pinned));
        // A conversation that can never fit displaces nothing.
        assert!(!save(&mut cache, &long)?);
        assert_eq!(cache.conversations.len(), 1);
        let held = cache.conversations[0].global.len() + cache.conversations[0].rings.len();
        assert_eq!(held + cache.spare.len(), pinned);
        Ok(())
    }
}

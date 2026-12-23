//! Conversations displaced from the GPU, kept in pinned host memory.
//!
//! The GPU holds one conversation. When another one takes its place, its
//! global KV moves here in pages that conversations with a common prefix share,
//! together with the newest rows of every sliding ring, which is all that the
//! next token can read from them. Bringing 50K tokens back takes tens of
//! milliseconds; recomputing them takes seconds.

mod file;

use crate::{
    draft::Draft,
    gpu::{Access, Buffer, Gpu, Storage},
    messages::GeneratedCalls,
    model::Model,
    prompt::Transcript,
};
use anyhow::{Context, Result, ensure};
pub(crate) use file::CacheFile;
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, ops::Range, path::Path, rc::Rc};

/// Bytes of a host page. Global KV pages hold whole multiples of tokens.
const PAGE: usize = 16 << 20;
/// Tokens a restored conversation can step back, for a turn that the client
/// sends back in other words.
const MARGIN: usize = 1024;

/// A KV buffer whose slots are reused in turn, `width` elements each.
pub(crate) struct Rows<'a> {
    pub buffer: &'a Buffer,
    pub slots: usize,
    pub width: usize,
}

/// Lays the same token rows of several buffers out over host pages.
struct Layout<'a> {
    rows: Vec<Rows<'a>>,
    tokens_per_page: usize,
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
impl<'a> Layout<'a> {
    fn new(rows: Vec<Rows<'a>>) -> Self {
        let width: usize = rows.iter().map(|r| r.width).sum();
        Self {
            rows,
            tokens_per_page: PAGE / 2 / width.max(1),
        }
    }
    fn pages(&self, tokens: usize) -> usize {
        tokens.div_ceil(self.tokens_per_page)
    }
    /// `split` for all buffers of the layout.
    fn split(&self, tokens: Range<usize>, next: &Range<usize>) -> [Vec<Range<usize>>; 2] {
        let slots = self.rows.first().map_or(1, |r| r.slots);
        if self.rows.iter().all(|r| r.slots == slots) {
            split(tokens, slots, next)
        } else {
            [vec![tokens], Vec::new()]
        }
    }
    /// Copies tokens `range` between the GPU and `pages`, whose first row is
    /// token `origin`.
    fn copy(
        &self,
        gpu: &Gpu,
        range: Range<usize>,
        origin: usize,
        pages: &[Rc<Buffer>],
        direction: Direction,
    ) -> Result<()> {
        let per_page = self.tokens_per_page;
        let mut token = range.start;
        while token < range.end {
            let row = token - origin;
            let page = &pages[row / per_page];
            let end = range.end.min(origin + (row / per_page + 1) * per_page);
            let mut base = 0;
            for r in &self.rows {
                let mut at = token;
                while at < end {
                    let slot = at % r.slots;
                    let n = (end - at).min(r.slots - slot);
                    let host = base + ((at - origin) % per_page) * r.width;
                    let len = n * r.width;
                    match direction {
                        Direction::ToHost(When::Before) => {
                            gpu.copy(r.buffer, slot * r.width, page, host, len)?;
                        }
                        Direction::ToHost(When::Beside) => {
                            gpu.copy_aside(r.buffer, slot * r.width, page, host, len)?;
                        }
                        Direction::ToGpu => gpu.copy(page, host, r.buffer, slot * r.width, len)?,
                    }
                    at += n;
                }
                base += per_page * r.width;
            }
            token = end;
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
    global: Vec<Page>,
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
    fn position(&self) -> usize {
        self.transcript.ids.len()
    }
    fn can_resume(&self, position: usize, window: usize) -> bool {
        (position + 1).saturating_sub(window) >= self.first
    }
    fn with_pages<T>(&self, mut page: impl FnMut(&Page) -> T) -> Conversation<T> {
        Conversation {
            transcript: self.transcript.clone(),
            global: self.global.iter().map(&mut page).collect(),
            rings: self.rings.iter().map(&mut page).collect(),
            first: self.first,
            draft_first: self.draft_first,
            shared: self.shared,
            used: self.used,
        }
    }
}
/// A conversation on its way to the host, and its tokens that are still on the
/// GPU only.
struct Move {
    conversation: Conversation,
    global: Vec<Range<usize>>,
    rings: Vec<Range<usize>>,
}

pub(crate) struct HostCache {
    pin: fn() -> Result<Buffer>,
    conversations: Vec<Conversation>,
    moving: Option<Move>,
    spare: Vec<Rc<Buffer>>,
    allocated: usize,
    limit: usize,
    clock: u64,
}

fn global<'a>(model: &'a Model, access: Access) -> Layout<'a> {
    Layout::new(model.global_kv(access).collect())
}
fn rings<'a>(model: &'a Model, draft: Option<&'a Draft>, access: Access) -> Layout<'a> {
    Layout::new(
        model
            .sliding_kv(access)
            .chain(draft.into_iter().flat_map(Draft::context_kv))
            .collect(),
    )
}

impl HostCache {
    pub fn new(bytes: usize) -> Self {
        Self {
            pin: || Buffer::allocate(PAGE, Storage::Pinned),
            conversations: Vec::new(),
            moving: None,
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
    /// `checkpoints`.
    pub fn file(
        path: &Path,
        checkpoints: &[&Path],
        model: &Model,
        draft: Option<&Draft>,
    ) -> Result<CacheFile> {
        let layouts = [
            global(model, Access::Read),
            rings(model, draft, Access::Read),
        ];
        let layouts = layouts.map(|l| l.rows.iter().map(|r| (r.slots, r.width)).collect());
        CacheFile::new(path, checkpoints, layouts)
    }
    /// Writes all conversations to `file`, with the tool calls they contain.
    pub fn store(&mut self, gpu: &Gpu, file: &CacheFile, calls: &GeneratedCalls) -> Result<()> {
        if self.conversations.is_empty() {
            return Ok(());
        }
        gpu.sync()?;
        let mut pages = Vec::new();
        let mut numbers = HashMap::new();
        let mut number = |page: &Rc<Buffer>| {
            *numbers.entry(Rc::as_ptr(page)).or_insert_with(|| {
                pages.push(page.clone());
                pages.len() - 1
            })
        };
        let conversations = self.conversations.iter().map(|c| c.with_pages(&mut number));
        let conversations = conversations.collect();
        file.write(pages.iter().map(|p| p.host()), conversations, calls.clone())?;
        tracing::info!(
            pages = pages.len(),
            "conversations written to the cache file"
        );
        Ok(())
    }
    /// Fills the empty cache from `file` and returns the tool calls in it.
    pub fn open(&mut self, file: &CacheFile) -> Result<GeneratedCalls> {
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
            .map(|c| c.with_pages(|&n| pages[n].clone()))
            .collect();
        self.clock = self.conversations.iter().map(|c| c.used).max().unwrap_or(0);
        self.allocated = count;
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
    /// Whole pages of the saved conversation that shares the longest beginning
    /// with `transcript`.
    fn shared_pages(&self, transcript: &Transcript, tokens_per_page: usize) -> &[Rc<Buffer>] {
        self.conversations
            .iter()
            .map(|c| (c, c.transcript.common(transcript) / tokens_per_page))
            .max_by_key(|&(_, pages)| pages)
            .map_or(&[], |(c, pages)| &c.global[..pages])
    }
    /// Adds a free page unless `count` are free or the limit is reached. The
    /// limit drops to what the host has if it runs out first.
    fn allocate(&mut self, count: usize) -> bool {
        if self.spare.len() >= count || self.allocated >= self.limit {
            return false;
        }
        match (self.pin)() {
            Ok(page) => {
                self.spare.push(Rc::new(page));
                self.allocated += 1;
                true
            }
            Err(error) => {
                let pages = self.allocated;
                tracing::warn!(%error, pages, "no more host memory for conversations");
                self.limit = self.allocated;
                false
            }
        }
    }
    /// Allocates one of the pages that saving `transcript` will need. Pinning
    /// memory takes longer than the copy itself, so the server does it while the
    /// GPU reads a prompt and between requests. False when nothing is left to
    /// allocate.
    pub fn prepare(
        &mut self,
        model: &Model,
        draft: Option<&Draft>,
        transcript: &Transcript,
    ) -> bool {
        let tokens = transcript.ids.len();
        let global = global(model, Access::Read);
        let shared = self.shared_pages(transcript, global.tokens_per_page).len();
        let ring_tokens = tokens.min(model.config.sliding_window + MARGIN);
        let ring_pages = rings(model, draft, Access::Read).pages(ring_tokens);
        if global.pages(tokens) + ring_pages > self.limit {
            return false;
        }
        self.allocate(global.pages(tokens) - shared + ring_pages)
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

    /// Keeps the conversation on the GPU, whose KV holds `transcript`, in place
    /// of its own earlier states. `draft` is the loaded drafter, whether or not
    /// it saw the conversation.
    ///
    /// Only copies what a prompt pass at `next` overwrites. `finish` must follow
    /// before any other pass, and can run next to that one.
    pub fn save(
        &mut self,
        model: &Model,
        draft: Option<&Draft>,
        transcript: Transcript,
        shared: bool,
        next: usize,
    ) {
        self.finish(model, draft);
        if let Err(error) = self.try_save(model, draft, transcript, shared, next) {
            tracing::warn!(%error, "conversation not saved to host memory");
        }
    }
    /// Copies the rest of the conversation that `save` began with.
    pub fn finish(&mut self, model: &Model, draft: Option<&Draft>) {
        let Some(Move {
            conversation: c,
            global: tokens,
            rings: recent,
        }) = self.moving.take()
        else {
            return;
        };
        let gpu = &model.gpu;
        let beside = Direction::ToHost(When::Beside);
        let (global, rings) = (
            global(model, Access::Read),
            rings(model, draft, Access::Read),
        );
        let copied = tokens
            .into_iter()
            .try_for_each(|t| global.copy(gpu, t, 0, &c.global, beside))
            .and_then(|()| {
                let mut recent = recent.into_iter();
                recent.try_for_each(|t| rings.copy(gpu, t, c.first, &c.rings, beside))
            });
        match copied {
            Ok(()) => self.conversations.push(c),
            Err(error) => {
                tracing::warn!(%error, "conversation not saved to host memory");
                self.recycle(c.global.into_iter().chain(c.rings));
            }
        }
    }
    fn try_save(
        &mut self,
        model: &Model,
        draft: Option<&Draft>,
        transcript: Transcript,
        shared: bool,
        next: usize,
    ) -> Result<()> {
        let tokens = transcript.ids.len();
        ensure!(
            tokens == model.position,
            "transcript differs from the KV cache"
        );
        let window = model.config.sliding_window;
        let global = global(model, Access::Read);
        let rings = rings(model, draft, Access::Read);
        let first = model
            .oldest_ring_token()
            .max((tokens + 1).saturating_sub(window + MARGIN));
        let ring_pages = rings.pages(tokens - first);
        let common: Vec<usize> = self.transcripts().map(|t| t.common(&transcript)).collect();
        if let Some(i) = (0..common.len())
            .find(|&i| common[i] == tokens && self.conversations[i].can_resume(tokens, window))
        {
            self.touch(i);
            self.conversations[i].shared |= shared;
            return Ok(());
        }
        while self.prepare(model, draft, &transcript) {}
        if global.pages(tokens) + ring_pages > self.limit {
            tracing::debug!(tokens, "conversation exceeds the host cache");
            return Ok(());
        }
        let mut pages = self
            .shared_pages(&transcript, global.tokens_per_page)
            .to_vec();
        for i in (0..common.len()).rev() {
            let c = &self.conversations[i];
            if common[i] == c.position() && !c.shared {
                self.release(i);
            }
        }
        let copied = pages.len() * global.tokens_per_page;
        let mut ring_pages = self.take(global.pages(tokens) - pages.len() + ring_pages)?;
        pages.extend(ring_pages.drain(..global.pages(tokens) - pages.len()));
        let gpu = &model.gpu;
        let next = next..next + model.pass_rows();
        let [taken, kept] = global.split(copied..tokens, &next);
        let [recent_taken, recent_kept] = rings.split(first..tokens, &next);
        let before = Direction::ToHost(When::Before);
        // The free pages may still receive an earlier conversation.
        let copy = gpu
            .wait_aside()
            .and_then(|()| {
                let mut taken = taken.into_iter();
                taken.try_for_each(|t| global.copy(gpu, t, 0, &pages, before))
            })
            .and_then(|()| {
                let mut recent = recent_taken.into_iter();
                recent.try_for_each(|t| rings.copy(gpu, t, first, &ring_pages, before))
            })
            .and_then(|()| gpu.open_aside());
        if copy.is_err() {
            self.recycle(pages.into_iter().chain(ring_pages));
            return copy;
        }
        self.clock += 1;
        self.moving = Some(Move {
            conversation: Conversation {
                transcript,
                global: pages,
                rings: ring_pages,
                first,
                draft_first: draft.map_or(tokens, |d| d.oldest_context(tokens).max(first)),
                shared,
                used: self.clock,
            },
            global: kept,
            rings: recent_kept,
        });
        tracing::info!(
            tokens,
            copied_tokens = tokens - copied,
            conversations = self.conversations.len() + 1,
            mebibytes = (self.allocated - self.spare.len()) * (PAGE >> 20),
            "conversation saved to host memory"
        );
        Ok(())
    }
    fn touch(&mut self, index: usize) {
        self.clock += 1;
        self.conversations[index].used = self.clock;
    }

    /// Puts the first `tokens` tokens of a conversation from `find` back on the
    /// GPU, whose KV holds `live`.
    pub fn restore(
        &mut self,
        model: &mut Model,
        draft: Option<&mut Draft>,
        index: usize,
        tokens: usize,
        live: &Transcript,
    ) -> Result<()> {
        self.finish(model, draft.as_deref());
        model.gpu.wait_aside()?;
        self.touch(index);
        let c = &self.conversations[index];
        ensure!(
            c.can_resume(tokens, model.config.sliding_window),
            "the cached rings start after the window of token {tokens}"
        );
        let present = c.transcript.common(live).min(tokens);
        // A failed copy must not leave a sequence that mixes both.
        model.position = 0;
        global(model, Access::WriteFrom(present)).copy(
            &model.gpu,
            present..tokens,
            0,
            &c.global,
            Direction::ToGpu,
        )?;
        rings(model, draft.as_deref(), Access::WriteFrom(c.first)).copy(
            &model.gpu,
            c.first..c.position(),
            c.first,
            &c.rings,
            Direction::ToGpu,
        )?;
        model.resume_from(tokens, c.first);
        if let Some(draft) = draft {
            draft.resume_from(tokens, c.draft_first);
        }
        Ok(())
    }
}

/// GPU tests: `cargo test --release cache -- --ignored --test-threads=1`.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{model::TAPS, prompt::Prompt, speculative::Tree};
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
            model.keep_history_codes()?;
            Ok(Self {
                model,
                draft,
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
        fn run(&mut self, t: &Transcript) -> Result<(Vec<f32>, crate::speculative::Tree)> {
            let ids = &t.ids[self.model.position..];
            let draft = &mut self.draft;
            let logits = self.model.prefill_observed(
                ids,
                &vec![None; ids.len()],
                || false,
                |model, rows| draft.observe_prompt(model, rows, t.ids.len()),
            )?;
            let greedy = crate::sampling::Sampler::new(0., 1., 1, 0);
            Ok((logits, self.draft.propose(&self.model, 42, &greedy)?))
        }
        fn keep(&self, cache: &mut HostCache, t: &Transcript, shared: bool) {
            let (model, draft) = (&self.model, Some(&self.draft));
            cache.save(model, draft, t.clone(), shared, 0);
            cache.finish(model, draft);
        }
    }

    /// Taps of a pass that reads codes in every layer. It leaves rows behind that
    /// the next pass has to overwrite.
    fn probe(model: &mut Model) -> Result<Vec<u8>> {
        let drafts: Vec<u32> = (1000..1031).collect();
        let tree = Tree::chain(999, &drafts);
        model.verify(&tree)?;
        let (taps, rows) = model.draft_features();
        let bytes = rows * TAPS.len() * model.config.hidden_size * 2;
        let taps = taps.read(bytes)?;
        model.keep(&[])?;
        Ok(taps)
    }

    /// Kept codes must be those that the KV cache would give now, whatever wrote
    /// to it since. A pass encodes the tile of 128 positions that it starts in
    /// afresh, so what is written before it has to reach into an earlier one.
    #[test]
    #[ignore = "requires the 30B checkpoint and exclusive GPU access"]
    fn history_codes_follow_every_write_to_the_kv_cache() -> Result<()> {
        let mut rig = Rig::load(512)?;
        let mut stale = Vec::new();
        let mut check = |model: &mut Model, write: &'static str| -> Result<()> {
            if probe(model)? != model.without_history_codes(probe)? {
                stale.push(write);
            }
            Ok(())
        };
        const TILE: usize = 128;
        let long = rig.text(0, 71 * TILE - 3)?;
        rig.run(&long)?;
        check(&mut rig.model, "prompt")?;
        let mut cache = HostCache::new(4 << 30);
        rig.keep(&mut cache, &long, false);

        let mut tree = Tree::new(6000);
        for row in 1..16 {
            tree.push(row / 2, 6000 + row as u32);
        }
        rig.model.verify(&tree)?;
        rig.model.keep(&[0, 1, 3, 7, 15])?;
        check(&mut rig.model, "tree walk")?;
        rig.model.position = long.ids.len();
        while !rig.model.position.is_multiple_of(TILE) {
            rig.model.step(5000, None, false)?;
        }
        check(&mut rig.model, "single tokens")?;

        // Longer than the first text, so that its codes cover every position that
        // the restored one reads.
        let mut other = rig.text(700, 9500)?;
        rig.model.position = 6001;
        let rows = &other.ids[..700];
        rig.model.prefill(rows, &vec![None; rows.len()], || false)?;
        check(&mut rig.model, "rewind")?;
        rig.model.position = 0;
        rig.run(&other)?;
        check(&mut rig.model, "other prompt")?;

        let (index, tokens) = cache.find(&rig.model, &long).unwrap();
        cache.restore(&mut rig.model, Some(&mut rig.draft), index, tokens, &other)?;
        check(&mut rig.model, "restore")?;
        // Only the rings come back whole when the texts share their beginning.
        other.ids = [&long.ids[..9000], &other.ids[9000..]].concat();
        rig.model.position = 0;
        rig.run(&other)?;
        check(&mut rig.model, "common beginning")?;
        cache.restore(&mut rig.model, Some(&mut rig.draft), index, tokens, &other)?;
        check(&mut rig.model, "partial restore")?;
        assert!(stale.is_empty(), "stale codes after {stale:?}");
        Ok(())
    }
    #[test]
    #[ignore = "requires the 30B checkpoint and exclusive GPU access"]
    fn a_copy_that_outlasts_a_pass_holds_the_next_one_back() -> Result<()> {
        const BATCH: usize = 512;
        let mut rig = Rig::load(BATCH)?;
        let mut cache = HostCache::new(4 << 30);
        let kept = rig.text(0, 2 * BATCH + 1)?;
        let (logits, _) = rig.run(&kept)?;
        cache.save(&rig.model, Some(&rig.draft), kept.clone(), false, 0);
        // 8 GiB take the time of several passes, and the save queues up behind.
        // Few copies, as a full queue would make the CPU wait for them.
        const STALL: usize = 1 << 30;
        let source = Buffer::zeros(STALL / 2)?;
        let host = Buffer::allocate(STALL, Storage::Pinned)?;
        for _ in 0..8 {
            rig.model.gpu.copy_aside(&source, 0, &host, 0, STALL / 2)?;
        }
        cache.finish(&rig.model, Some(&rig.draft));

        let other = rig.text(700, 4 * BATCH)?;
        rig.model.position = 0;
        rig.draft.rewind(0);
        rig.run(&other)?;
        let (index, tokens) = cache.find(&rig.model, &kept).unwrap();
        cache.restore(&mut rig.model, Some(&mut rig.draft), index, tokens, &other)?;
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
        assert!(!rig.model.can_resume(8 * BATCH));
        for position in [12 * BATCH, 36 * BATCH] {
            assert!(rig.model.can_resume(position));
            let mut early = long.clone();
            early.ids.truncate(position + 300);
            rig.model.position = position;
            // The drafter skipped the start of its window here, so its drafts
            // are not those of a cold run.
            let (continued, _) = rig.run(&early)?;
            rig.model.position = 0;
            let (cold, _) = rig.run(&early)?;
            assert!(
                continued == cold,
                "logits differ after a rewind to {position}"
            );
            rig.model.position = 0;
            rig.run(&long)?;
        }

        while cache.prepare(&rig.model, Some(&rig.draft), &long) {}
        let prepared = cache.allocated;
        rig.keep(&mut cache, &long, false);
        assert_eq!(cache.allocated, prepared);
        let other = rig.text(700, 9000)?;
        rig.model.position = 0;
        rig.run(&other)?;

        let (index, n) = cache.find(&rig.model, &long).unwrap();
        assert_eq!(n, long.ids.len() - 1);
        for tokens in [n, n - BATCH] {
            cache.restore(&mut rig.model, Some(&mut rig.draft), index, tokens, &other)?;
            let (logits, drafts) = rig.run(&long)?;
            assert!(
                logits == expected.0,
                "logits differ after restoring {tokens}"
            );
            assert_eq!(drafts, expected.1, "after restoring {tokens}");
            // Ruin the GPU's copy again.
            rig.model.position = 0;
            rig.run(&other)?;
        }
        let mut distant = long.clone();
        distant.ids.truncate(9000);
        assert!(cache.find(&rig.model, &distant).is_none());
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
        let branch = |ids: std::ops::Range<u32>| {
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
            rig.model.position = opening.ids.len();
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
            rig.model.position = 0;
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

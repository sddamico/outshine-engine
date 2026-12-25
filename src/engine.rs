//! Runs requests on the GPU, several at a time.
//!
//! Every step encodes a part of an image or a video, reads one chunk of one prompt and then
//! takes one round of all replies together, so media and long prompts slow running replies
//! down without stopping them.

mod schedule;
mod turn;

use crate::{
    cache::{CacheFile, HostCache},
    checkpoint::Checkpoint,
    copy::Text,
    draft::Draft,
    gpu::{self, PAGE_TOKENS, PagePool},
    media::{Attachments, Features, Library},
    messages::{self, GeneratedCalls},
    model::{MemoryMode, Model, Next, VERIFY_ROWS},
    prompt::{Escapes, Prompt, Transcript},
    reasoning::ReasoningGuard,
    sampling::Sampler,
    slot::Slot,
    speculative::{self, BLOCK, End, Lane},
    vision::{Pass, Vision},
};
use anyhow::{Context, Result, ensure};
use schedule::{Pace, Readers, Unread};
use serde_json::{Value, json};
use std::{
    collections::{HashSet, VecDeque},
    path::PathBuf,
    sync::mpsc::{self, RecvTimeoutError, TryRecvError},
    time::{Duration, Instant},
};
use tokio::sync::{mpsc::Sender, oneshot};
use turn::Turn;

pub struct Settings {
    pub root: PathBuf,
    /// Most tokens of one conversation.
    pub context: usize,
    /// Conversations that run at the same time.
    pub conversations: usize,
    /// Tokens that the conversations on the GPU can have together.
    pub shared_context: usize,
    pub prefill_chunk: usize,
    /// `DFlash2` checkpoint; without one every token takes a full pass.
    pub draft_root: Option<PathBuf>,
    pub seed: Option<u64>,
    pub memory_mode: MemoryMode,
    pub reasoning_guard: bool,
    /// Bytes of host memory for conversations displaced from the GPU.
    pub host_cache: usize,
    /// Keeps the host cache from one run to the next.
    pub cache_file: Option<PathBuf>,
    pub escapes: Escapes,
}

pub struct Job {
    pub prepared: messages::Prepared,
    /// The media of `prepared`.
    pub attachments: Attachments,
    /// When the server got the request.
    pub received: Instant,
    pub count_only: bool,
    /// Learns whether the request is accepted.
    pub ready: oneshot::Sender<Result<(), Refusal>>,
    pub events: Sender<Value>,
}

/// Why the engine does not accept a request.
pub enum Refusal {
    /// The request cannot be answered.
    Invalid(String),
    /// The GPU, a file or a program failed, for which the client is not to blame.
    Failed(String),
}
impl From<anyhow::Error> for Refusal {
    fn from(error: anyhow::Error) -> Self {
        let text = format!("{error:#}");
        if error.is::<gpu::Failure>() || error.is::<std::io::Error>() {
            Self::Failed(text)
        } else {
            Self::Invalid(text)
        }
    }
}

/// A request whose media the encoder has not seen to the end.
struct Arrival {
    job: Job,
    /// The pair of frames that the encoder is at.
    pass: Option<Pass>,
}

/// A slot and what the engine does with it.
struct Seat {
    slot: Slot,
    /// The request that runs on it.
    turn: Option<Turn>,
    /// Tokens it holds pages for while the request runs.
    reserved: usize,
    /// Where the reply to the last request starts.
    reply: usize,
    /// Media of the last request, which the next one usually repeats.
    features: Features,
    /// The tokens of the last speculative request, which the next one usually extends.
    text: Text,
    /// When its last request started or ended, in requests.
    used: u64,
}
impl Seat {
    /// Tokens of the prompt still to be read.
    fn unread(&self) -> Option<usize> {
        let turn = self.turn.as_ref().filter(|turn| turn.reply.is_none())?;
        Some(turn.prompt.ids.len() - self.slot.sequence.position)
    }
    fn replies(&self) -> bool {
        self.turn.as_ref().is_some_and(|turn| turn.reply.is_some())
    }
    const fn worth_saving(&self) -> bool {
        self.slot.live.ids.len() >= WORTH_SAVING
    }
    /// Whether `prompt` goes on with this conversation. A client that rewords the last
    /// question or drops its reply does not need either again.
    fn goes_on_with(&self, prompt: &Transcript) -> bool {
        let rewording = WORTH_SAVING.min(self.reply / 2);
        !self.worth_saving() || self.slot.live.common(prompt) + rewording >= self.reply
    }
    /// Pages whose contents it needs, or that its request has a claim to.
    fn needed_pages(&self) -> usize {
        let tokens = match &self.turn {
            Some(_) => self.reserved.max(self.slot.sequence.position),
            None => self.slot.live.ids.len(),
        };
        tokens.div_ceil(PAGE_TOKENS)
    }
}

pub struct Engine {
    reasoning_guard: bool,
    /// The configured seed, advanced by every request: a retried turn draws
    /// new noise, and a restarted server repeats its requests.
    seed: Option<u64>,
    model: Model,
    prompt: Prompt,
    vision: Option<Vision>,
    library: Library,
    root: PathBuf,
    pool: PagePool,
    seats: Vec<Seat>,
    /// Requests with media to encode, the next one first.
    arriving: VecDeque<Arrival>,
    /// Accepted requests without a slot, in the order they came.
    waiting: VecDeque<Turn>,
    clock: u64,
    host_cache: HostCache,
    cache_file: Option<CacheFile>,
    tool_calls: GeneratedCalls,
    draft: Option<Draft>,
    /// Whether a copy of the head still waits for free GPU memory.
    heads_missing: bool,
    /// Whether a request failed since the GPU was last known to work.
    failed: bool,
    readers: Readers,
    pace: Pace,
    totals: speculative::Stats,
}
/// Fewer tokens than this are cheaper to compute again than to keep.
const WORTH_SAVING: usize = 1024;
/// Host pages pinned during each pass of a prompt that another one follows, for
/// its conversation. Pinning one takes 1 ms, and a full pass 60 ms or more.
const PAGES_PER_PASS: usize = 8;
/// Pages of codes copied to host memory before the idle engine looks for a request
/// again. They take 5 ms.
const PAGES_AT_ONCE: usize = 8;
/// How long the engine waits for the next turn before it copies the rest of the
/// conversations to host memory. The copy would hold that turn up by 20 ms.
const QUIET: Duration = Duration::from_millis(200);
/// How long the encoder can hold up replies and prompts at a time. A layer that starts
/// before runs to its end.
const ENCODER_SHARE: Duration = Duration::from_millis(50);
/// Requests that wait for a slot, such as those of parallel subagents.
pub const QUEUE: usize = 32;
/// Events that wait for a client to read them, about a minute of a fast reply. One that
/// falls further behind loses its reply.
pub const EVENTS: usize = 16 << 10;
/// Reply tokens for which a request has pages before it starts. A longer reply takes
/// what others leave.
const REPLY_ROOM: usize = 32 << 10;
/// Replies that one verify pass can carry with a full draft tree each.
const LANES: usize = VERIFY_ROWS / (2 * BLOCK);
/// Tokens a reply without drafts gets while others wait for the GPU.
const BURST: usize = 16;

/// Where the beginning of a prompt can come from.
#[derive(Clone, Copy)]
enum Origin {
    /// So many tokens of what its slot holds, which can be none.
    Slot(usize),
    /// So many tokens of what the slot of another seat holds.
    Other(usize, usize),
    /// A conversation in the host cache. The slot of this seat has the codes of so many
    /// of its tokens.
    Host(usize, usize),
}

/// Whether a waiting request can start.
enum Place {
    /// On this seat, from there.
    Seat(usize, Origin),
    /// Another request is reading a beginning that both share.
    AfterSharedPrompt,
    /// Not before another request ends.
    Full,
}

/// Fits the copies of the head that speed drafting and verification up. False if one
/// has no room.
fn screen_heads(draft: &mut Draft, model: &mut Model) -> Result<bool> {
    Ok(draft.screen_head(model)? && model.screen_head()?)
}

impl Engine {
    /// Adds what it encodes to `library`.
    pub fn load(settings: &Settings, library: Library) -> Result<Self> {
        let Settings {
            root,
            memory_mode,
            conversations,
            ..
        } = settings;
        ensure!(*conversations > 0, "no conversation can run");
        ensure!(
            settings.shared_context >= settings.context,
            "the shared context is smaller than the context of one conversation"
        );
        // The weights take a while, so what else can be missing has to show before.
        let prompt = Prompt::with_escapes(root, settings.escapes)?;
        if let Some(draft_root) = &settings.draft_root {
            Checkpoint::open(draft_root)?;
            ensure!(
                settings.prefill_chunk.min(settings.context) >= VERIFY_ROWS,
                "DFlash2 needs a prefill chunk and a context of at least {VERIFY_ROWS} tokens"
            );
        }
        let mut model =
            Model::load_with_storage(root, settings.context, settings.prefill_chunk, *memory_mode)?;
        model.share_rings(*conversations);
        let mut draft = match &settings.draft_root {
            Some(draft_root) => {
                model.enable_dflash()?;
                let draft = Draft::load(draft_root, &model)?;
                tracing::info!(path = %draft_root.display(), "DFlash2 draft loaded");
                Some(draft)
            }
            None => None,
        };
        let pool = PagePool::new(settings.shared_context)?;
        let seat = |_| -> Result<Seat> {
            Ok(Seat {
                slot: Slot::new(&model, draft.as_ref(), &pool)?,
                turn: None,
                reserved: 0,
                reply: 0,
                features: Vec::new(),
                text: Text::default(),
                used: 0,
            })
        };
        let seats = (0..*conversations)
            .map(seat)
            .collect::<Result<Vec<_>>>()
            .context("no GPU memory for the conversations")?;
        let mut heads_missing = false;
        if matches!(memory_mode, MemoryMode::Device) {
            match &mut draft {
                None => model.cache_decode_weights()?,
                Some(draft) => {
                    heads_missing = !screen_heads(draft, &mut model)?;
                    if heads_missing {
                        tracing::warn!(
                            "replies are slower: too little GPU memory is free for copies of the head"
                        );
                    }
                }
            }
        }
        let checkpoints = std::iter::once(root).chain(&settings.draft_root);
        let checkpoints: Vec<_> = checkpoints.map(PathBuf::as_path).collect();
        let cache_file = settings.cache_file.as_ref();
        let cache_file = cache_file
            .map(|path| HostCache::file(path, &checkpoints, &seats[0].slot))
            .transpose()?;
        let mut engine = Self {
            reasoning_guard: settings.reasoning_guard,
            seed: settings.seed,
            model,
            prompt,
            vision: None,
            library,
            root: root.clone(),
            pool,
            seats,
            arriving: VecDeque::new(),
            waiting: VecDeque::new(),
            clock: 0,
            host_cache: HostCache::new(settings.host_cache),
            cache_file,
            tool_calls: GeneratedCalls::default(),
            draft,
            heads_missing,
            failed: false,
            readers: Readers::default(),
            pace: Pace::default(),
            totals: speculative::Stats::default(),
        };
        engine.open_cache();
        Ok(engine)
    }
    fn open_cache(&mut self) {
        let Some(file) = &mut self.cache_file else {
            return;
        };
        match self.host_cache.open(file) {
            Ok(calls) => self.tool_calls = calls,
            Err(error) => tracing::warn!(%error, "starting without the cache file"),
        }
    }
    /// Writes the cache file for the next run, with the conversations on the GPU.
    fn store_cache(&mut self) {
        let Some(file) = &mut self.cache_file else {
            return;
        };
        for Seat { slot, .. } in self.seats.iter().filter(|seat| seat.worth_saving()) {
            let (live, end) = (slot.live.clone(), slot.live.ids.len());
            self.host_cache.save(&self.model, slot, live, false, end);
        }
        let stored = self
            .host_cache
            .store(&self.model.gpu, file, &self.tool_calls);
        if let Err(error) = stored {
            tracing::warn!(%error, "cache file not written");
        }
    }

    /// Runs requests until no more can come. Fails once the GPU accepts no more work.
    pub fn run(self, jobs: &mpsc::Receiver<Job>) -> Result<()> {
        // The end of the process frees its memory sooner.
        let mut engine = std::mem::ManuallyDrop::new(self);
        while engine.accept_jobs(jobs)? {
            engine.step();
        }
        engine.store_cache();
        Ok(())
    }
    /// After some errors CUDA fails every call until the process ends.
    fn check_gpu(&mut self) -> Result<()> {
        if std::mem::take(&mut self.failed) {
            self.model.gpu.sync().context("the GPU stopped working")?;
        }
        Ok(())
    }
    fn is_idle(&self) -> bool {
        let seated = self.seats.iter().any(|seat| seat.turn.is_some());
        self.arriving.is_empty() && self.waiting.is_empty() && !seated
    }
    /// Accepts the requests that came, or waits for one when there is nothing to do.
    /// False once nothing is left to do.
    fn accept_jobs(&mut self, jobs: &mpsc::Receiver<Job>) -> Result<bool> {
        self.check_gpu()?;
        while self.is_idle() {
            match self.next_job(jobs)? {
                Some(job) => self.accept(job),
                None => return Ok(false),
            }
            self.check_gpu()?;
        }
        while self.arriving.len() + self.waiting.len() < QUEUE
            && let Ok(job) = jobs.try_recv()
        {
            self.accept(job);
        }
        Ok(true)
    }
    /// Waits for a request. Meanwhile it copies the conversations to host memory, so
    /// that others can displace them at once.
    fn next_job(&mut self, jobs: &mpsc::Receiver<Job>) -> Result<Option<Job>> {
        // Each seat gets one turn, as those that do not fit the host cache together
        // displace each other.
        let mut seat = 0;
        while seat < self.seats.len() {
            match jobs.try_recv() {
                Ok(job) => return Ok(Some(job)),
                Err(TryRecvError::Disconnected) => return Ok(None),
                Err(TryRecvError::Empty) if self.back_up_part(seat) => {}
                Err(TryRecvError::Empty) => seat += 1,
            }
        }
        match jobs.recv_timeout(QUIET) {
            Err(RecvTimeoutError::Timeout) => {
                let start = Instant::now();
                self.back_up();
                self.retry_heads();
                self.failed = true;
                self.check_gpu()?;
                tracing::debug!(took = ?start.elapsed(), "conversations backed up");
                Ok(jobs.recv().ok())
            }
            job => Ok(job.ok()),
        }
    }
    /// Fits the copies of the head that had no room so far.
    fn retry_heads(&mut self) {
        let Some(draft) = self.draft.as_mut().filter(|_| self.heads_missing) else {
            return;
        };
        match screen_heads(draft, &mut self.model) {
            Ok(complete) => self.heads_missing = !complete,
            Err(error) => tracing::warn!(%error, "no copy of the head"),
        }
    }
    /// Copies a few pages of the conversation on `seat` to host memory. False when only
    /// `back_up` can go on.
    fn back_up_part(&mut self, seat: usize) -> bool {
        let seat = &self.seats[seat];
        let host_cache = &mut self.host_cache;
        seat.worth_saving() && host_cache.save_ahead(&self.model, &seat.slot, PAGES_AT_ONCE)
    }
    fn back_up(&mut self) {
        for seat in self.seats.iter().filter(|seat| seat.worth_saving()) {
            let slot = &seat.slot;
            // A long reply pushes the window of its question out of the rings. If
            // the client then drops the reply, only an earlier copy leads back.
            let question = seat.reply.saturating_sub(WORTH_SAVING);
            if slot.sequence.can_resume(question) {
                let (live, end) = (slot.live.clone(), slot.live.ids.len());
                self.host_cache.save(&self.model, slot, live, false, end);
            }
        }
    }

    fn accept(&mut self, job: Job) {
        match job.attachments.features() {
            Some(features) => self.admit(job, features),
            None => self.arriving.push_back(Arrival { job, pass: None }),
        }
    }
    fn refuse(&mut self, ready: oneshot::Sender<Result<(), Refusal>>, error: anyhow::Error) {
        self.failed = true;
        // A client that hung up does not need the answer.
        let _ = ready.send(Err(error.into()));
    }
    /// Answers a request for a count, and has any other wait for a slot.
    fn admit(&mut self, job: Job, features: Features) {
        let Job {
            mut prepared,
            received,
            ready,
            events,
            count_only,
            ..
        } = job;
        if ready.is_closed() {
            return;
        }
        self.tool_calls.restore(&mut prepared.messages);
        let reply = match prepared.generation.max_tokens {
            _ if count_only => 0,
            tokens => tokens.unwrap_or(1),
        };
        let limit = self.model.max_context;
        let prompt = self.transcribe(&prepared, &features).and_then(|prompt| {
            let tokens = prompt.ids.len().checked_add(reply);
            ensure!(
                tokens.is_some_and(|n| n <= limit),
                "prompt plus max_tokens exceeds context limit {limit}"
            );
            Ok(prompt)
        });
        let prompt = match prompt {
            Ok(prompt) => prompt,
            Err(error) => return self.refuse(ready, error),
        };
        if ready.send(Ok(())).is_err() {
            return;
        }
        let input_tokens = prompt.ids.len();
        if count_only {
            let count = json!({"type":"result","message":{"input_tokens":input_tokens}});
            let _ = events.try_send(count);
            return;
        }
        let request = prepared.generation;
        let turn = self.sampler(&request).and_then(|sampler| {
            let speculative = self.draft.is_some() && sampler.can_verify();
            let budget = request.max_tokens.unwrap_or(limit - input_tokens);
            Turn::open(
                events,
                request,
                (prompt, features),
                sampler,
                speculative,
                budget,
                received,
            )
        });
        match turn {
            Ok(turn) => self.waiting.push_back(turn),
            Err(error) => tracing::warn!(%error, "request cancelled"),
        }
    }
    fn sampler(&mut self, request: &messages::Generation) -> Result<Sampler> {
        let next = |seed: &mut u64| std::mem::replace(seed, seed.wrapping_add(1));
        let seed = self.seed.as_mut().map_or_else(messages::random, next);
        let mut sampler = Sampler::new(request.temperature, request.top_p, request.top_k, seed);
        if self.reasoning_guard && !sampler.greedy() {
            sampler.guard = Some(ReasoningGuard::new(&self.prompt)?);
        }
        Ok(sampler)
    }
    /// Encodes media of the first request that has any, and has it wait for a slot once all
    /// are encoded. Requests take turns with each pair of frames.
    fn encode_next(&mut self) {
        let Some(mut arrival) = self.arriving.pop_front() else {
            return;
        };
        if arrival.job.ready.is_closed() {
            return;
        }
        match self.encode(&mut arrival) {
            Ok(Some(features)) => self.admit(arrival.job, features),
            Ok(None) if arrival.pass.is_some() => self.arriving.push_front(arrival),
            Ok(None) => self.arriving.push_back(arrival),
            Err(error) => self.refuse(arrival.job.ready, error),
        }
    }
    /// Encodes for `ENCODER_SHARE`, or to the end of a pair of frames. Returns the features
    /// once there are all.
    fn encode(&mut self, arrival: &mut Arrival) -> Result<Option<Features>> {
        let start = Instant::now();
        let vision = if let Some(vision) = &mut self.vision {
            vision
        } else {
            self.model.release_decode_caches();
            tracing::info!("loading vision encoder");
            self.vision
                .insert(Vision::load(&self.root, &self.model.gpu)?)
        };
        let Arrival { job, pass } = arrival;
        let gpu = &self.model.gpu;
        while job.attachments.encode(pass, &self.library, vision, gpu)? {
            gpu.sync()?;
            if pass.is_none() || start.elapsed() >= ENCODER_SHARE {
                return Ok(None);
            }
        }
        Ok(job.attachments.features())
    }
    fn transcribe(&self, prepared: &messages::Prepared, features: &Features) -> Result<Transcript> {
        let start = Instant::now();
        let mut rendered =
            self.prompt
                .render(&prepared.messages, &prepared.tools, prepared.effort)?;
        let render = start.elapsed();
        let mut offset = 0;
        for (_, feature) in features {
            let marker = feature.media.token();
            let index = rendered
                .get(offset..)
                .and_then(|rest| rest.find(marker))
                .context("media placeholder missing")?
                + offset;
            rendered.replace_range(index..index + marker.len(), &feature.replacement);
            offset = index + feature.replacement.len();
        }
        let live = self.seats.iter().map(|seat| &seat.slot.live);
        let known = live.chain(self.host_cache.transcripts());
        let mut transcript = self.prompt.transcribe(&rendered, known)?;
        let mut placeholders = (0..transcript.ids.len())
            .filter(|&i| self.prompt.is_placeholder(transcript.ids[i]))
            .collect::<Vec<_>>()
            .into_iter();
        for (hash, feature) in features {
            let first = placeholders.next().context("missing media token")?;
            transcript.add_media(first, *hash);
            for _ in 1..feature.embeddings.len() {
                placeholders.next().context("missing media embedding")?;
            }
        }
        ensure!(placeholders.next().is_none(), "unused media embeddings");
        tracing::debug!(bytes = rendered.len(), ?render, all = ?start.elapsed(), "prompt transcribed");
        Ok(transcript)
    }

    /// A share of the encoder, one chunk of a prompt, then one round of all replies.
    fn step(&mut self) {
        self.encode_next();
        self.waiting.retain(|turn| !turn.abandoned());
        for i in 0..self.seats.len() {
            let turn = self.seats[i].turn.as_ref();
            if turn.is_some_and(Turn::abandoned) {
                self.end(i, Err(anyhow::anyhow!("client disconnected")));
            }
        }
        self.start_waiting();
        if let Some(i) = self.next_to_read() {
            match self.read_chunk(i) {
                Ok(None) => {}
                Ok(Some(token)) => self.begin_reply(i, token),
                Err(error) => self.fail(i, &error),
            }
        }
        self.reply();
    }

    /// Starts the waiting requests that find room, in the order they came.
    fn start_waiting(&mut self) {
        let mut i = 0;
        while let Some(turn) = self.waiting.get(i) {
            match self.place(&turn.prompt, turn.budget) {
                Place::Seat(seat, origin) => {
                    if let Some(turn) = self.waiting.remove(i)
                        && let Err(error) = self.start(seat, origin, turn)
                    {
                        self.fail(seat, &error);
                    }
                }
                Place::AfterSharedPrompt => i += 1,
                Place::Full => return,
            }
        }
    }
    fn place(&self, prompt: &Transcript, budget: usize) -> Place {
        let idle = || (0..self.seats.len()).filter(|&i| self.seats[i].turn.is_none());
        if idle().next().is_none() {
            return Place::Full;
        }
        if self.is_reading_shared(prompt) {
            return Place::AfterSharedPrompt;
        }
        // Its own conversation, or what was not used for longest.
        let own = idle()
            .filter(|&i| self.seats[i].goes_on_with(prompt))
            .map(|i| (self.seats[i].slot.resident(prompt), i))
            .filter(|&(tokens, _)| tokens > 0)
            .max();
        let oldest = idle().min_by_key(|&i| (self.seats[i].worth_saving(), self.seats[i].used));
        let Some(seat) = own.map(|(_, i)| i).or(oldest) else {
            return Place::Full;
        };
        let origin = self.origin(seat, prompt);
        let (holder, kept) = match origin {
            Origin::Slot(tokens) => (seat, tokens),
            Origin::Other(holder, tokens) | Origin::Host(holder, tokens) => (holder, tokens),
        };
        let reserved = self.reservation(prompt.ids.len(), budget);
        if !self.fits(seat, (holder, kept), reserved) {
            return Place::Full;
        }
        Place::Seat(seat, origin)
    }
    /// What saves the most of `prompt` for a request on `seat`.
    fn origin(&self, seat: usize, prompt: &Transcript) -> Origin {
        let slots = self.seats.iter().map(|seat| &seat.slot).enumerate();
        let in_place = self.seats[seat].slot.resident(prompt);
        let others = slots.clone().filter(|&(i, _)| i != seat);
        let others = others.map(|(i, slot)| (slot.resident(prompt), i));
        let (on_gpu, other) = others.max().unwrap_or((0, seat));
        let stored = self.host_cache.find(&self.model, prompt);
        let on_host = stored.map_or(0, |(_, tokens)| tokens);
        if on_gpu.max(on_host) < in_place + WORTH_SAVING {
            return Origin::Slot(in_place);
        }
        if on_gpu >= on_host {
            return Origin::Other(other, on_gpu);
        }
        // The rings of a slot do not reach back as far as its pages.
        let coded = slots.map(|(i, slot)| {
            let tokens = slot.live.common(prompt).min(slot.sequence.coded());
            (tokens.min(on_host), i == seat, i)
        });
        let (coded, _, holder) = coded.max().unwrap_or((0, true, seat));
        Origin::Host(holder, coded)
    }
    /// Whether a request is still reading a beginning of `prompt` that nothing else
    /// holds.
    fn is_reading_shared(&self, prompt: &Transcript) -> bool {
        let seats = || self.seats.iter().enumerate();
        let stored = self.host_cache.find(&self.model, prompt);
        let stored = stored.map_or(0, |(_, tokens)| tokens);
        seats()
            .filter(|(_, seat)| seat.unread().is_some())
            .any(|(i, reader)| {
                let common = reader.slot.live.common(prompt).min(prompt.ids.len() - 1);
                let others = seats().filter(|&(other, _)| other != i);
                let resident = others.map(|(_, seat)| seat.slot.resident(prompt)).max();
                common > reader.slot.sequence.position
                    && common >= resident.unwrap_or(0).max(stored) + WORTH_SAVING
            })
    }
    /// Tokens for which a request has pages from the start: its prompt, its reply and
    /// the drafts after that.
    fn reservation(&self, prompt: usize, budget: usize) -> usize {
        (prompt + budget.min(REPLY_ROOM) + VERIFY_ROWS).min(self.model.max_context)
    }
    /// Whether `seat` can have the pages of `tokens` tokens once idle conversations
    /// leave, if it holds those that the first `kept` tokens on the seat `holder` fill
    /// together with whoever has them.
    fn fits(&self, seat: usize, (holder, kept): (usize, usize), tokens: usize) -> bool {
        let sequence = &self.seats[holder].slot.sequence;
        let kept = kept.min(sequence.coded()) / PAGE_TOKENS;
        let kept: HashSet<u16> = sequence.pages().take(kept).collect();
        let others = self.seats.iter().enumerate().filter(|&(i, _)| i != seat);
        let running = others.filter(|(_, other)| other.turn.is_some());
        let claimed: HashSet<u16> = running
            .flat_map(|(_, other)| other.slot.sequence.pages().take(other.needed_pages()))
            .collect();
        claimed.difference(&kept).count() + tokens.div_ceil(PAGE_TOKENS) <= self.pool.size()
    }
    /// Frees the pages that `seat` lacks for `tokens` tokens: those that no conversation
    /// needs, then those of idle conversations, the least recently used first. False if
    /// there are not enough.
    fn make_room(&mut self, seat: usize, tokens: usize) -> Result<bool> {
        let lacks_room = |engine: &Self| {
            let sequence = &engine.seats[seat].slot.sequence;
            engine.pool.free() < sequence.lacking(tokens)
        };
        if !lacks_room(self) {
            return Ok(true);
        }
        let kept = self.seats[seat].slot.sequence.position;
        if !self.fits(seat, (seat, kept), tokens) {
            return Ok(false);
        }
        // Copies to the host may still read the pages.
        self.model.gpu.wait_aside()?;
        for (i, other) in self.seats.iter_mut().enumerate() {
            let needed = if i == seat {
                tokens
            } else {
                other.needed_pages() * PAGE_TOKENS
            };
            other.slot.sequence.release(needed);
        }
        while lacks_room(self) {
            let others = self.seats.iter().enumerate().filter(|&(i, other)| {
                i != seat && other.turn.is_none() && other.slot.sequence.pages().len() > 0
            });
            let oldest = others.min_by_key(|(_, other)| other.used);
            let (oldest, _) = oldest.context("the pool lost pages")?;
            let Seat { slot, .. } = &mut self.seats[oldest];
            let (live, end) = (slot.live.clone(), slot.live.ids.len());
            if end >= WORTH_SAVING {
                self.host_cache.save(&self.model, slot, live, false, end);
            }
            slot.clear(&self.model.gpu)?;
        }
        Ok(true)
    }

    /// Brings `seat` to the beginning of the prompt that `origin` has. A conversation
    /// that it displaces moves to host memory.
    fn start(&mut self, seat: usize, origin: Origin, mut turn: Turn) -> Result<()> {
        turn.started = Instant::now();
        self.clock += 1;
        let tokens = turn.prompt.ids.len();
        let reserved = self.reservation(tokens, turn.budget);
        let prompt = turn.prompt.clone();
        self.seats[seat].features.clone_from(&turn.features);
        self.seats[seat].turn = Some(turn);

        let (model, host_cache) = (&self.model, &mut self.host_cache);
        let displaced = &self.seats[seat];
        let slot = &displaced.slot;
        let (common, live_tokens) = (slot.live.common(&prompt), slot.live.ids.len());
        if common < live_tokens {
            let text = |t: &Transcript| {
                let end = t.ids.len().min(common + 32);
                self.prompt.decode(&t.ids[common..end])
            };
            tracing::debug!(common, live = ?text(&slot.live), prompt = ?text(&prompt), "conversations part");
        }
        let in_place = slot.resident(&prompt);
        if in_place < slot.sequence.position {
            // A copy to the host may still read what the next pass overwrites.
            model.gpu.wait_aside()?;
        }
        if !displaced.goes_on_with(&prompt) {
            host_cache.save(model, slot, slot.live.clone(), false, in_place);
        }
        let gpu = &model.gpu;
        match origin {
            Origin::Slot(tokens) => self.seats[seat].slot.rewind(tokens),
            Origin::Other(other, tokens) => {
                let [this, other] = self.seats.get_disjoint_mut([seat, other])?;
                this.slot.copy_from(gpu, &other.slot, tokens)?;
            }
            Origin::Host(holder, tokens) if holder == seat => {
                self.seats[seat].slot.keep_codes(gpu, tokens)?;
            }
            Origin::Host(holder, tokens) => {
                let [this, other] = self.seats.get_disjoint_mut([seat, holder])?;
                this.slot.share_codes(gpu, &other.slot, tokens)?;
            }
        }
        let (reused, source) = match origin {
            Origin::Slot(tokens) => (tokens, "slot"),
            Origin::Other(_, tokens) => (tokens, "other slot"),
            Origin::Host(..) => (self.restore(seat, &prompt, reserved)?, "host"),
        };
        let room = self.make_room(seat, reserved)?;
        ensure!(room, "no room for the conversation");
        tracing::info!(
            seat,
            prompt_tokens = tokens,
            live_tokens,
            common_tokens = common,
            reused_tokens = reused,
            source,
            "prompt cache"
        );
        // The system prompt and tools open every new conversation of a client, so
        // they are also kept on their own.
        let opening = self.prompt.first_message(&prompt.ids);
        let seat = &mut self.seats[seat];
        let turn = seat.turn.as_mut().context("the request is gone")?;
        turn.reused = reused;
        let read = prompt.ids[..reused].iter();
        turn.embedded = read.filter(|&&id| self.prompt.is_placeholder(id)).count();
        if opening >= WORTH_SAVING && reused < opening && opening < tokens {
            turn.opening = opening;
        }
        seat.slot.live = prompt;
        seat.slot.sequence.reserve(&self.model.gpu, reserved)?;
        (seat.reserved, seat.reply, seat.used) = (reserved, tokens, self.clock);
        Ok(())
    }
    /// Makes room for `reserved` tokens on `seat`, then brings it to what the host cache
    /// has of `prompt`. Returns how many tokens that is.
    fn restore(&mut self, seat: usize, prompt: &Transcript, reserved: usize) -> Result<usize> {
        loop {
            // What moved there to make room may have displaced what was found before.
            let stored = self.host_cache.find(&self.model, prompt);
            let slot = &mut self.seats[seat].slot;
            slot.sequence
                .keep_codes(stored.map_or(0, |(_, tokens)| tokens));
            if slot.sequence.lacking(reserved) > self.pool.free() {
                let room = self.make_room(seat, reserved)?;
                ensure!(room, "no room for the conversation");
                continue;
            }
            let Some((index, tokens)) = stored else {
                slot.rewind(0);
                return Ok(0);
            };
            self.host_cache.restore(&self.model, slot, index, tokens)?;
            return Ok(tokens);
        }
    }

    /// The seat whose prompt has its next chunk read.
    fn next_to_read(&mut self) -> Option<usize> {
        let seats = self.seats.iter().enumerate();
        let unread = seats.filter_map(|(i, seat)| {
            Some(Unread {
                seat: i,
                tokens: seat.unread()?,
                started: seat.used,
            })
        });
        self.readers.next(unread)
    }
    /// Whether replies, media or shorter prompts wait while the prompt on `seat` is read.
    fn holds_up_others(&self, seat: usize) -> bool {
        let unread = self.seats[seat].unread();
        let shorter = |other: &Seat| other.unread().is_some() && other.unread() < unread;
        let mut others = self.seats.iter();
        !self.arriving.is_empty() || others.any(|other| other.replies() || shorter(other))
    }
    /// Reads one chunk of a prompt, a shorter one if it holds up others. Returns the token
    /// after the prompt at its end.
    fn read_chunk(&mut self, seat: usize) -> Result<Option<u32>> {
        let start = self.seats[seat].slot.sequence.position;
        let most = self.model.pass_rows();
        if !self.holds_up_others(seat) {
            return self.read_tokens(seat, most);
        }
        // The last chunk may still run if no one waited for it.
        self.model.gpu.sync()?;
        let began = Instant::now();
        let next = self.read_tokens(seat, self.pace.tokens(start, most))?;
        self.model.gpu.sync()?;
        let (read, took) = (
            self.seats[seat].slot.sequence.position - start,
            began.elapsed(),
        );
        self.pace.learn(read, start, took);
        tracing::debug!(
            seat,
            tokens = read,
            history = start,
            ?took,
            "chunk read beside others"
        );
        Ok(next)
    }
    /// Reads up to `most` tokens of a prompt in one pass.
    fn read_tokens(&mut self, seat: usize, most: usize) -> Result<Option<u32>> {
        let (model, host_cache) = (&mut self.model, &mut self.host_cache);
        let Seat { slot, turn, .. } = &mut self.seats[seat];
        let turn = turn.as_mut().context("no request to read")?;
        let ids = &turn.prompt.ids;
        let start = slot.sequence.position;
        // The opening ends a chunk, as only the end of a sequence can be saved.
        let part = if start < turn.opening {
            turn.opening
        } else {
            ids.len()
        };
        let end = part.min(start + most);
        let embeddings = turn.features.iter().flat_map(|(_, f)| &f.embeddings);
        let mut embeddings = embeddings.skip(turn.embedded);
        let media: Vec<_> = ids[start..end]
            .iter()
            .map(|&id| {
                let embedding = self.prompt.is_placeholder(id).then(|| embeddings.next());
                embedding.flatten().map(Vec::as_slice)
            })
            .collect();
        let next = if end < ids.len() {
            Next::Tokens
        } else {
            Next::Logits
        };
        model.read(&mut slot.sequence, &ids[start..end], &media, next)?;
        turn.embedded += media.iter().flatten().count();
        if turn.speculative
            && let (Some(draft), Some(context)) = (&self.draft, &mut slot.context)
        {
            draft.observe_prompt(context, model, end, end - start, part)?;
        }
        if end == turn.opening {
            let mut opening = turn.prompt.clone();
            opening.truncate(end);
            host_cache.save(model, slot, opening, true, end);
        }
        if end < ids.len() {
            // Pinning would delay the answer after the last pass.
            host_cache.prepare(model, slot, &turn.prompt, PAGES_PER_PASS);
            return Ok(None);
        }
        let logits = model.last_logits(end - start)?;
        turn.sampler.sample(&logits).map(Some)
    }
    fn begin_reply(&mut self, seat: usize, token: u32) {
        let Seat { turn, text, .. } = &mut self.seats[seat];
        let Some(turn) = turn else { return };
        let mut text = std::mem::take(text);
        if turn.speculative {
            text.resume(&turn.prompt.ids);
        }
        let went = turn.reply(&self.prompt, text, token);
        self.go_on(seat, went);
    }

    /// One verify pass for every four speculative replies, and a few tokens for each
    /// of the others.
    fn reply(&mut self) {
        let replying: Vec<_> = (0..self.seats.len())
            .filter(|&i| self.seats[i].replies() && self.has_room(i))
            .collect();
        let (drafted, plain): (Vec<_>, Vec<_>) = replying.into_iter().partition(|&i| {
            let turn = self.seats[i].turn.as_ref();
            turn.is_some_and(|turn| turn.speculative)
        });
        for group in drafted.chunks(LANES) {
            self.round(group);
        }
        for i in plain {
            match self.burst(i) {
                Ok(went) => self.go_on(i, went),
                Err(error) => self.fail(i, &error),
            }
        }
    }
    /// Claims pages for the next tokens of the reply. It ends without them.
    fn has_room(&mut self, seat: usize) -> bool {
        let tokens = self.seats[seat].slot.sequence.position + VERIFY_ROWS;
        let tokens = tokens.min(self.model.max_context);
        match self.claim(seat, tokens) {
            Ok(true) => return true,
            Ok(false) => {
                tracing::warn!(seat, "other conversations leave no room for the reply");
                self.end(seat, Ok(End::Budget));
            }
            Err(error) => self.fail(seat, &error),
        }
        false
    }
    /// False if there are not enough pages. The other replies of the same step cannot
    /// take claimed ones.
    fn claim(&mut self, seat: usize, tokens: usize) -> Result<bool> {
        let room = self.make_room(seat, tokens)?;
        if room {
            let Seat { slot, reserved, .. } = &mut self.seats[seat];
            slot.sequence.reserve(&self.model.gpu, tokens)?;
            *reserved = tokens.max(*reserved);
        }
        Ok(room)
    }
    fn round(&mut self, seats: &[usize]) {
        let Some(draft) = &self.draft else { return };
        let chosen = self.seats.iter_mut().enumerate();
        let mut lanes: Vec<_> = chosen
            .filter(|(i, _)| seats.contains(i))
            .filter_map(|(_, seat)| {
                let turn = seat.turn.as_mut()?;
                Some(Lane {
                    sequence: &mut seat.slot.sequence,
                    context: seat.slot.context.as_mut()?,
                    reply: turn.reply.as_mut()?,
                    sampler: &mut turn.sampler,
                })
            })
            .collect();
        match speculative::round(&mut self.model, draft, &mut lanes) {
            Ok(rounds) => {
                for (&i, (round, walk)) in seats.iter().zip(&rounds) {
                    if let Some(turn) = &mut self.seats[i].turn {
                        let went = turn.advance(&self.prompt, round, walk);
                        self.go_on(i, went);
                    }
                }
            }
            Err(error) => seats.iter().for_each(|&i| self.fail(i, &error)),
        }
    }
    /// A few tokens of a reply without drafts. The outer error is the engine's.
    fn burst(&mut self, seat: usize) -> Result<Result<Option<End>>> {
        let Seat { slot, turn, .. } = &mut self.seats[seat];
        let turn = turn.as_mut().context("no request to answer")?;
        let reply = turn.reply.as_ref().context("the prompt is not read")?;
        let (anchor, tokens) = (reply.anchor(), BURST.min(reply.remaining()));
        if turn.sampler.greedy() {
            // The first token is the anchor again.
            let next = self
                .model
                .greedy_tokens(&mut slot.sequence, anchor, tokens + 1);
            for token in next.skip(1) {
                let went = turn.emit_token(&self.prompt, token?);
                if !matches!(went, Ok(None)) {
                    return Ok(went);
                }
            }
            return Ok(Ok(None));
        }
        let mut token = anchor;
        for _ in 0..tokens {
            let logits = self.model.step(&mut slot.sequence, token, None, true)?;
            token = turn.sampler.sample(&logits.context("missing logits")?)?;
            let went = turn.emit_token(&self.prompt, token);
            if !matches!(went, Ok(None)) {
                return Ok(went);
            }
        }
        Ok(Ok(None))
    }

    /// Ends the request if its reply came to an end.
    fn go_on(&mut self, seat: usize, went: Result<Option<End>>) {
        match went {
            Ok(None) => {}
            Ok(Some(end)) => self.end(seat, Ok(end)),
            Err(error) => self.end(seat, Err(error)),
        }
    }
    /// Ends the request on `seat` and keeps everything computed, also after a
    /// malformed or an interrupted reply.
    fn end(&mut self, seat: usize, ended: Result<End>) {
        let Seat {
            slot,
            turn,
            text,
            used,
            reply,
            ..
        } = &mut self.seats[seat];
        let Some(mut turn) = turn.take() else { return };
        self.clock += 1;
        *used = self.clock;
        let closed = ended.and_then(|end| turn.close(end, &mut self.tool_calls));
        let kept = turn.append_reply(&self.prompt, &mut slot.live);
        slot.settle();
        // A client that hangs up before its prompt is read comes back for the rest.
        *reply = slot.live.ids.len().min(*reply);
        if let Err(error) = closed.and(kept) {
            turn.fail(&error);
        }
        if turn.speculative {
            log_drafts(&turn.stats(), &mut self.totals);
        }
        if let Some(reply) = turn.reply {
            *text = reply.into_text();
        }
    }
    /// Ends the request on `seat` after an error that leaves nothing to rely on there.
    fn fail(&mut self, seat: usize, error: &anyhow::Error) {
        self.failed = true;
        let Seat { slot, turn, .. } = &mut self.seats[seat];
        if let Err(error) = slot.clear(&self.model.gpu) {
            tracing::error!(%error, seat, "slot not cleared");
        }
        if let Some(turn) = turn.take() {
            turn.fail(error);
        }
    }
}

fn log_drafts(stats: &speculative::Stats, totals: &mut speculative::Stats) {
    totals.add(stats);
    tracing::info!(
        verifies = stats.verifies,
        drafted = stats.drafted,
        accepted = stats.accepted,
        acceptance_rate = stats.acceptance_rate(),
        tokens_per_verify = stats.tokens_per_verify(),
        draft_seconds = stats.draft_seconds,
        verify_seconds = stats.verify_seconds,
        copied = stats.copied,
        copies_accepted = stats.copies_accepted,
        total_verifies = totals.verifies,
        total_acceptance_rate = totals.acceptance_rate(),
        total_tokens_per_verify = totals.tokens_per_verify(),
        "speculative decode"
    );
}

#[cfg(test)]
mod tests;

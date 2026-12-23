use crate::{
    cache::{CacheFile, HostCache},
    copy::Text,
    draft::Draft,
    messages::{self, GeneratedCalls, Output, Request},
    model::{MemoryMode, Model},
    prompt::{Escapes, Prompt, Transcript},
    reasoning::ReasoningGuard,
    responses,
    sampling::Sampler,
    speculative,
    vision::{MediaFeatures, Vision},
};
use anyhow::{Context, Result, ensure};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State, rejection::JsonRejection},
    http::StatusCode,
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
    routing::{get, post},
};
use base64::Engine as _;
use futures_util::{StreamExt, stream};
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    hash::{DefaultHasher, Hash, Hasher},
    net::SocketAddr,
    path::PathBuf,
    rc::Rc,
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc::{self, RecvTimeoutError, TryRecvError},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};
use tokio::{
    signal::unix::{SignalKind, signal},
    sync::{mpsc as async_mpsc, oneshot},
};
use tokio_stream::wrappers::ReceiverStream;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);
pub fn next_id() -> String {
    format!(
        "{:x}_{:x}",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    )
}
struct Job {
    prepared: messages::Prepared,
    count_only: bool,
    ready: oneshot::Sender<std::result::Result<(), String>>,
    events: async_mpsc::Sender<Value>,
}
#[derive(Clone)]
struct App {
    jobs: mpsc::SyncSender<Job>,
    default_temperature: f32,
}
fn error(status: StatusCode, message: impl ToString) -> Response {
    (status,Json(json!({"type":"error","error":{"type":if status==StatusCode::BAD_REQUEST{"invalid_request_error"}else{"api_error"},"message":message.to_string()}}))).into_response()
}

/// Returns the events of the request once the engine has accepted it.
async fn enqueue(
    app: &App,
    prepared: messages::Prepared,
    count_only: bool,
) -> std::result::Result<async_mpsc::Receiver<Value>, Box<Response>> {
    let (tx, rx) = async_mpsc::channel(64);
    let (ready_tx, ready_rx) = oneshot::channel();
    if app
        .jobs
        .try_send(Job {
            prepared,
            count_only,
            ready: ready_tx,
            events: tx,
        })
        .is_err()
    {
        return Err(Box::new(error(
            StatusCode::SERVICE_UNAVAILABLE,
            "inference queue is full",
        )));
    }
    match ready_rx.await {
        Ok(Ok(())) => Ok(rx),
        Ok(Err(e)) => Err(Box::new(error(StatusCode::BAD_REQUEST, e))),
        Err(_) => Err(Box::new(error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "inference worker unavailable",
        ))),
    }
}
fn sse(event: Value) -> std::result::Result<Event, Infallible> {
    Ok(Event::default()
        .event(event["type"].as_str().unwrap_or("error"))
        .data(event.to_string()))
}
async fn submit(
    app: App,
    payload: std::result::Result<Json<Request>, JsonRejection>,
    count_only: bool,
) -> Response {
    let request = match payload {
        Ok(Json(r)) => r,
        Err(e) => return error(StatusCode::BAD_REQUEST, e.body_text()),
    };
    let prepared = match request.prepare(app.default_temperature) {
        Ok(p) => p,
        Err(e) => return error(StatusCode::BAD_REQUEST, e),
    };
    let stream = prepared.generation.stream && !count_only;
    let mut rx = match enqueue(&app, prepared, count_only).await {
        Ok(rx) => rx,
        Err(refused) => return *refused,
    };
    if stream {
        return Sse::new(ReceiverStream::new(rx).map(sse))
            .keep_alive(KeepAlive::default())
            .into_response();
    }
    let mut response = None;
    while let Some(event) = rx.recv().await {
        match event["type"].as_str() {
            Some("result") => response = Some(event["message"].clone()),
            Some("error") => {
                return error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    event["error"]["message"]
                        .as_str()
                        .unwrap_or("inference failed"),
                );
            }
            _ => {}
        }
    }
    response
        .map(|r| Json(r).into_response())
        .unwrap_or_else(|| {
            error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "inference ended without a result",
            )
        })
}
async fn messages(
    State(app): State<App>,
    payload: std::result::Result<Json<Request>, JsonRejection>,
) -> Response {
    submit(app, payload, false).await
}
async fn responses(
    State(app): State<App>,
    payload: std::result::Result<Json<responses::Request>, JsonRejection>,
) -> Response {
    let request = match payload {
        Ok(Json(r)) => r,
        Err(e) => return error(StatusCode::BAD_REQUEST, e.body_text()),
    };
    let stream = request.stream;
    let translated = request.translate().and_then(|(request, translator)| {
        Ok((request.prepare(app.default_temperature)?, translator))
    });
    let (prepared, mut translator) = match translated {
        Ok(t) => t,
        Err(e) => return error(StatusCode::BAD_REQUEST, format!("{e:#}")),
    };
    let mut rx = match enqueue(&app, prepared, false).await {
        Ok(rx) => rx,
        Err(refused) => return *refused,
    };
    if stream {
        let events = ReceiverStream::new(rx)
            .flat_map(move |event| stream::iter(translator.events(&event)).map(sse));
        return Sse::new(events)
            .keep_alive(KeepAlive::default())
            .into_response();
    }
    while let Some(event) = rx.recv().await {
        translator.events(&event);
    }
    let response = translator.into_response();
    if response["status"] == "failed" {
        let message = response["error"]["message"].as_str();
        return error(
            StatusCode::INTERNAL_SERVER_ERROR,
            message.unwrap_or("inference failed"),
        );
    }
    Json(response).into_response()
}
async fn count(
    State(app): State<App>,
    payload: std::result::Result<Json<Value>, JsonRejection>,
) -> Response {
    let mut payload = match payload {
        Ok(Json(v)) => v,
        Err(e) => return error(StatusCode::BAD_REQUEST, e.body_text()),
    };
    let Some(object) = payload.as_object_mut() else {
        return error(StatusCode::BAD_REQUEST, "request must be an object");
    };
    object.insert("max_tokens".into(), json!(1));
    match serde_json::from_value(payload) {
        Ok(request) => submit(app, Ok(Json(request)), true).await,
        Err(e) => error(StatusCode::BAD_REQUEST, e),
    }
}

pub struct Settings {
    pub root: PathBuf,
    pub context: usize,
    pub address: SocketAddr,
    pub prefill_chunk: usize,
    /// DFlash2 checkpoint; without one every token takes a full pass.
    pub draft_root: Option<PathBuf>,
    pub seed: Option<u64>,
    pub memory_mode: MemoryMode,
    /// Temperature of requests that name none.
    pub temperature: f32,
    pub reasoning_guard: bool,
    /// Bytes of host memory for conversations displaced from the GPU.
    pub host_cache: usize,
    /// Keeps the host cache from one run to the next.
    pub cache_file: Option<PathBuf>,
    pub escapes: Escapes,
}

struct Engine {
    reasoning_guard: bool,
    /// The configured seed, advanced by every request: a retried turn draws
    /// new noise, and a restarted server repeats its requests.
    seed: Option<u64>,
    model: Model,
    prompt: Prompt,
    vision: Option<Vision>,
    /// Media of the last request, which the next one usually repeats.
    features: Vec<(u64, Rc<MediaFeatures>)>,
    root: PathBuf,
    /// The conversation in the model's KV cache.
    live: Transcript,
    /// Where the reply to the last request starts in `live`.
    reply: usize,
    host_cache: HostCache,
    cache_file: Option<CacheFile>,
    tool_calls: GeneratedCalls,
    draft: Option<Draft>,
    /// The tokens of the last speculative request, which the next one usually extends.
    text: Text,
    speculative_totals: speculative::Stats,
}
/// Fewer tokens than this are cheaper to compute again than to keep.
const WORTH_SAVING: usize = 1024;
/// Host pages pinned during each pass of a prompt that another one follows, for
/// its conversation. Pinning one takes 1 ms, and a full pass 60 ms or more.
const PAGES_PER_PASS: usize = 8;
/// How long the server waits for the next turn before it copies a conversation to
/// host memory. The copy would hold that turn up, by 60 ms at 131K tokens.
const QUIET: Duration = Duration::from_millis(200);
/// Requests that wait for the GPU, such as those of parallel subagents.
const QUEUE: usize = 32;
const IMAGE: u32 = 200092;
const VIDEO: u32 = 200091;
fn is_placeholder(token: u32) -> bool {
    matches!(token, IMAGE | VIDEO)
}
impl Engine {
    fn load(settings: &Settings) -> Result<Self> {
        let Settings {
            root, memory_mode, ..
        } = settings;
        let mut model =
            Model::load_with_storage(root, settings.context, settings.prefill_chunk, *memory_mode)?;
        let mut draft = match &settings.draft_root {
            Some(draft_root) => {
                model.enable_dflash()?;
                let draft = Draft::load(draft_root, &model)?;
                tracing::info!(path = %draft_root.display(), "DFlash2 draft loaded");
                Some(draft)
            }
            None => None,
        };
        if matches!(memory_mode, MemoryMode::Device) {
            match &mut draft {
                None => model.cache_decode_weights()?,
                Some(draft) => {
                    model.keep_history_codes()?;
                    draft.screen_head(&model)?;
                    model.screen_head()?;
                }
            }
        }
        let checkpoints: Vec<_> = std::iter::once(root).chain(&settings.draft_root).collect();
        let checkpoints: Vec<_> = checkpoints.into_iter().map(PathBuf::as_path).collect();
        let cache_file = settings.cache_file.as_ref();
        let cache_file = cache_file
            .map(|path| HostCache::file(path, &checkpoints, &model, draft.as_ref()))
            .transpose()?;
        let mut engine = Self {
            reasoning_guard: settings.reasoning_guard,
            seed: settings.seed,
            model,
            prompt: Prompt::with_escapes(root, settings.escapes)?,
            vision: None,
            root: root.clone(),
            features: Vec::new(),
            live: Transcript::default(),
            reply: 0,
            host_cache: HostCache::new(settings.host_cache),
            cache_file,
            tool_calls: GeneratedCalls::default(),
            draft,
            text: Text::default(),
            speculative_totals: speculative::Stats::default(),
        };
        engine.open_cache();
        Ok(engine)
    }
    fn open_cache(&mut self) {
        let Some(file) = &self.cache_file else {
            return;
        };
        match self.host_cache.open(file) {
            Ok(calls) => self.tool_calls = calls,
            Err(error) => tracing::warn!(%error, "starting without the cache file"),
        }
    }
    /// Writes the cache file for the next run, with the live conversation.
    fn store_cache(&mut self) {
        let Some(file) = &self.cache_file else {
            return;
        };
        let (model, draft, live) = (&self.model, self.draft.as_ref(), self.live.clone());
        let end = live.ids.len();
        if end >= WORTH_SAVING {
            self.host_cache.save(model, draft, live, false, end);
            self.host_cache.finish(model, draft);
        }
        if let Err(error) = self.host_cache.store(&model.gpu, file, &self.tool_calls) {
            tracing::warn!(%error, "cache file not written");
        }
    }
    fn media(&mut self, prepared: &messages::Prepared) -> Result<()> {
        let mut features = Vec::new();
        for (video, source) in &prepared.media {
            let mut hasher = DefaultHasher::new();
            (video, &source.data).hash(&mut hasher);
            let hash = hasher.finish();
            if let Some((_, known)) = self.features.iter().find(|(h, _)| *h == hash) {
                features.push((hash, known.clone()));
                continue;
            }
            let data = base64::engine::general_purpose::STANDARD
                .decode(&source.data)
                .context("invalid media base64")?;
            if self.vision.is_none() {
                self.model.release_decode_caches();
                tracing::info!("loading vision encoder");
                self.vision = Some(Vision::load(&self.root, &self.model.gpu)?);
            }
            let vision = self.vision.as_ref().unwrap();
            let encoded = if *video {
                crate::video::encode(vision, &self.model.gpu, &data, self.model.max_context)?
            } else {
                vision.image(&self.model.gpu, &data)?
            };
            features.push((hash, Rc::new(encoded)));
        }
        self.features = features;
        Ok(())
    }
    fn transcribe(&mut self, prepared: &messages::Prepared) -> Result<Transcript> {
        let mut rendered =
            self.prompt
                .render(&prepared.messages, &prepared.tools, prepared.effort)?;
        self.media(prepared)?;
        let mut offset = 0;
        for (_, feature) in &self.features {
            let marker = if feature.token == IMAGE {
                "<|patch|>"
            } else {
                "<|video|>"
            };
            let index = rendered[offset..]
                .find(marker)
                .context("media placeholder missing")?
                + offset;
            rendered.replace_range(index..index + marker.len(), &feature.replacement);
            offset = index + feature.replacement.len();
        }
        let known = std::iter::once(&self.live).chain(self.host_cache.transcripts());
        let mut transcript = self.prompt.transcribe(&rendered, known)?;
        let mut placeholders = (0..transcript.ids.len())
            .filter(|&i| is_placeholder(transcript.ids[i]))
            .collect::<Vec<_>>()
            .into_iter();
        for (hash, feature) in &self.features {
            let first = placeholders.next().context("missing media token")?;
            transcript.add_media(first, *hash);
            for _ in 1..feature.embeddings.len() {
                placeholders.next();
            }
        }
        Ok(transcript)
    }
    /// Waits for a request. Meanwhile it copies the live conversation to host
    /// memory, so that another one can displace it at once.
    fn next_job(&mut self, jobs: &mpsc::Receiver<Job>) -> Option<Job> {
        loop {
            match jobs.try_recv() {
                Ok(job) => return Some(job),
                Err(TryRecvError::Disconnected) => return None,
                Err(TryRecvError::Empty) => {
                    let draft = self.draft.as_ref();
                    if !self.host_cache.prepare(&self.model, draft, &self.live) {
                        break;
                    }
                }
            }
        }
        match jobs.recv_timeout(QUIET) {
            Err(RecvTimeoutError::Timeout) => {
                self.back_up();
                jobs.recv().ok()
            }
            job => job.ok(),
        }
    }
    fn back_up(&mut self) {
        let (model, draft) = (&self.model, self.draft.as_ref());
        // A long reply pushes the window of its question out of the rings. If
        // the client then drops the reply, only an earlier copy leads back.
        let question = self.reply.saturating_sub(WORTH_SAVING);
        if self.live.ids.len() >= WORTH_SAVING && model.can_resume(question) {
            let end = self.live.ids.len();
            self.host_cache
                .save(model, draft, self.live.clone(), false, end);
            self.host_cache.finish(model, draft);
        }
    }
    /// Brings the KV cache to the longest known beginning of `prompt` and
    /// returns its length. Conversations it displaces move to host memory.
    fn resume(&mut self, prompt: &Transcript) -> Result<usize> {
        let common = self.live.common(prompt);
        let live_tokens = self.live.ids.len();
        if common < live_tokens {
            let text = |t: &Transcript| {
                let end = t.ids.len().min(common + 32);
                self.prompt.decode(&t.ids[common..end])
            };
            tracing::debug!(common, live = ?text(&self.live), prompt = ?text(prompt), "conversations part");
        }
        // A client that rewords the last question or drops its reply does not
        // need either again.
        let abandoned = common + WORTH_SAVING < self.reply;
        let mut resident = common.min(prompt.ids.len() - 1);
        if !self.model.can_resume(resident) {
            resident = 0;
        }
        if abandoned {
            let (draft, live) = (self.draft.as_ref(), self.live.clone());
            self.host_cache
                .save(&self.model, draft, live, false, resident);
        }
        let mut from_host = false;
        match self.host_cache.find(&self.model, prompt) {
            Some((stored, tokens)) if tokens > resident => {
                from_host = true;
                self.host_cache.restore(
                    &mut self.model,
                    self.draft.as_mut(),
                    stored,
                    tokens,
                    &self.live,
                )?;
                resident = tokens;
            }
            _ => self.model.position = resident,
        }
        if let Some(draft) = &mut self.draft {
            draft.rewind(resident);
        }
        tracing::info!(
            prompt_tokens = prompt.ids.len(),
            live_tokens,
            common_tokens = common,
            reused_tokens = resident,
            from_host,
            "prompt cache"
        );
        Ok(resident)
    }
    /// Computes the rest of the prompt and returns the logits after it. The
    /// system prompt and tools open every new conversation of a client, so
    /// their KV is also kept on its own.
    fn prefill(
        &mut self,
        prompt: &Transcript,
        speculative: bool,
        cancelled: impl Fn() -> bool,
    ) -> Result<Vec<f32>> {
        let features = self.features.clone();
        let mut embeddings = features.iter().flat_map(|(_, f)| &f.embeddings);
        let media = prompt
            .ids
            .iter()
            .map(|&token| {
                is_placeholder(token)
                    .then(|| embeddings.next().map(Vec::as_slice))
                    .map(|e| e.context("missing media embedding"))
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        ensure!(embeddings.next().is_none(), "unused media embeddings");
        let run = |this: &mut Self, end: usize| {
            let rows = this.model.position..end;
            let (ids, media) = (&prompt.ids[rows.clone()], &media[rows]);
            let (draft, host_cache) = (&mut this.draft, &mut this.host_cache);
            let observe = |model: &Model, rows: usize| {
                if let Some(draft) = draft.as_mut().filter(|_| speculative) {
                    draft.observe_prompt(model, rows, end)?;
                }
                // The rest of the displaced conversation copies next to the pass.
                host_cache.finish(model, draft.as_ref());
                // Pinning would delay the answer after the last pass.
                if model.position < end {
                    (0..PAGES_PER_PASS)
                        .take_while(|_| host_cache.prepare(model, draft.as_ref(), prompt))
                        .for_each(drop);
                }
                Ok(())
            };
            this.model.prefill_observed(ids, media, &cancelled, observe)
        };
        let opening = self.prompt.first_message(&prompt.ids);
        if opening >= WORTH_SAVING && self.model.position < opening && opening < prompt.ids.len() {
            run(self, opening)?;
            let mut transcript = prompt.clone();
            transcript.truncate(opening);
            let draft = self.draft.as_ref();
            self.host_cache
                .save(&self.model, draft, transcript, true, opening);
        }
        run(self, prompt.ids.len())
    }
    /// Makes `prompt` the live conversation. Returns how many of its tokens were
    /// already computed, and the logits after it.
    fn read(
        &mut self,
        prompt: &Transcript,
        speculative: bool,
        cancelled: impl Fn() -> bool,
    ) -> Result<(usize, Vec<f32>)> {
        let reused = self.resume(prompt)?;
        self.reply = prompt.ids.len();
        self.live = prompt.clone();
        let logits = self.prefill(prompt, speculative, cancelled);
        // A cancelled prompt may not have come to this.
        self.host_cache.finish(&self.model, self.draft.as_ref());
        Ok((reused, logits?))
    }
    /// Cuts the live conversation to what both the KV cache and the transcript
    /// hold of it.
    fn settle(&mut self) {
        self.live.truncate(self.model.position);
        self.model.position = self.live.ids.len();
    }
    fn execute(&mut self, job: Job) -> Result<()> {
        let Job {
            mut prepared,
            ready,
            events,
            count_only,
        } = job;
        let started = Instant::now();
        self.tool_calls.restore(&mut prepared.messages);
        let prompt = self.transcribe(&prepared).and_then(|prompt| {
            let reply = if count_only {
                0
            } else {
                prepared.generation.max_tokens.unwrap_or(1)
            };
            ensure!(
                prompt
                    .ids
                    .len()
                    .checked_add(reply)
                    .is_some_and(|n| n <= self.model.max_context),
                "prompt plus max_tokens exceeds context limit {}",
                self.model.max_context
            );
            Ok(prompt)
        });
        let prompt = match prompt {
            Ok(v) => v,
            Err(e) => {
                let _ = ready.send(Err(e.to_string()));
                return Ok(());
            }
        };
        let input_tokens = prompt.ids.len();
        if ready.send(Ok(())).is_err() {
            return Ok(());
        }
        let mut emit = |value: Value| -> Result<()> {
            events.blocking_send(value).context("client disconnected")
        };
        if count_only {
            emit(json!({"type":"result","message":{"input_tokens":input_tokens}}))?;
            return Ok(());
        }
        let id = format!("msg_{}", next_id());
        emit(
            json!({"type":"message_start","message":{"id":id,"type":"message","role":"assistant","content":[],"model":messages::MODEL,"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":input_tokens,"output_tokens":0}}}),
        )?;
        let request = prepared.generation;
        let max_tokens = request
            .max_tokens
            .unwrap_or(self.model.max_context - input_tokens);
        let temperature = request.temperature;
        let mut output = Output::new(request.stream, request.reasoning);
        let mut malformed = false;
        let run = (|| -> Result<_> {
            let seed = match &mut self.seed {
                Some(seed) => std::mem::replace(seed, seed.wrapping_add(1)),
                None => u64::from_le_bytes({
                    use std::io::Read;
                    let mut bytes = [0; 8];
                    std::fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
                    bytes
                }),
            };
            let mut sampler = Sampler::new(temperature, request.top_p, request.top_k, seed);
            if self.reasoning_guard && !sampler.greedy() {
                sampler.guard = Some(ReasoningGuard::new(&self.prompt)?);
            }
            let speculative = self.draft.is_some() && sampler.can_verify();
            let (reused, logits) = self.read(&prompt, speculative, || events.is_closed())?;
            let prefill_seconds = started.elapsed().as_secs_f64();
            let mut feed = |token| {
                let fed = output.feed(
                    token,
                    &self.prompt,
                    &request.tools,
                    &request.stop_sequences,
                    &mut emit,
                );
                malformed = fed.is_err();
                fed
            };
            let mut token = sampler.sample(&logits)?;
            let mut stats = speculative::Stats::default();
            let (count, done) = match self.draft.as_mut().filter(|_| speculative) {
                Some(draft) => {
                    self.text.resume(&prompt.ids);
                    let decoded = speculative::decode(
                        &mut self.model,
                        draft,
                        &mut self.text,
                        token,
                        max_tokens,
                        &mut sampler,
                        || events.is_closed(),
                        feed,
                    )?;
                    stats = decoded.stats;
                    (decoded.tokens, decoded.done)
                }
                None if temperature == 0. => {
                    let mut count = 0;
                    let mut done = false;
                    for next in self.model.greedy_tokens(token, max_tokens) {
                        ensure!(!events.is_closed(), "client disconnected");
                        let token = next?;
                        count += 1;
                        if feed(token)? {
                            done = true;
                            break;
                        }
                    }
                    (count, done)
                }
                None => {
                    let mut count = 0;
                    loop {
                        ensure!(!events.is_closed(), "client disconnected");
                        count += 1;
                        if feed(token)? {
                            break (count, true);
                        }
                        if count == max_tokens {
                            break (count, false);
                        }
                        let logits = self.model.step(token, None, true)?.unwrap();
                        token = sampler.sample(&logits)?;
                    }
                }
            };
            output.finish(&self.prompt, &mut emit)?;
            self.tool_calls.remember(&output.blocks);
            let reason = if output.stop.is_some() {
                "stop_sequence"
            } else if !done {
                "max_tokens"
            } else if output.blocks.iter().any(|b| b["type"] == "tool_use") {
                "tool_use"
            } else {
                "end_turn"
            };
            emit(
                json!({"type":"message_delta","delta":{"stop_reason":reason,"stop_sequence":output.stop},"usage":{"output_tokens":count}}),
            )?;
            emit(json!({"type":"message_stop"}))?;
            if !request.stream {
                emit(
                    json!({"type":"result","message":{"id":id,"type":"message","role":"assistant","model":messages::MODEL,"content":output.blocks,"stop_reason":reason,"stop_sequence":output.stop,"usage":{"input_tokens":input_tokens,"output_tokens":count}}}),
                )?;
            }
            if speculative {
                self.speculative_totals.add(&stats);
                let totals = &self.speculative_totals;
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
            tracing::info!(
                speculative,
                input_tokens,
                output_tokens = count,
                prefill_seconds,
                reused_prompt_tokens = reused,
                decode_tokens_per_second =
                    count as f64 / (started.elapsed().as_secs_f64() - prefill_seconds),
                seconds = started.elapsed().as_secs_f64(),
                "request completed"
            );
            Ok(())
        })();
        // An interrupted or malformed turn keeps everything computed so far.
        let run = if run.is_ok() || malformed || events.is_closed() {
            let finished = output.finished(&self.prompt);
            run.and(finished.and_then(|finished| {
                self.prompt
                    .append_generated(&mut self.live, &output.ids, &finished)
            }))
        } else {
            self.model.position = 0;
            run
        };
        self.settle();
        if let Err(e) = run {
            tracing::warn!(error=%e,"inference request failed");
            let _ =
                emit(json!({"type":"error","error":{"type":"api_error","message":e.to_string()}}));
        }
        Ok(())
    }
}
/// Serves until SIGINT or SIGTERM, which cut off running requests.
pub fn serve(settings: Settings) -> Result<()> {
    let runtime = tokio::runtime::Runtime::new()?;
    let engine = runtime.block_on(listen(settings))?;
    // Closes all connections, which ends the engine's work.
    drop(runtime);
    engine.join().ok().context("inference worker panicked")
}
async fn stopped() -> Result<()> {
    let mut terminate = signal(SignalKind::terminate())?;
    tokio::select! {
        interrupt = tokio::signal::ctrl_c() => interrupt?,
        _ = terminate.recv() => {}
    }
    Ok(())
}
/// Returns the engine's thread once the server has to stop.
async fn listen(settings: Settings) -> Result<JoinHandle<()>> {
    let Settings {
        context,
        address,
        prefill_chunk,
        memory_mode,
        temperature: default_temperature,
        reasoning_guard,
        host_cache,
        escapes,
        ..
    } = settings;
    let (jobs, rx) = mpsc::sync_channel::<Job>(QUEUE);
    let (startup_tx, startup_rx) = oneshot::channel();
    let engine = std::thread::spawn(move || match Engine::load(&settings) {
        Ok(mut engine) => {
            let _ = startup_tx.send(Ok(()));
            while let Some(job) = engine.next_job(&rx) {
                if let Err(e) = engine.execute(job) {
                    tracing::warn!(error=%e,"request cancelled");
                }
            }
            engine.store_cache();
            // The end of the process frees its memory sooner.
            std::mem::forget(engine);
        }
        Err(e) => {
            let _ = startup_tx.send(Err(e.to_string()));
        }
    });
    startup_rx.await?.map_err(anyhow::Error::msg)?;
    let router=Router::new().route("/v1/messages",post(messages)).route("/v1/messages/count_tokens",post(count))
        .route("/v1/responses",post(responses))
        .route("/health",get(||async{Json(json!({"status":"ok","model":messages::MODEL}))}))
        .route("/v1/models",get(||async{Json(json!({"data":[{"id":messages::MODEL,"type":"model","display_name":"Muse Glimmer 1.5"}],"has_more":false}))}))
        .layer(DefaultBodyLimit::max(64*1024*1024)).with_state(App{jobs, default_temperature});
    let listener = tokio::net::TcpListener::bind(address).await?;
    tracing::info!(
        %address,
        context,
        prefill_chunk,
        ?memory_mode,
        host_cache,
        ?escapes,
        default_temperature,
        reasoning_guard,
        "ready"
    );
    tokio::select! {
        served = axum::serve(listener, router) => served?,
        signal = stopped() => signal?,
    }
    Ok(engine)
}

/// GPU tests: `cargo test --release server -- --ignored --test-threads=1`.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::Access;
    use std::{cell::Cell, ops::Range};

    const CHUNK: usize = 256;

    fn engine(host_cache: usize) -> Engine {
        Engine::load(&Settings {
            root: "models/Muse-Glimmer-1.5-30B-NVFP4".into(),
            context: 32768,
            address: (std::net::Ipv4Addr::LOCALHOST, 0).into(),
            prefill_chunk: CHUNK,
            draft_root: Some("models/Muse-Glimmer-1.5-30B-NVFP4-assistant".into()),
            seed: None,
            memory_mode: MemoryMode::Device,
            temperature: 0.,
            reasoning_guard: false,
            host_cache,
            cache_file: None,
            escapes: Escapes::default(),
        })
        .unwrap()
    }
    /// Lines of this repository's own source.
    fn source(skip: usize, lines: usize) -> String {
        let source = include_str!("../kernels/engine.cu").lines();
        source.skip(skip).take(lines).collect::<Vec<_>>().join("\n")
    }
    fn request(system: String, content: Value) -> Value {
        json!({
            "model":messages::MODEL,"system":system,"max_tokens":400,"output_config":{"effort":"low"},
            "messages":[{"role":"user","content":content}]
        })
    }
    fn prepare(request: &Value) -> messages::Prepared {
        let request: Request = serde_json::from_value(request.clone()).unwrap();
        request.prepare(0.).unwrap()
    }
    fn other() -> Value {
        request(source(700, 200), source(900, 200).into())
    }
    impl Engine {
        fn prompt(&mut self, request: &Value) -> Transcript {
            self.transcribe(&prepare(request)).unwrap()
        }
        /// Logits after `prompt` and the drafts for a token there.
        fn results(&mut self, prompt: &Transcript) -> (usize, Vec<f32>, speculative::Tree) {
            let (reused, logits) = self.read(prompt, true, || false).unwrap();
            let greedy = Sampler::new(0., 1., 1, 0);
            let drafts = self
                .draft
                .as_mut()
                .unwrap()
                .propose(&self.model, 42, &greedy);
            (reused, logits, drafts.unwrap())
        }
        /// Keeps only what the cache file holds, and fills the GPU with another
        /// conversation.
        fn restart(&mut self) {
            let path = std::env::temp_dir().join(format!("glimmer-restart-{}", std::process::id()));
            let root = self.root.clone();
            let file = HostCache::file(&path, &[&root], &self.model, self.draft.as_ref());
            self.cache_file = Some(file.unwrap());
            self.store_cache();
            self.forget();
            let text = source(1000, 400);
            let displacing = self.prompt(&request(source(700, 300), text.into()));
            self.results(&displacing);
            self.host_cache = HostCache::new(4 << 30);
            self.open_cache();
            std::fs::remove_file(path).unwrap();
        }
        /// The next request finds nothing on the GPU.
        fn forget(&mut self) {
            self.live = Transcript::default();
        }
        /// Pads the first text of a question until its last token starts a
        /// chunk. A server that resumes there repeats the arithmetic of a cold
        /// run, so the results must be equal to the bit.
        fn align(&mut self, request: &mut Value) -> Transcript {
            let prompt = self.prompt(request);
            // `prefill` only reads an opening on its own when it saves it.
            let opening = self.prompt.first_message(&prompt.ids);
            let start = if opening >= WORTH_SAVING { opening } else { 0 };
            let rows = prompt.ids.len() - 1 - start;
            let padding = rows.next_multiple_of(CHUNK) - rows;
            let content = request["messages"][0]["content"].as_array_mut().unwrap();
            let Value::String(text) = &mut content[0]["text"] else {
                panic!("the question starts with text")
            };
            text.push_str(&" a".repeat(padding));
            let aligned = self.prompt(request);
            assert_eq!(aligned.ids.len(), prompt.ids.len() + padding);
            aligned
        }
    }

    #[test]
    #[ignore = "requires both checkpoints and exclusive GPU access"]
    fn openings_the_drafter_never_saw_restore_with_it() {
        let mut engine = engine(4 << 30);
        let question = |text: &str| request(source(0, 200), text.into());
        let plain = engine.prompt(&question("Name one function."));
        engine.read(&plain, false, || false).unwrap();
        engine.forget();
        let displacing = engine.prompt(&other());
        engine.results(&displacing);

        let prompt = engine.prompt(&question("Which language is this?"));
        let opening = engine.prompt.first_message(&prompt.ids);
        assert!(opening >= WORTH_SAVING);
        let (reused, logits, _) = engine.results(&prompt);
        assert_eq!(reused, opening);
        let draft = engine.draft.as_ref().unwrap();
        assert_eq!(draft.oldest_context(prompt.ids.len()), opening);

        engine.forget();
        engine.host_cache = HostCache::new(0);
        let (reused, cold, _) = engine.results(&prompt);
        assert_eq!(reused, 0);
        assert!(logits == cold, "logits differ after restoring the opening");
    }

    #[test]
    #[ignore = "requires both checkpoints and exclusive GPU access"]
    fn the_drafter_never_reads_rows_of_another_conversation() {
        let mut engine = engine(0);
        let long = engine.prompt(&request(source(0, 150), source(150, 100).into()));
        let mut start = long.clone();
        start.truncate(engine.prompt.first_message(&long.ids) + 2 * CHUNK);
        let mut drafts = || {
            engine.forget();
            engine.read(&start, false, || false).unwrap();
            let (reused, _, drafts) = engine.results(&long);
            assert_eq!(reused, start.ids.len());
            let displacing = engine.prompt(&other());
            assert!(displacing.ids.len() > start.ids.len());
            engine.forget();
            engine.results(&displacing);
            drafts
        };
        let alone = drafts();
        assert_eq!(drafts(), alone);
    }

    #[test]
    #[ignore = "requires both checkpoints and exclusive GPU access"]
    fn cancelled_prompts_continue_where_they_stopped() {
        let mut engine = engine(0);
        let prompt = engine.prompt(&request(source(0, 150), source(150, 150).into()));
        let (_, logits, drafts) = engine.results(&prompt);
        engine.forget();
        let chunks = Cell::new(0);
        let cancelled = || chunks.replace(chunks.get() + 1) == 10;
        assert!(engine.read(&prompt, true, cancelled).is_err());
        engine.settle();
        let (reused, continued, continued_drafts) = engine.results(&prompt);
        let opening = engine.prompt.first_message(&prompt.ids);
        let after_opening = 10 - opening.div_ceil(CHUNK);
        assert_eq!(reused, opening + after_opening * CHUNK);
        assert!(
            continued == logits,
            "logits differ after a cancelled prompt"
        );
        assert_eq!(continued_drafts, drafts);
    }

    #[test]
    #[ignore = "requires both checkpoints and exclusive GPU access"]
    fn images_return_from_host_memory() {
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbImage::from_fn(224, 224, |x, y| image::Rgb([x as u8, y as u8, 90]))
            .write_to(&mut png, image::ImageFormat::Png)
            .unwrap();
        let data = base64::engine::general_purpose::STANDARD.encode(png.into_inner());
        let mut engine = engine(4 << 30);
        let mut question = request(
            source(0, 200),
            json!([
                {"type":"text","text":"Describe the picture."},
                {"type":"image","source":{"type":"base64","media_type":"image/png","data":data}},
                {"type":"text","text":"Name its colors."}
            ]),
        );
        let prompt = engine.align(&mut question);
        assert!(prompt.ids.contains(&IMAGE));
        let (_, logits, drafts) = engine.results(&prompt);
        let displacing = engine.prompt(&other());
        engine.results(&displacing);

        let prompt = engine.prompt(&question);
        let (reused, restored, restored_drafts) = engine.results(&prompt);
        assert_eq!(reused, prompt.ids.len() - 1);
        assert!(restored == logits, "logits differ after restoring an image");
        assert_eq!(restored_drafts, drafts);
    }

    #[test]
    #[ignore = "requires both checkpoints and exclusive GPU access"]
    fn a_conversation_moves_to_the_host_while_the_next_prompt_runs() {
        let mut engine = engine(4 << 30);
        // The next prompt starts where the rings hold the end of this one, and no
        // copy of the beginning is on the host yet.
        let full = engine.model.ring_slots + 1024;
        let mut question = (1000..)
            .step_by(50)
            .map(|lines| {
                let text = json!([{"type":"text","text":source(0, lines)}]);
                request("Review code.".into(), text)
            })
            .find(|question| engine.prompt(question).ids.len() > full)
            .unwrap();
        let prompt = engine.align(&mut question);
        assert!(prompt.ids.len() < full + 1024);
        let (_, logits, drafts) = engine.results(&prompt);
        let displacing = engine.prompt(&other());
        engine.results(&displacing);
        let (reused, restored, restored_drafts) = engine.results(&prompt);
        assert_eq!(reused, prompt.ids.len() - 1);
        assert!(restored == logits, "logits differ after the move");
        assert_eq!(restored_drafts, drafts);
    }

    /// Rows of the global layers, then of the sliding layers and the drafter, for
    /// tokens before the rings wrap.
    fn kv(engine: &Engine, global: Range<usize>, rings: Range<usize>) -> Vec<Vec<u8>> {
        let rows = |r: crate::cache::Rows, tokens: &Range<usize>| {
            let bytes = r.buffer.read(tokens.end * r.width * 2).unwrap();
            bytes[tokens.start * r.width * 2..].to_vec()
        };
        let model = &engine.model;
        let recent = model.sliding_kv(Access::Read);
        let recent = recent.chain(engine.draft.as_ref().unwrap().context_kv());
        let all = model.global_kv(Access::Read).map(|r| rows(r, &global));
        all.chain(recent.map(|r| rows(r, &rings))).collect()
    }

    #[test]
    #[ignore = "requires both checkpoints and exclusive GPU access"]
    fn a_conversation_continues_after_a_restart() {
        let mut engine = engine(4 << 30);
        let mut question = request(
            source(0, 200),
            json!([{"type":"text","text":source(200, 300)}]),
        );
        let prompt = engine.align(&mut question);
        let tokens = prompt.ids.len();
        assert!(tokens < engine.model.ring_slots);
        let (_, logits, drafts) = engine.results(&prompt);
        // What the next token reads.
        let window = tokens + 1 - engine.model.config.sliding_window..tokens;
        let expected = kv(&engine, 0..tokens, window.clone());

        engine.restart();
        let (reused, restored, restored_drafts) = engine.results(&prompt);
        assert_eq!(reused, tokens - 1);
        assert!(restored == logits, "logits differ after the restart");
        assert_eq!(restored_drafts, drafts);
        let read = kv(&engine, 0..tokens, window);
        for (i, (kept, read)) in expected.iter().zip(read).enumerate() {
            assert!(*kept == read, "buffer {i} differs after the restart");
        }
    }

    #[test]
    #[ignore = "requires both checkpoints and exclusive GPU access"]
    fn a_reply_cut_off_by_a_stop_is_kept_as_far_as_it_was_computed() {
        let mut engine = engine(4 << 30);
        let question = "List fifty function names from this code.";
        let mut question = request(source(0, 200), question.into());
        question["stream"] = json!(true);
        // Room for the reasoning, which sends no events, and then the list.
        question["max_tokens"] = json!(4000);
        let prompt = engine.prompt(&question);
        let (ready, _accepted) = oneshot::channel();
        let (events, mut received) = async_mpsc::channel(1);
        let client =
            std::thread::spawn(move || (0..40).all(|_| received.blocking_recv().is_some()));
        engine
            .execute(Job {
                prepared: prepare(&question),
                count_only: false,
                ready,
                events,
            })
            .unwrap();
        assert!(client.join().unwrap(), "the reply ended before the stop");
        let live = engine.live.clone();
        let tokens = live.ids.len();
        assert!(tokens > prompt.ids.len());
        let last = tokens - 1..tokens;
        let cut = kv(&engine, last.clone(), last.clone());
        engine.restart();
        let stored = engine.host_cache.transcripts().any(|t| t.ids == live.ids);
        assert!(stored, "the reply was not stored");

        engine.host_cache = HostCache::new(0);
        engine.forget();
        engine.read(&live, true, || false).unwrap();
        let target = cut.len() - engine.draft.as_ref().unwrap().context_kv().count();
        let floats = |bytes: &[u8]| -> Vec<f32> {
            let pairs = bytes.as_chunks::<2>().0.iter();
            pairs
                .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
                .collect()
        };
        let cold = kv(&engine, last.clone(), last);
        let errors = cut.iter().zip(&cold).take(target).map(|(cut, cold)| {
            let (a, b) = (floats(cut), floats(cold));
            let error: f32 = a.iter().zip(&b).map(|(a, b)| (a - b).powi(2)).sum();
            (error / b.iter().map(|b| b * b).sum::<f32>()).sqrt()
        });
        // Rounding adds up over the layers when passes are split in another way.
        // The first ones agree within 0.005, and differ by 0.28 at another token.
        let error = errors.fold(f32::INFINITY, f32::min);
        assert!(
            error < 0.05,
            "the last row is not of the last token: {error}"
        );
    }

    #[test]
    #[ignore = "requires both checkpoints and exclusive GPU access"]
    fn a_malformed_call_keeps_the_conversation() {
        let mut engine = engine(0);
        let mut question = request(
            source(0, 200),
            json!([{"type":"text","text":"Call Read for the first twelve lines of a.rs."}]),
        );
        question["tools"] = json!([{"name":"Read","input_schema":{
        "type":"object","required":["path","limit"],"properties":{
            "path":{"type":"string"},
            "limit":{"type":"integer","description":"Lines to read, spelled out as an English word such as seven, never in digits"}
        }}}]);
        let prompt = engine.align(&mut question);
        let (_, logits, _) = engine.results(&prompt);
        engine.forget();
        let (ready, _accepted) = oneshot::channel();
        let (events, mut received) = async_mpsc::channel(4096);
        engine
            .execute(Job {
                prepared: prepare(&question),
                count_only: false,
                ready,
                events,
            })
            .unwrap();
        let last = std::iter::from_fn(|| received.try_recv().ok()).last();
        let last = last.unwrap();
        assert_eq!(
            last["error"]["message"], "invalid parameter limit",
            "{last}"
        );
        let (reused, retried, _) = engine.results(&prompt);
        assert_eq!(reused, prompt.ids.len() - 1);
        assert!(retried == logits, "logits differ after a malformed call");
    }
}

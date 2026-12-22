use crate::{
    draft::{Draft, DraftPrefix},
    messages::{self, Output, Request},
    model::Model,
    prompt::{Prompt, PromptPrefix},
    reasoning::ReasoningGuard,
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
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    time::Instant,
};
use tokio::sync::{mpsc as async_mpsc, oneshot};
use tokio_stream::{StreamExt, wrappers::ReceiverStream};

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
    let (tx, mut rx) = async_mpsc::channel(64);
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
        return error(StatusCode::SERVICE_UNAVAILABLE, "inference queue is full");
    }
    match ready_rx.await {
        Ok(Ok(())) => {}
        Ok(Err(e)) => return error(StatusCode::BAD_REQUEST, e),
        Err(_) => {
            return error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "inference worker unavailable",
            );
        }
    }
    if stream {
        let events = ReceiverStream::new(rx).map(|value| {
            Ok::<_, Infallible>(
                Event::default()
                    .event(value["type"].as_str().unwrap_or("error"))
                    .data(value.to_string()),
            )
        });
        return Sse::new(events)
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

pub struct GenerationDefaults {
    pub temperature: f32,
    pub guard: bool,
}

struct Engine {
    reasoning_guard: bool,
    model: Model,
    prompt: Prompt,
    prompt_prefix: PromptPrefix,
    vision: Option<Vision>,
    root: PathBuf,
    cached_tokens: Vec<u32>,
    prompt_logits: Option<(usize, Vec<f32>)>,
    draft: Option<Draft>,
    draft_prefix: DraftPrefix,
    speculative_totals: speculative::Stats,
}
pub fn reusable_prefix(
    previous: &[u32],
    incoming: &[u32],
    cache_capacity: usize,
    logits_position: Option<usize>,
) -> usize {
    if previous.len() > cache_capacity {
        return 0;
    }
    previous
        .iter()
        .zip(incoming)
        .take_while(|(a, b)| a == b)
        .count()
        .min(if logits_position == Some(incoming.len()) {
            incoming.len()
        } else {
            incoming.len().saturating_sub(1)
        })
}
impl Engine {
    fn media(&mut self, prepared: &messages::Prepared) -> Result<Vec<MediaFeatures>> {
        let mut features = Vec::new();
        for (video, source) in &prepared.media {
            let data = base64::engine::general_purpose::STANDARD
                .decode(&source.data)
                .context("invalid media base64")?;
            if self.vision.is_none() {
                self.model.release_decode_caches();
                tracing::info!("loading vision encoder");
                self.vision = Some(Vision::load(&self.root, &self.model.gpu)?);
            }
            let vision = self.vision.as_ref().unwrap();
            features.push(if *video {
                crate::video::encode(vision, &self.model.gpu, &data, self.model.max_context)?
            } else {
                vision.image(&self.model.gpu, &data)?
            });
        }
        Ok(features)
    }
    fn execute(&mut self, job: Job) -> Result<()> {
        let Job {
            prepared,
            ready,
            events,
            count_only,
        } = job;
        let started = Instant::now();
        let prepare = (|| -> Result<_> {
            let mut rendered =
                self.prompt
                    .render(&prepared.messages, &prepared.tools, prepared.effort)?;
            let features = self.media(&prepared)?;
            let mut offset = 0;
            for feature in &features {
                let marker = if feature.token == 200092 {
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
            let ids = self.prompt_prefix.encode(&self.prompt, &rendered)?;
            ensure!(
                ids.len()
                    .checked_add(if count_only {
                        0
                    } else {
                        prepared.generation.max_tokens
                    })
                    .is_some_and(|n| n <= self.model.max_context),
                "prompt plus max_tokens exceeds context limit {}",
                self.model.max_context
            );
            if !count_only {
                if features.is_empty() {
                    self.prompt_prefix.remember(&self.prompt, rendered, &ids)?;
                } else {
                    self.prompt_prefix = PromptPrefix::default();
                }
            }
            Ok((ids, features))
        })();
        let (ids, features) = match prepare {
            Ok(v) => v,
            Err(e) => {
                let _ = ready.send(Err(e.to_string()));
                return Ok(());
            }
        };
        if ready.send(Ok(())).is_err() {
            return Ok(());
        }
        let mut emit = |value: Value| -> Result<()> {
            events.blocking_send(value).context("client disconnected")
        };
        if count_only {
            emit(json!({"type":"result","message":{"input_tokens":ids.len()}}))?;
            return Ok(());
        }
        let id = format!("msg_{}", next_id());
        emit(
            json!({"type":"message_start","message":{"id":id,"type":"message","role":"assistant","content":[],"model":messages::MODEL,"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":ids.len(),"output_tokens":0}}}),
        )?;
        let request = prepared.generation;
        let temperature = request.temperature;
        let run = (|| -> Result<_> {
            let state = u64::from_le_bytes({
                use std::io::Read;
                let mut bytes = [0; 8];
                std::fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
                bytes
            }) | 1;
            let mut sampler = Sampler::new(temperature, request.top_p, request.top_k, state);
            if self.reasoning_guard && !sampler.greedy() {
                sampler.guard = Some(ReasoningGuard::new(&self.prompt)?);
            }
            let speculative = self.draft.is_some() && sampler.can_verify();
            let cacheable = !speculative && features.is_empty();
            let checkpoint = speculative && features.is_empty();
            if !checkpoint {
                self.draft_prefix.invalidate();
            }
            let reuse = if checkpoint && prepared.multi_turn {
                self.draft_prefix
                    .restore(&self.model, self.draft.as_mut().unwrap(), &ids)?
            } else if cacheable && self.model.position == self.cached_tokens.len() {
                reusable_prefix(
                    &self.cached_tokens,
                    &ids,
                    self.model.config.sliding_window.min(self.model.max_context),
                    self.prompt_logits.as_ref().map(|(pos, _)| *pos),
                )
            } else {
                0
            };
            self.model.position = reuse;
            self.cached_tokens.truncate(reuse);
            let mut embeddings = features.iter().flat_map(|f| f.embeddings.iter());
            let media = ids[reuse..]
                .iter()
                .map(|&token| {
                    Ok(if token == 200092 || token == 200091 {
                        Some(
                            embeddings
                                .next()
                                .context("missing media embedding")?
                                .as_slice(),
                        )
                    } else {
                        None
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            ensure!(embeddings.next().is_none(), "unused media embeddings");
            let mut draft = if speculative {
                self.draft.as_mut()
            } else {
                None
            };
            let logits = match draft.as_deref_mut() {
                Some(draft) if checkpoint => {
                    self.draft_prefix
                        .prefill(&mut self.model, draft, &ids, &media, || events.is_closed())?
                }
                Some(draft) => self.model.prefill_observed(
                    &ids[reuse..],
                    &media,
                    || events.is_closed(),
                    |model, rows| draft.observe(model, rows),
                )?,
                None if reuse == ids.len() => {
                    self.prompt_logits
                        .take()
                        .context("missing cached logits")?
                        .1
                }
                None => self
                    .model
                    .prefill(&ids[reuse..], &media, || events.is_closed())?,
            };
            if cacheable {
                self.cached_tokens.extend_from_slice(&ids[reuse..]);
            }
            let prefill_seconds = started.elapsed().as_secs_f64();
            let mut output = Output::new(request.stream);
            let mut feed = |token| {
                output.feed(
                    token,
                    &self.prompt,
                    &request.tools,
                    &request.stop_sequences,
                    &mut emit,
                )
            };
            let mut token = sampler.sample(&logits)?;
            self.prompt_logits = cacheable.then_some((ids.len(), logits));
            let mut stats = speculative::Stats::default();
            let (count, done) = match draft {
                Some(draft) => {
                    let decoded = speculative::decode(
                        &mut self.model,
                        draft,
                        token,
                        request.max_tokens,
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
                    for next in self.model.greedy_tokens(token, request.max_tokens) {
                        ensure!(!events.is_closed(), "client disconnected");
                        let token = next?;
                        count += 1;
                        if cacheable {
                            self.cached_tokens.push(token);
                        }
                        if feed(token)? {
                            done = true;
                            break;
                        }
                    }
                    // The final id only participates in KV if its forward
                    // pass was queued before a stop sequence or end turn.
                    self.cached_tokens.truncate(self.model.position);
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
                        if count == request.max_tokens {
                            break (count, false);
                        }
                        let logits = self.model.step(token, None, true)?.unwrap();
                        if cacheable {
                            self.cached_tokens.push(token);
                        }
                        token = sampler.sample(&logits)?;
                    }
                }
            };
            output.finish(&self.prompt, &mut emit)?;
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
                    json!({"type":"result","message":{"id":id,"type":"message","role":"assistant","model":messages::MODEL,"content":output.blocks,"stop_reason":reason,"stop_sequence":output.stop,"usage":{"input_tokens":ids.len(),"output_tokens":count}}}),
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
                    total_verifies = totals.verifies,
                    total_acceptance_rate = totals.acceptance_rate(),
                    total_tokens_per_verify = totals.tokens_per_verify(),
                    "speculative decode"
                );
            }
            tracing::info!(
                speculative,
                input_tokens = ids.len(),
                output_tokens = count,
                prefill_seconds,
                reused_prompt_tokens = reuse,
                decode_tokens_per_second =
                    count as f64 / (started.elapsed().as_secs_f64() - prefill_seconds),
                seconds = started.elapsed().as_secs_f64(),
                "request completed"
            );
            Ok(())
        })();
        if let Err(e) = run {
            self.draft_prefix.invalidate();
            self.cached_tokens.clear();
            self.prompt_logits = None;
            tracing::warn!(error=%e,"inference request failed");
            let _ =
                emit(json!({"type":"error","error":{"type":"api_error","message":e.to_string()}}));
        }
        Ok(())
    }
}
pub async fn serve(
    root: PathBuf,
    context: usize,
    port: u16,
    prefill_chunk: usize,
    draft_root: Option<PathBuf>,
    memory_mode: crate::model::MemoryMode,
    defaults: GenerationDefaults,
) -> Result<()> {
    let GenerationDefaults {
        temperature: default_temperature,
        guard: reasoning_guard,
    } = defaults;
    let (jobs, rx) = mpsc::sync_channel::<Job>(1);
    let (startup_tx, startup_rx) = oneshot::channel();
    std::thread::spawn(move || {
        let init = (|| -> Result<_> {
            let mut model = Model::load_with_storage(&root, context, prefill_chunk, memory_mode)?;
            let draft = match draft_root {
                Some(draft_root) => {
                    model.enable_dflash()?;
                    let draft = Draft::load(&draft_root, &model)?;
                    tracing::info!(path = %draft_root.display(), "DFlash2 draft loaded");
                    Some(draft)
                }
                None => None,
            };
            if matches!(memory_mode, crate::model::MemoryMode::Device) {
                if draft.is_some() {
                    model.cache_verify_head()?;
                } else {
                    model.cache_decode_weights()?;
                }
            }
            Ok(Engine {
                reasoning_guard,
                model,
                prompt: Prompt::load(&root)?,
                prompt_prefix: PromptPrefix::default(),
                vision: None,
                root,
                cached_tokens: Vec::new(),
                prompt_logits: None,
                draft,
                draft_prefix: DraftPrefix::default(),
                speculative_totals: speculative::Stats::default(),
            })
        })();
        match init {
            Ok(mut engine) => {
                let _ = startup_tx.send(Ok(()));
                for job in rx {
                    if let Err(e) = engine.execute(job) {
                        tracing::warn!(error=%e,"request cancelled");
                    }
                }
            }
            Err(e) => {
                let _ = startup_tx.send(Err(e.to_string()));
            }
        }
    });
    startup_rx.await?.map_err(anyhow::Error::msg)?;
    let router=Router::new().route("/v1/messages",post(messages)).route("/v1/messages/count_tokens",post(count))
        .route("/health",get(||async{Json(json!({"status":"ok","model":messages::MODEL}))}))
        .route("/v1/models",get(||async{Json(json!({"data":[{"id":messages::MODEL,"type":"model","display_name":"Muse Glimmer 1.5"}],"has_more":false}))}))
        .layer(DefaultBodyLimit::max(64*1024*1024)).with_state(App{jobs, default_temperature});
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
    tracing::info!(
        port,
        context,
        prefill_chunk,
        ?memory_mode,
        default_temperature,
        reasoning_guard,
        "Messages API ready"
    );
    axum::serve(listener, router)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}

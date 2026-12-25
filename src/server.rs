//! The HTTP side: accepts requests for the engine's thread and sends its events on.

use crate::{
    engine::{self, Engine, Job, QUEUE},
    gemini,
    media::{Attachments, Library},
    messages::{self, Request, Source},
    responses, video,
    vision::Media,
};
use anyhow::{Context, Result};
use axum::{
    Json, Router,
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, Path, State, rejection::JsonRejection},
    http::{StatusCode, header::CONTENT_TYPE},
    response::{IntoResponse, Response, Sse, sse::Event},
    routing::{get, post},
};
use futures_util::{Stream, StreamExt, stream};
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    future::ready,
    net::SocketAddr,
    sync::{Arc, mpsc},
    thread::JoinHandle,
    time::{Duration, Instant},
};
use tokio::{
    net::TcpSocket,
    signal::unix::{SignalKind, signal},
    sync::{Semaphore, mpsc as async_mpsc, oneshot},
    time::{interval_at, timeout},
};

/// Requests whose images and videos are decoded at the same time.
const DECODERS: usize = 4;
/// Time between signs of life. The engine sends no events while it reads a prompt, which can
/// take minutes, or reasons in private.
const PING: Duration = Duration::from_secs(15);
/// How long a client that does not stream waits for the status of its reply. Many give up
/// after five minutes without one.
const PATIENCE: Duration = Duration::from_secs(240);

#[derive(Clone)]
struct App {
    jobs: mpsc::SyncSender<Job>,
    library: Library,
    decoders: Arc<Semaphore>,
    context: usize,
    default_temperature: f32,
}
/// Why a request got no reply, which each API reports in its own form.
type Refusal = (StatusCode, String);
fn refused(refusal: engine::Refusal) -> Refusal {
    let (status, error) = match refusal {
        engine::Refusal::Invalid(e) => (StatusCode::BAD_REQUEST, e),
        engine::Refusal::Failed(e) => (StatusCode::INTERNAL_SERVER_ERROR, e),
    };
    tracing::warn!(%status, error, "request refused");
    (status, error)
}
fn error(status: StatusCode, message: &str) -> Response {
    (status,Json(json!({"type":"error","error":{"type":if status==StatusCode::BAD_REQUEST{"invalid_request_error"}else{"api_error"},"message":message}}))).into_response()
}

/// Decodes the images and videos of a request on a thread for work that blocks.
async fn attachments(
    app: &App,
    media: Vec<(Media, Source)>,
) -> std::result::Result<Attachments, Refusal> {
    if media.is_empty() {
        return Ok(Attachments::default());
    }
    let (library, context) = (app.library.clone(), app.context);
    let place = Arc::clone(&app.decoders).acquire_owned().await;
    let opened = tokio::task::spawn_blocking(move || {
        // Held to the end of the work, also if the client hangs up before.
        let _place = place;
        library.open(&media, context)
    });
    match opened.await {
        Ok(opened) => opened.map_err(|error| refused(error.into())),
        Err(error) => Err((StatusCode::INTERNAL_SERVER_ERROR, error.to_string())),
    }
}

/// Returns the events of the request once the engine has accepted it.
async fn enqueue(
    app: &App,
    mut prepared: messages::Prepared,
    count_only: bool,
) -> std::result::Result<async_mpsc::Receiver<Value>, Refusal> {
    let received = Instant::now();
    let attachments = attachments(app, std::mem::take(&mut prepared.media)).await?;
    let (tx, rx) = async_mpsc::channel(engine::EVENTS);
    let (ready_tx, ready_rx) = oneshot::channel();
    if app
        .jobs
        .try_send(Job {
            prepared,
            attachments,
            received,
            count_only,
            ready: ready_tx,
            events: tx,
        })
        .is_err()
    {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "inference queue is full".into(),
        ));
    }
    match ready_rx.await {
        Ok(Ok(())) => Ok(rx),
        Ok(Err(refusal)) => Err(refused(refusal)),
        Err(_) => Err((
            StatusCode::INTERNAL_SERVER_ERROR,
            "inference worker unavailable".into(),
        )),
    }
}
/// The events of a request, with a `ping` among them every now and then.
fn with_pings(events: async_mpsc::Receiver<Value>) -> impl Stream<Item = Value> {
    let pings = interval_at(tokio::time::Instant::now() + PING, PING);
    stream::unfold((events, pings), |(mut events, mut pings)| async {
        let event = tokio::select! {
            event = events.recv() => event?,
            _ = pings.tick() => json!({"type":"ping"}),
        };
        Some((event, (events, pings)))
    })
}
/// Waits for a reply that is sent in one piece. One that takes long begins with white space,
/// which JSON allows, and can then only fail by breaking off.
async fn in_one_piece(
    reply: impl Future<Output = std::result::Result<Value, String>> + Send + 'static,
) -> Response {
    let mut reply = Box::pin(reply);
    if let Ok(reply) = timeout(PATIENCE, &mut reply).await {
        return match reply {
            Ok(reply) => Json(reply).into_response(),
            Err(message) => error(StatusCode::INTERNAL_SERVER_ERROR, &message),
        };
    }
    let parts = stream::unfold(Some(reply), |reply| async {
        let mut reply = reply?;
        let Ok(end) = timeout(PING, &mut reply).await else {
            return Some((Ok(Bytes::from_static(b"\n")), Some(reply)));
        };
        Some((end.map(|reply| reply.to_string().into()), None))
    });
    let json = [(CONTENT_TYPE, "application/json")];
    (json, Body::from_stream(parts)).into_response()
}
fn sse(event: &Value) -> Event {
    Event::default()
        .event(event["type"].as_str().unwrap_or("error"))
        .data(event.to_string())
}
async fn submit(
    app: App,
    payload: std::result::Result<Json<Request>, JsonRejection>,
    count_only: bool,
) -> Response {
    let request = match payload {
        Ok(Json(r)) => r,
        Err(e) => return error(StatusCode::BAD_REQUEST, &e.body_text()),
    };
    let prepared = match request.prepare(app.default_temperature) {
        Ok(p) => p,
        Err(e) => return error(StatusCode::BAD_REQUEST, &e.to_string()),
    };
    let stream = prepared.generation.stream && !count_only;
    let mut rx = match enqueue(&app, prepared, count_only).await {
        Ok(rx) => rx,
        Err((status, message)) => return error(status, &message),
    };
    if stream {
        let events = with_pings(rx).map(|event| Ok::<_, Infallible>(sse(&event)));
        return Sse::new(events).into_response();
    }
    in_one_piece(async move {
        let mut response = Err("inference ended without a result".into());
        while let Some(event) = rx.recv().await {
            match event["type"].as_str() {
                Some("result") => response = Ok(event["message"].clone()),
                Some("error") => {
                    let message = event["error"]["message"].as_str();
                    return Err(message.unwrap_or("inference failed").into());
                }
                _ => {}
            }
        }
        response
    })
    .await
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
        Err(e) => return error(StatusCode::BAD_REQUEST, &e.body_text()),
    };
    let stream = request.stream;
    let translated = request.translate().and_then(|(request, translator)| {
        Ok((request.prepare(app.default_temperature)?, translator))
    });
    let (prepared, mut translator) = match translated {
        Ok(t) => t,
        Err(e) => return error(StatusCode::BAD_REQUEST, &format!("{e:#}")),
    };
    let mut rx = match enqueue(&app, prepared, false).await {
        Ok(rx) => rx,
        Err((status, message)) => return error(status, &message),
    };
    if stream {
        let events = with_pings(rx).flat_map(move |event| {
            let events = translator.events(&event);
            stream::iter(events).map(|event| Ok::<_, Infallible>(sse(&event)))
        });
        return Sse::new(events).into_response();
    }
    in_one_piece(async move {
        while let Some(event) = rx.recv().await {
            translator.events(&event);
        }
        let response = translator.into_response();
        if response["status"] == "failed" {
            let message = response["error"]["message"].as_str();
            return Err(message.unwrap_or("inference failed").into());
        }
        Ok(response)
    })
    .await
}
/// The streaming method of the model that the path names.
async fn gemini(
    State(app): State<App>,
    Path(call): Path<String>,
    payload: std::result::Result<Json<gemini::Request>, JsonRejection>,
) -> Response {
    let events = async {
        let model = call.strip_suffix(":streamGenerateContent").ok_or_else(|| {
            let message = format!("{call} is not served; use streamGenerateContent");
            (StatusCode::NOT_FOUND, message)
        })?;
        let Json(request) = payload.map_err(|e| (StatusCode::BAD_REQUEST, e.body_text()))?;
        let prepared = request
            .translate(model)
            .and_then(|request| request.prepare(app.default_temperature))
            .map_err(|e| (StatusCode::BAD_REQUEST, format!("{e:#}")))?;
        enqueue(&app, prepared, false).await
    };
    let events = match events.await {
        Ok(rx) => with_pings(rx),
        Err((status, message)) => {
            return (status, Json(gemini::error(status.as_u16(), &message))).into_response();
        }
    };
    let mut translator = gemini::Translator::default();
    let chunks = events.filter_map(move |event| {
        let chunk = translator.chunk(&event);
        ready(chunk.map(|chunk| Ok::<_, Infallible>(Event::default().data(chunk.to_string()))))
    });
    Sse::new(chunks).into_response()
}
async fn count(
    State(app): State<App>,
    payload: std::result::Result<Json<Value>, JsonRejection>,
) -> Response {
    let mut payload = match payload {
        Ok(Json(v)) => v,
        Err(e) => return error(StatusCode::BAD_REQUEST, &e.body_text()),
    };
    let Some(object) = payload.as_object_mut() else {
        return error(StatusCode::BAD_REQUEST, "request must be an object");
    };
    object.insert("max_tokens".into(), json!(1));
    match serde_json::from_value(payload) {
        Ok(request) => submit(app, Ok(Json(request)), true).await,
        Err(e) => error(StatusCode::BAD_REQUEST, &e.to_string()),
    }
}

pub struct Settings {
    pub engine: engine::Settings,
    pub address: SocketAddr,
    /// Temperature of requests that name none.
    pub temperature: f32,
}

/// Serves until SIGINT or SIGTERM, which cut off running requests.
pub fn serve(settings: Settings) -> Result<()> {
    let runtime = tokio::runtime::Runtime::new()?;
    let engine = runtime.block_on(listen(settings))?;
    // Closes all connections, which ends the engine's work, but waits for no decoder.
    runtime.shutdown_background();
    let ended = engine.join().ok().context("inference worker panicked")?;
    if let Err(error) = video::remove_files() {
        tracing::warn!(%error, "files of a video stay on disk");
    }
    ended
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
async fn listen(settings: Settings) -> Result<JoinHandle<Result<()>>> {
    let Settings {
        engine: settings,
        address,
        temperature: default_temperature,
    } = settings;
    // Loading takes a while, so a port in use has to show before.
    let socket = if address.is_ipv4() {
        TcpSocket::new_v4()?
    } else {
        TcpSocket::new_v6()?
    };
    socket.set_reuseaddr(true)?;
    socket
        .bind(address)
        .with_context(|| format!("cannot listen on {address}"))?;
    let (jobs, rx) = mpsc::sync_channel::<Job>(QUEUE);
    let (startup_tx, startup_rx) = oneshot::channel();
    let (running, ended) = oneshot::channel::<Infallible>();
    let engine::Settings {
        context,
        conversations,
        shared_context,
        prefill_chunk,
        memory_mode,
        reasoning_guard,
        host_cache,
        escapes,
        ..
    } = settings;
    let library = Library::default();
    let shelves = library.clone();
    let engine = std::thread::spawn(move || {
        let _running = running;
        match Engine::load(&settings, shelves) {
            Ok(engine) => {
                if startup_tx.send(Ok(())).is_ok() {
                    engine.run(&rx)?;
                }
            }
            Err(e) => {
                // Only a server that already stopped does not listen.
                let _ = startup_tx.send(Err(format!("{e:#}")));
            }
        }
        Ok(())
    });
    startup_rx.await?.map_err(anyhow::Error::msg)?;
    let router=Router::new().route("/v1/messages",post(messages)).route("/v1/messages/count_tokens",post(count))
        .route("/v1/responses",post(responses))
        .route("/v1beta/models/{call}",post(gemini))
        .route("/health",get(||async{Json(json!({"status":"ok","model":messages::MODEL}))}))
        .route("/v1/models",get(||async{Json(json!({"data":[{"id":messages::MODEL,"type":"model","display_name":"Muse Glimmer 1.5"}],"has_more":false}))}))
        .layer(DefaultBodyLimit::max(64*1024*1024)).with_state(App{jobs, library, decoders: Arc::new(Semaphore::new(DECODERS)), context, default_temperature});
    let listener = socket
        .listen(1024)
        .with_context(|| format!("cannot listen on {address}"))?;
    tracing::info!(
        %address,
        context,
        conversations,
        shared_context,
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
        // It ends on its own by a panic or when the GPU fails. A new process can serve again.
        _ = ended => {}
    }
    Ok(engine)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;
    use tokio::time::sleep;

    #[tokio::test(start_paused = true)]
    async fn a_stream_shows_signs_of_life_until_its_end() {
        let (events, received) = async_mpsc::channel(1);
        let mut stream = Box::pin(with_pings(received));
        let start = tokio::time::Instant::now();
        tokio::spawn(async move {
            // A cold prompt, then private reasoning.
            sleep(Duration::from_secs(300)).await;
            events.send(json!({"type":"message_delta"})).await.unwrap();
            sleep(Duration::from_secs(100)).await;
        });
        let mut last = start;
        let mut kinds = Vec::new();
        while let Some(event) = stream.next().await {
            assert!(last.elapsed() <= PING);
            last = tokio::time::Instant::now();
            kinds.push(event["type"].as_str().unwrap().to_owned());
        }
        assert_eq!(start.elapsed(), Duration::from_secs(400));
        let events = kinds.iter().filter(|kind| *kind != "ping").count();
        assert_eq!(events, 1);
    }

    async fn after(
        seconds: u64,
        reply: std::result::Result<Value, String>,
    ) -> std::result::Result<Value, String> {
        sleep(Duration::from_secs(seconds)).await;
        reply
    }
    #[tokio::test(start_paused = true)]
    async fn a_whole_reply_has_its_status_within_five_minutes() {
        let failed = in_one_piece(after(200, Err("no".into()))).await;
        assert_eq!(failed.status(), StatusCode::INTERNAL_SERVER_ERROR);

        let start = tokio::time::Instant::now();
        let long = in_one_piece(after(900, Ok(json!({"a":1})))).await;
        assert!(start.elapsed() < Duration::from_secs(300));
        assert_eq!(long.status(), StatusCode::OK);
        let body = to_bytes(long.into_body(), usize::MAX).await.unwrap();
        assert!(body.starts_with(&[b'\n'; 40]), "the connection was silent");
        let reply: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(reply, json!({"a":1}));

        // No client may take what it got for a reply.
        let failed = in_one_piece(after(900, Err("no".into()))).await;
        assert!(to_bytes(failed.into_body(), usize::MAX).await.is_err());
    }
}

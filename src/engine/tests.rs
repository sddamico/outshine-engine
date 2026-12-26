//! GPU tests: `cargo test --release engine -- --ignored --test-threads=1`.

use super::*;
use crate::{
    cache::Rows,
    draft::Anchor,
    gpu::{Access, Buffer, PAGE_BYTES, PAGE_LAYERS},
    messages::Request,
    tests::cases,
};
use base64::Engine as _;
use proptest::{collection::vec, prelude::*, sample::Index, test_runner::TestRunner};
use std::{cell::RefCell, ops::Range, os::unix::fs::MetadataExt, time::Duration};
use tokio::sync::mpsc::{Receiver, Sender, channel};

const CHUNK: usize = 256;
const CONTEXT: usize = 32768;

/// An engine for one conversation at a time.
fn engine(host_cache: usize) -> Engine {
    engine_for(1, CONTEXT, host_cache)
}
fn engine_for(conversations: usize, shared_context: usize, host_cache: usize) -> Engine {
    Engine::load(
        &Settings {
            root: "models/Muse-Glimmer-1.5-30B-NVFP4".into(),
            context: CONTEXT,
            conversations,
            shared_context,
            prefill_chunk: CHUNK,
            draft_root: Some("models/Muse-Glimmer-1.5-30B-NVFP4-assistant".into()),
            seed: None,
            memory_mode: MemoryMode::Device,
            reasoning_guard: false,
            host_cache,
            cache_file: None,
            escapes: Escapes::default(),
        },
        Library::default(),
    )
    .unwrap()
}
/// Lines of this repository's own source.
fn source(skip: usize, lines: usize) -> String {
    let source = include_str!("../../kernels/engine.cu").lines();
    source.skip(skip).take(lines).collect::<Vec<_>>().join("\n")
}
#[expect(
    clippy::needless_pass_by_value,
    reason = "the calls pass text that they just made"
)]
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
/// A job for the request, and what learns whether it is accepted.
fn job(events: Sender<Value>, request: &Value) -> (Job, oneshot::Receiver<Result<(), Refusal>>) {
    let prepared = prepare(request);
    let (ready, accepted) = oneshot::channel();
    let job = Job {
        attachments: Library::default().open(&prepared.media, CONTEXT).unwrap(),
        received: Instant::now(),
        prepared,
        count_only: false,
        ready,
        events,
    };
    (job, accepted)
}
fn other() -> Value {
    request(source(700, 200), source(900, 200).into())
}
impl Engine {
    fn prompt(&mut self, request: &Value) -> Transcript {
        let (job, _accepted) = job(channel(1).0, request);
        let mut arrival = Arrival { job, pass: None };
        let features = loop {
            if let Some(features) = arrival.job.attachments.features() {
                break features;
            }
            self.encode(&mut arrival).unwrap();
        };
        let prompt = self.transcribe(&arrival.job.prepared, &features);
        // `seat` finds them there.
        self.seats[0].features = features;
        prompt.unwrap()
    }
    /// Accepts the request and returns the events that will answer it.
    fn submit(&mut self, request: &Value) -> Receiver<Value> {
        self.submit_to(channel(EVENTS), request)
    }
    fn submit_to(
        &mut self,
        (events, received): (Sender<Value>, Receiver<Value>),
        request: &Value,
    ) -> Receiver<Value> {
        let (job, _accepted) = job(events, request);
        self.accept(job);
        received
    }
    fn finish(&mut self) {
        while !self.is_idle() {
            self.step();
        }
    }
    /// Puts a request for `prompt` on a seat, which has yet to read it.
    fn seat(&mut self, prompt: &Transcript, speculative: bool) -> usize {
        let known = self.seats.iter().flat_map(|seat| &seat.features);
        let features = if prompt.ids.iter().any(|&id| self.prompt.is_placeholder(id)) {
            let features: Features = known.take(1).cloned().collect();
            assert_eq!(features.len(), 1, "the picture is not encoded");
            features
        } else {
            Vec::new()
        };
        let (events, _received) = channel(EVENTS);
        let turn = Turn::open(
            events,
            prepare(&other()).generation,
            (prompt.clone(), features),
            Sampler::new(0., 1., 1, 0),
            speculative,
            1,
            Instant::now(),
        );
        let turn = turn.unwrap();
        let Place::Seat(seat, origin) = self.place(prompt, 1) else {
            panic!("no seat is free")
        };
        self.start(seat, origin, turn).unwrap();
        seat
    }
    /// Reads `prompt`. Returns its seat, how many of its tokens were already computed,
    /// and the logits after it.
    fn read(&mut self, prompt: &Transcript, speculative: bool) -> (usize, usize, Vec<f32>) {
        let seat = self.seat(prompt, speculative);
        let mut start = self.seats[seat].slot.sequence.position;
        while self.read_chunk(seat).unwrap().is_none() {
            start = self.seats[seat].slot.sequence.position;
        }
        let logits = self.model.last_logits(prompt.ids.len() - start).unwrap();
        let turn = self.seats[seat].turn.take().unwrap();
        (seat, turn.reused, logits)
    }
    /// How many tokens of `prompt` were already computed, the logits after it and the
    /// drafts for a token there.
    fn results(&mut self, prompt: &Transcript) -> (usize, Vec<f32>, speculative::Tree) {
        let (seat, reused, logits) = self.read(prompt, true);
        let greedy = Sampler::new(0., 1., 1, 0);
        let slot = &self.seats[seat].slot;
        let (context, position) = (slot.context.as_ref().unwrap(), slot.sequence.position);
        let draft = self.draft.as_ref().unwrap();
        let anchor = Anchor {
            context,
            position,
            token: 42,
            sampler: &greedy,
        };
        let drafts = draft.propose(&self.model, &[anchor]);
        (reused, logits, drafts.unwrap().remove(0))
    }
    /// Keeps only what the cache file holds, and fills the GPU with another
    /// conversation.
    fn restart(&mut self) {
        let path = std::env::temp_dir().join(format!("glimmer-restart-{}", std::process::id()));
        let root = self.root.clone();
        let file = HostCache::file(&path, &[&root], &self.seats[0].slot);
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
        for seat in &mut self.seats {
            seat.slot.clear(&self.model.gpu).unwrap();
        }
    }
    /// Pads the first text of a question until its last token starts a
    /// chunk. A server that resumes there repeats the arithmetic of a cold
    /// run, so the results must be equal to the bit.
    fn align(&mut self, request: &mut Value) -> Transcript {
        let prompt = self.prompt(request);
        // Only an opening that is worth saving is read on its own.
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
    engine.read(&plain, false);
    engine.forget();
    let displacing = engine.prompt(&other());
    engine.results(&displacing);

    let prompt = engine.prompt(&question("Which language is this?"));
    let opening = engine.prompt.first_message(&prompt.ids);
    assert!(opening >= WORTH_SAVING);
    let (reused, logits, _) = engine.results(&prompt);
    assert_eq!(reused, opening);
    let context = engine.seats[0].slot.context.as_ref().unwrap();
    assert_eq!(context.oldest(prompt.ids.len()), opening);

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
        engine.read(&start, false);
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
fn copies_of_the_head_follow_once_memory_is_free() {
    let other_program = Buffer::new(10 << 30).unwrap();
    let mut engine = engine(0);
    engine.retry_heads();
    assert!(engine.heads_missing);
    drop(other_program);
    engine.retry_heads();
    assert!(!engine.heads_missing);
}
/// No error passes for a reply, and the server ends so that another can start.
#[test]
#[ignore = "requires both checkpoints and exclusive GPU access"]
fn a_gpu_that_stopped_working_ends_the_engine() {
    // The error lasts as long as the process, so another one gets it.
    const CHILD: &str = "OUTSHINE_TEST_BREAKS_GPU";
    if std::env::var_os(CHILD).is_none() {
        let name = "engine::tests::a_gpu_that_stopped_working_ends_the_engine";
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--ignored"])
            .env(CHILD, "1")
            .status();
        assert!(child.unwrap().success());
        return;
    }
    let engine = engine(0);
    let (jobs, receiver) = mpsc::sync_channel(1);
    let (events, mut replies) = channel(EVENTS);
    let (job, _accepted) = job(events, &other());
    assert!(jobs.send(job).is_ok());
    drop(jobs);
    let astray = Buffer::astray(2 * 6656);
    let gpu = &engine.model.gpu;
    gpu.norm(&astray, None, None, &astray, 1, 6656, 1e-6, 0)
        .unwrap();
    let error = engine.run(&receiver).unwrap_err();
    assert_eq!(error.to_string(), "the GPU stopped working");
    let sent: Vec<_> = std::iter::from_fn(|| replies.try_recv().ok()).collect();
    assert_eq!(sent.last().unwrap()["type"], "error");
}
#[test]
#[ignore = "requires both checkpoints and exclusive GPU access"]
fn a_client_that_stops_reading_loses_its_reply() {
    let mut engine = engine(0);
    let mut stream = other();
    stream["stream"] = true.into();
    let mut stalled = engine.submit_to(channel(8), &stream);
    engine.finish();
    let sent: Vec<_> = std::iter::from_fn(|| stalled.try_recv().ok()).collect();
    assert_eq!(sent.len(), 8);
    let mut next = engine.submit(&other());
    engine.finish();
    reply(&mut next);
}
#[test]
#[ignore = "requires both checkpoints and exclusive GPU access"]
fn cancelled_prompts_continue_where_they_stopped() {
    let mut engine = engine(0);
    let prompt = engine.prompt(&request(source(0, 150), source(150, 150).into()));
    let (_, logits, drafts) = engine.results(&prompt);
    engine.forget();
    let seat = engine.seat(&prompt, true);
    for _ in 0..10 {
        assert!(engine.read_chunk(seat).unwrap().is_none());
    }
    engine.end(seat, Err(anyhow::anyhow!("client disconnected")));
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
fn a_cancelled_prompt_goes_on_in_its_seat() {
    let mut engine = engine_for(2, 2 * CONTEXT, 0);
    let prompt = engine.prompt(&request(source(0, 150), source(150, 600).into()));
    let seat = engine.seat(&prompt, true);
    while engine.seats[seat].slot.sequence.position < 2 * WORTH_SAVING {
        assert!(engine.read_chunk(seat).unwrap().is_none());
    }
    let read = engine.seats[seat].slot.sequence.position;
    assert!(read < prompt.ids.len() / 2);
    engine.end(seat, Err(anyhow::anyhow!("client disconnected")));
    let (again, reused, _) = engine.read(&prompt, true);
    assert_eq!((again, reused), (seat, read));
}

/// A picture as a block of a message. Each `shade` gives another one.
fn picture(shade: u8) -> Value {
    let mut png = std::io::Cursor::new(Vec::new());
    image::RgbImage::from_fn(224, 112, |x, y| {
        let [x, y] = [x, y].map(|c| u8::try_from(c).unwrap());
        image::Rgb([x, y, shade])
    })
    .write_to(&mut png, image::ImageFormat::Png)
    .unwrap();
    let data = base64::engine::general_purpose::STANDARD.encode(png.into_inner());
    json!({"type":"image","source":{"type":"base64","media_type":"image/png","data":data}})
}
#[test]
#[ignore = "requires both checkpoints and exclusive GPU access"]
fn images_return_from_host_memory() {
    let mut engine = engine(4 << 30);
    let mut question = request(
        source(0, 200),
        json!([
            {"type":"text","text":"Describe the picture."},
            picture(90),
            {"type":"text","text":"Name its colors."}
        ]),
    );
    let prompt = engine.align(&mut question);
    assert!(
        prompt
            .ids
            .iter()
            .any(|&id| engine.prompt.is_placeholder(id))
    );
    let (_, logits, drafts) = engine.results(&prompt);
    let displacing = engine.prompt(&other());
    engine.results(&displacing);

    let prompt = engine.prompt(&question);
    let (reused, restored, restored_drafts) = engine.results(&prompt);
    assert_eq!(reused, prompt.ids.len() - 1);
    assert!(restored == logits, "logits differ after restoring an image");
    assert_eq!(restored_drafts, drafts);
}

/// A conversation whose latest tokens lie where the rings begin.
fn wrapped(engine: &mut Engine) -> Transcript {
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
    prompt
}
#[test]
#[ignore = "requires both checkpoints and exclusive GPU access"]
fn a_conversation_moves_to_the_host_while_the_next_prompt_runs() {
    // The next request saves it, or it is still being saved after a pause.
    for paused in [false, true] {
        let mut engine = engine(4 << 30);
        let prompt = wrapped(&mut engine);
        let (_, logits, drafts) = engine.results(&prompt);
        let displacing = engine.prompt(&other());
        if paused {
            engine.back_up();
        }
        engine.results(&displacing);
        let (reused, restored, restored_drafts) = engine.results(&prompt);
        assert_eq!(reused, prompt.ids.len() - 1);
        assert!(restored == logits, "logits differ after the move, {paused}");
        assert_eq!(restored_drafts, drafts);
    }
}

/// Rows of the model's rings, then of the drafter's, for tokens before they wrap.
fn kv(engine: &Engine, tokens: Range<usize>) -> Vec<Vec<u8>> {
    let slot = &engine.seats[0].slot;
    let rings = slot.sequence.ring_kv(Access::Read);
    rings
        .chain(slot.context.as_ref().unwrap().ring_kv())
        .map(|r| {
            let bytes = r.buffer.read(tokens.end * r.width * 2).unwrap();
            bytes[tokens.start * r.width * 2..].to_vec()
        })
        .collect()
}
/// The full pages of codes for the first `tokens` tokens on a seat.
fn codes(engine: &Engine, seat: usize, tokens: usize) -> Vec<Vec<u8>> {
    let page = |i| {
        let (pages, start) = engine.seats[seat].slot.sequence.page(i);
        let bytes = pages.read(start * 2 + PAGE_BYTES).unwrap();
        bytes[start * 2..].to_vec()
    };
    (0..tokens / PAGE_TOKENS).map(page).collect()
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
    let expected = kv(&engine, window.clone());
    let expected_codes = codes(&engine, 0, tokens);
    assert_ne!(expected_codes.len(), 0);

    engine.restart();
    let (reused, restored, restored_drafts) = engine.results(&prompt);
    assert_eq!(reused, tokens - 1);
    assert!(restored == logits, "logits differ after the restart");
    assert_eq!(restored_drafts, drafts);
    assert_eq!(codes(&engine, 0, tokens), expected_codes);
    let read = kv(&engine, window);
    for (i, (kept, read)) in expected.iter().zip(read).enumerate() {
        assert!(*kept == read, "buffer {i} differs after the restart");
    }
}

#[test]
#[ignore = "requires both checkpoints and exclusive GPU access"]
fn only_a_server_that_was_used_writes_the_cache_file() {
    let mut engine = engine(4 << 30);
    let first = engine.prompt(&request(source(0, 200), "Go on.".into()));
    engine.results(&first);
    let path = std::env::temp_dir().join(format!("outshine-unused-{}", std::process::id()));
    let mut stored = |use_it: &dyn Fn(&mut Engine)| {
        let root = engine.root.clone();
        let file = HostCache::file(&path, &[&root], &engine.seats[0].slot);
        engine.cache_file = Some(file.unwrap());
        engine.open_cache();
        use_it(&mut engine);
        engine.store_cache();
        engine.forget();
        engine.host_cache = HostCache::new(4 << 30);
        // Every write makes another file.
        std::fs::metadata(&path).unwrap().ino()
    };
    let written = stored(&|_| {});
    assert_eq!(stored(&|_| {}), written);
    let used = stored(&|engine| {
        let prompt = engine.prompt(&other());
        engine.results(&prompt);
    });
    assert_ne!(used, written);
    std::fs::remove_file(path).unwrap();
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
    let mut received = engine.submit(&question);
    let mut events = 0;
    while events < 40 {
        assert!(!engine.is_idle(), "the reply ended before the stop");
        engine.step();
        events += std::iter::from_fn(|| received.try_recv().ok()).count();
    }
    drop(received);
    engine.finish();
    let live = engine.seats[0].slot.live.clone();
    let tokens = live.ids.len();
    assert!(tokens > prompt.ids.len());
    let last = tokens - 1..tokens;
    let cut = kv(&engine, last.clone());
    engine.restart();
    let stored = engine.host_cache.transcripts().any(|t| t.ids == live.ids);
    assert!(stored, "the reply was not stored");

    engine.host_cache = HostCache::new(0);
    engine.forget();
    engine.read(&live, true);
    let target = cut.len()
        - engine.seats[0]
            .slot
            .context
            .as_ref()
            .unwrap()
            .ring_kv()
            .count();
    let floats = |bytes: &[u8]| -> Vec<f32> {
        let pairs = bytes.as_chunks::<2>().0.iter();
        pairs
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
            .collect()
    };
    let cold = kv(&engine, last);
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
    let mut received = engine.submit(&question);
    engine.finish();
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

/// The reply's text and the reason for its end.
fn reply(received: &mut Receiver<Value>) -> (Value, Value) {
    let events: Vec<_> = std::iter::from_fn(|| received.try_recv().ok()).collect();
    let result = events.iter().find(|event| event["type"] == "result");
    let message = &result.unwrap_or_else(|| panic!("{events:?}"))["message"];
    (message["content"].clone(), message["stop_reason"].clone())
}
/// Questions about different parts of this repository's source, of different length.
fn questions(system: &str) -> Vec<Value> {
    let question = |(skip, lines): (usize, usize)| {
        let text = format!("{}\n\nWhat is this code for?", source(skip, lines));
        request(system.into(), text.into())
    };
    [(100, 60), (400, 300), (900, 20), (1200, 150)]
        .map(question)
        .into()
}

#[test]
#[ignore = "requires both checkpoints and exclusive GPU access"]
fn conversations_side_by_side_keep_to_their_own_text() {
    let mut engine = engine_for(4, 2 * CONTEXT, 0);
    // The shortest prompt is read first and gets the longest reply, so that all of them run
    // together.
    let texts = [(100, 200), (330, 130), (905, 90), (1210, 60)].map(|(skip, n)| source(skip, n));
    let mut i = 0;
    let codes = texts.map(|text| {
        let context = source(400 * i, [10, 100, 160, 210][i]);
        i += 1;
        [context, text]
    });
    let ask = |[context, text]: &[String; 2]| {
        let task = "Repeat this code exactly, with nothing before or after it:";
        let message = format!("{context}\n\n{task}\n{text}");
        let mut question = request("Copy code.".into(), message.into());
        question["max_tokens"] = json!(6000);
        engine.submit(&question)
    };
    let mut received: Vec<_> = codes.iter().map(ask).collect();
    let mut most = 0;
    while !engine.is_idle() {
        engine.step();
        most = most.max(engine.seats.iter().filter(|seat| seat.replies()).count());
    }
    assert_eq!(most, 4, "the replies did not run together");
    for (code, received) in codes.iter().zip(&mut received) {
        let (content, _) = reply(received);
        let content = content.as_array().unwrap();
        let copy = content.iter().find_map(|block| block["text"].as_str());
        let (code, copy) = (code.join("\n"), copy.unwrap_or_default());
        // How much it repeats is up to the model, which also gets a token wrong now and
        // then when it runs alone.
        let strays = copy.lines().filter(|line| !code.contains(line.trim()));
        assert!(
            copy.lines().count() > 10 && strays.count() <= 2,
            "{copy}\n\nis not from\n\n{code}"
        );
    }
}

/// The tokens of each prompt with its reply, once all of them are answered.
fn answered(engine: &mut Engine, questions: &[Value]) -> Vec<Transcript> {
    let _received: Vec<_> = questions.iter().map(|q| engine.submit(q)).collect();
    engine.finish();
    let answered = questions.iter().map(|question| {
        let prompt = engine.prompt(question);
        let live = engine.seats.iter().map(|seat| &seat.slot.live);
        let mut own = live.filter(|live| live.common(&prompt) == prompt.ids.len());
        own.next().unwrap().clone()
    });
    answered.collect()
}

/// How many rows a round verifies depends on the other conversations, and with it the
/// rounding. Reading one prompt in other chunks moves its best logits by up to 2.7, so
/// replies may part where two tokens are about as good, but nowhere else.
#[test]
#[ignore = "requires both checkpoints and exclusive GPU access"]
fn conversations_side_by_side_differ_from_alone_only_at_ties() {
    let mut engine = engine_for(4, 4 * CONTEXT, 0);
    let mut questions = questions(&source(0, 200));
    for question in &mut questions {
        question["max_tokens"] = json!(1500);
    }
    let mut alone = Vec::new();
    for question in &questions {
        engine.forget();
        alone.extend(answered(&mut engine, std::slice::from_ref(question)));
    }
    engine.forget();
    let together = answered(&mut engine, &questions);
    for (alone, together) in alone.iter().zip(&together) {
        let same = alone.common(together);
        let (Some(&a), Some(&b)) = (alone.ids.get(same), together.ids.get(same)) else {
            continue;
        };
        let mut before = alone.clone();
        before.truncate(same);
        engine.forget();
        let (_, logits, _) = engine.results(&before);
        let best = logits.iter().copied().fold(f32::MIN, f32::max);
        let [a, b] = [a, b].map(|token| best - logits[token as usize]);
        assert!(
            a.max(b) < 2.,
            "at token {same}, {a} and {b} below the best one"
        );
    }
}

#[test]
#[ignore = "requires both checkpoints and exclusive GPU access"]
fn parallel_requests_read_a_shared_system_prompt_once() {
    // Without a host cache only the GPU can pass it on.
    let mut engine = engine_for(4, 4 * CONTEXT, 0);
    let questions = questions(&source(0, 200));
    let prompts: Vec<_> = questions.iter().map(|q| engine.prompt(q)).collect();
    let opening = engine.prompt.first_message(&prompts[0].ids);
    let cold: Vec<_> = prompts
        .iter()
        .map(|prompt| {
            engine.forget();
            engine.results(prompt)
        })
        .collect();
    engine.forget();
    let _received: Vec<_> = questions.iter().map(|q| engine.submit(q)).collect();
    let mut reused = vec![0; engine.seats.len()];
    while !engine.is_idle() {
        engine.step();
        for (reused, seat) in reused.iter_mut().zip(&engine.seats) {
            *reused = seat.turn.as_ref().map_or(*reused, |turn| turn.reused);
        }
    }
    reused.sort_unstable();
    assert_eq!(reused[0], 0);
    assert!(reused[1] >= opening, "{reused:?} of {opening}");

    // What a slot takes over from another one must be what it would compute.
    let slot = &engine.seats[0].slot;
    let first = prompts
        .iter()
        .position(|p| slot.live.common(p) == p.ids.len());
    let next = (first.unwrap() + 1) % prompts.len();
    for seat in &mut engine.seats[1..] {
        seat.slot.clear(&engine.model.gpu).unwrap();
    }
    engine.seats[0].slot.rewind(opening);
    engine.seats[0].slot.settle();
    engine.seats[0].reply = CONTEXT;
    let (seat, reused, logits) = engine.read(&prompts[next], true);
    assert_ne!(seat, 0);
    assert_eq!(reused, opening);
    assert!(logits == cold[next].1, "logits differ after a copy");
}

/// Pages that two seats hold together.
fn shared_pages(engine: &Engine, [a, b]: [usize; 2]) -> usize {
    let pages = |seat: usize| engine.seats[seat].slot.sequence.pages();
    pages(a).filter(|page| pages(b).any(|p| p == *page)).count()
}
/// `prompt` up to token `end`, then other text of two chunks and a token.
fn branch(prompt: &Transcript, end: usize, first: u32) -> Transcript {
    let mut branch = prompt.clone();
    branch.truncate(end);
    branch.ids.extend((first..).take(2 * CHUNK + 1));
    branch
}
#[test]
#[ignore = "requires both checkpoints and exclusive GPU access"]
fn a_fork_and_its_original_hold_their_beginning_together() {
    // The pages of one full context, too few for two conversations of this length.
    let mut engine = engine_for(2, CONTEXT, 0);
    let text = json!([{"type":"text","text":source(0, 1300)}]);
    let long = engine.align(&mut request("Review code.".into(), text));
    let tokens = long.ids.len();
    assert!(2 * tokens > CONTEXT && tokens + 2 * PAGE_TOKENS < CONTEXT);
    let (original, _, _) = engine.read(&long, true);
    let kept = codes(&engine, original, tokens);

    let start = tokens - 1 - 8 * CHUNK;
    let fork = branch(&long, start, 1000);
    let (seat, reused, forked) = engine.read(&fork, true);
    assert_ne!(seat, original);
    assert_eq!(reused, start);
    let both = [original, seat];
    assert_eq!(shared_pages(&engine, both), start / PAGE_TOKENS);
    assert!(codes(&engine, original, tokens) == kept, "the fork wrote");

    // Now the original goes back to the middle of a page that both hold.
    let middle = (start / PAGE_TOKENS - 1) * PAGE_TOKENS + 3 * CHUNK;
    let kept = codes(&engine, seat, fork.ids.len());
    let early = branch(&long, middle, 5000);
    let (seat, reused, rewound) = engine.read(&early, true);
    assert_eq!((seat, reused), (original, middle));
    assert_eq!(shared_pages(&engine, both), middle / PAGE_TOKENS);
    let other = codes(&engine, both[1], fork.ids.len());
    assert!(other == kept, "the original wrote");

    for (prompt, logits) in [(fork, forked), (early, rewound)] {
        engine.forget();
        assert_eq!(engine.pool.free(), engine.pool.size());
        let (_, reused, cold) = engine.read(&prompt, true);
        assert_eq!(reused, 0);
        assert!(logits == cold, "logits differ after sharing pages");
    }
}
/// The rings of the slot have moved on, and those on the host have no use for a second
/// copy of the pages.
#[test]
#[ignore = "requires both checkpoints and exclusive GPU access"]
fn an_opening_from_the_host_goes_on_with_the_pages_of_a_slot() {
    let mut engine = engine_for(2, 2 * CONTEXT, 4 << 30);
    let ask = |lines| request(source(0, 300), source(300, lines).into());
    let [long, short] = [1300, 30].map(|lines| engine.prompt(&ask(lines)));
    let opening = engine.prompt.first_message(&long.ids);
    assert!(opening > PAGE_TOKENS);
    let (first, _, _) = engine.read(&long, true);
    assert!(!engine.seats[first].slot.sequence.can_resume(opening));
    let (second, reused, logits) = engine.read(&short, true);
    assert_eq!(reused, opening);
    let shared = shared_pages(&engine, [first, second]);
    assert_eq!(shared, opening / PAGE_TOKENS);
    engine.forget();
    engine.host_cache = HostCache::new(0);
    let (_, reused, cold) = engine.read(&short, true);
    assert_eq!(reused, 0);
    assert!(logits == cold, "logits differ after sharing an opening");
}

/// Tokens of all replies that are running.
fn replied(engine: &Engine) -> usize {
    let turns = engine.seats.iter().filter_map(|seat| seat.turn.as_ref());
    let replies = turns.filter_map(|turn| turn.reply.as_ref());
    replies.map(|reply| reply.tokens).sum()
}
#[test]
#[ignore = "requires both checkpoints and exclusive GPU access"]
fn a_reply_goes_on_while_images_are_encoded() {
    let mut engine = engine_for(2, 2 * CONTEXT, 0);
    let mut question = questions("Review code.").remove(0);
    question["max_tokens"] = json!(4000);
    let _first = engine.submit(&question);
    while !engine.seats.iter().any(Seat::replies) {
        engine.step();
    }
    let pictures = (0..5).map(picture).collect();
    let (events, mut second) = channel(EVENTS);
    let (job, _accepted) = job(events, &request("Describe.".into(), pictures));
    engine.accept(job);
    let mut steps = 0;
    while !engine.arriving.is_empty() {
        let before = replied(&engine);
        engine.step();
        assert!(replied(&engine) > before, "the reply stood still");
        steps += 1;
    }
    assert!(steps >= 5);
    engine.finish();
    reply(&mut second);
}

#[test]
#[ignore = "requires both checkpoints and exclusive GPU access"]
fn a_reply_goes_on_while_another_prompt_is_read() {
    let mut engine = engine_for(2, 2 * CONTEXT, 0);
    let mut question = questions("Review code.").remove(0);
    question["max_tokens"] = json!(4000);
    let _first = engine.submit(&question);
    while !engine.seats.iter().any(Seat::replies) {
        engine.step();
    }
    let _second = engine.submit(&request("Review code.".into(), source(300, 400).into()));
    let mut chunks = 0;
    loop {
        let before = replied(&engine);
        engine.step();
        if !engine.seats.iter().any(|seat| seat.unread().is_some()) {
            break;
        }
        assert!(replied(&engine) > before, "the reply stood still");
        chunks += 1;
    }
    assert!(chunks > 10);
}

#[test]
#[ignore = "requires both checkpoints and exclusive GPU access"]
fn only_replies_shorten_the_chunks_of_a_prompt() {
    let mut engine = engine_for(2, 2 * CONTEXT, 0);
    let _long = engine.submit(&request("Review code.".into(), source(300, 400).into()));
    engine.step();
    let reader = engine.seats.iter().position(|seat| seat.unread().is_some());
    let chunk = |engine: &mut Engine| {
        // As slow as after a million tokens.
        engine.pace.learn(CHUNK, 0, Duration::from_millis(200));
        let before = engine.seats[reader.unwrap()].unread().unwrap();
        engine.step();
        before - engine.seats[reader.unwrap()].unread().unwrap()
    };
    assert_eq!(chunk(&mut engine), CHUNK);

    let mut question = request("Be brief.".into(), "Count to one hundred.".into());
    question["max_tokens"] = json!(4000);
    let first = engine.submit(&question);
    while !engine.seats.iter().any(Seat::replies) {
        engine.step();
    }
    assert_eq!(chunk(&mut engine), CHUNK / 2);
    drop(first);
    engine.step();
    assert_eq!(chunk(&mut engine), CHUNK);
}
#[test]
#[ignore = "requires both checkpoints and exclusive GPU access"]
fn a_short_prompt_overtakes_a_long_one() {
    let mut engine = engine_for(2, 2 * CONTEXT, 0);
    let long = request("Review code.".into(), source(0, 1200).into());
    let _long = engine.submit(&long);
    engine.step();
    let short = request("Be brief.".into(), source(0, 200).into());
    let chunks = engine.prompt(&short).ids.len().div_ceil(CHUNK);
    let _short = engine.submit(&short);
    let mut steps = 0;
    while !engine.seats.iter().any(Seat::replies) {
        engine.step();
        steps += 1;
    }
    let reading = engine.seats.iter().find_map(Seat::unread);
    assert!(reading.unwrap() > 0, "the long prompt was read first");
    assert!(steps > chunks, "the long prompt stood still");
    assert!(steps <= 2 * chunks, "{steps} steps for {chunks} chunks");
}

#[test]
#[ignore = "requires both checkpoints and exclusive GPU access"]
fn conversations_that_need_the_same_pages_take_turns() {
    // The pages of one full context for two seats.
    let mut engine = engine_for(2, CONTEXT, 4 << 30);
    let mut long = [(0, 1300), (900, 1300)].map(|(skip, lines)| {
        let mut question = request(
            "Review code.".into(),
            json!([{"type":"text","text":source(skip, lines)}]),
        );
        question["max_tokens"] = json!(20);
        question
    });
    let prompts = long.each_mut().map(|question| engine.align(question));
    let tokens = prompts.each_ref().map(|prompt| prompt.ids.len());
    assert!(tokens.iter().all(|&n| n < CONTEXT) && tokens.iter().sum::<usize>() > CONTEXT);
    let mut received = long.each_ref().map(|question| engine.submit(question));
    let mut most = 0;
    while !engine.is_idle() {
        engine.step();
        most = most.max(
            engine
                .seats
                .iter()
                .filter(|seat| seat.turn.is_some())
                .count(),
        );
    }
    assert_eq!(most, 1, "both ran on the pages of one");
    for received in &mut received {
        assert_eq!(reply(received).1, "max_tokens");
    }
    // The first one had to leave and comes back as it was.
    let (reused, restored, drafts) = engine.results(&prompts[0]);
    assert_eq!(reused, tokens[0] - 1);
    engine.forget();
    engine.host_cache = HostCache::new(0);
    let (_, cold, cold_drafts) = engine.results(&prompts[0]);
    assert!(restored == cold, "logits differ after the move");
    assert_eq!(drafts, cold_drafts);
}

#[test]
#[ignore = "requires both checkpoints and exclusive GPU access"]
fn a_claimed_page_stays_with_its_reply() {
    let mut engine = engine_for(3, CONTEXT, 0);
    // The rows of the first round already reach into the next page.
    let [first, second, rest] = [0, 600, 900].map(|skip| {
        let mut prompt = engine.prompt(&request(source(skip, 400), "Go on.".into()));
        prompt.truncate(PAGE_TOKENS - 10);
        engine.seat(&prompt, true)
    });
    let held = |engine: &Engine, seat: usize| engine.seats[seat].slot.sequence.pages().len();
    let others = held(&engine, first) + held(&engine, second);
    let most = (engine.pool.size() - others) * PAGE_TOKENS;
    assert!(engine.claim(rest, most).unwrap());
    for seat in [first, second] {
        assert!(engine.claim(seat, PAGE_TOKENS - 10 + VERIFY_ROWS).unwrap());
    }
    let one_less = most - PAGE_TOKENS;
    engine.seats[rest].slot.sequence.release(one_less);
    assert!(engine.claim(first, 2 * PAGE_TOKENS + 1).unwrap());
    assert!(!engine.claim(second, 2 * PAGE_TOKENS + 1).unwrap());
    assert_eq!(held(&engine, first), 3);
}

/// What clients do to the engine.
#[derive(Clone, Debug)]
enum Act {
    /// The client of a conversation asks about some lines of code, after the messages it
    /// keeps. If its last request still runs, it hangs up first.
    Ask {
        client: usize,
        kept: Index,
        lines: (usize, usize),
        max_tokens: usize,
    },
    /// A client goes on with the conversation of another one, as a subagent does.
    Fork(usize, usize),
    HangUp(usize),
    Steps(usize),
    /// No requests for a while, which ends before or after so many parts of a backup.
    Pause(usize),
    Restart,
}
const CLIENTS: usize = 6;
fn act() -> impl Strategy<Value = Act> {
    let lines = (0..1000usize, 1..400usize);
    let ask = (0..CLIENTS, any::<Index>(), lines, 1..300usize);
    prop_oneof![
        6 => ask.prop_map(|(client, kept, lines, max_tokens)| Act::Ask { client, kept, lines, max_tokens }),
        2 => (0..CLIENTS, 0..CLIENTS).prop_map(|(from, to)| Act::Fork(from, to)),
        2 => (0..CLIENTS).prop_map(Act::HangUp),
        6 => (1..80usize).prop_map(Act::Steps),
        1 => (0..60usize).prop_map(Act::Pause),
        1 => Just(Act::Restart),
    ]
}
#[derive(Default)]
struct Client {
    messages: Vec<Value>,
    received: Option<Receiver<Value>>,
}
impl Client {
    /// Takes the reply if it is complete.
    fn receive(&mut self) {
        let Some(received) = &mut self.received else {
            return;
        };
        let events: Vec<_> = std::iter::from_fn(|| received.try_recv().ok()).collect();
        assert!(
            events.iter().all(|event| event["type"] != "error"),
            "{events:?}"
        );
        if let Some(result) = events.iter().find(|event| event["type"] == "result") {
            let content = result["message"]["content"].clone();
            self.messages
                .push(json!({"role":"assistant","content":content}));
            self.received = None;
        }
    }
}

/// What the first layers hold of a conversation. Their numbers depend on little more than
/// the token and its position, so rounding hardly moves them, and a wrong token does.
struct Held {
    conversation: Transcript,
    /// The token of the first of `rows`, which hold its key and value in the first layer.
    oldest: usize,
    rows: Vec<Vec<f32>>,
    /// Codes of the first global layer.
    tiles: Vec<Vec<f32>>,
}
fn distance(a: &[f32], b: &[f32]) -> f32 {
    let error: f32 = a.iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum();
    (error / b.iter().map(|b| b * b).sum::<f32>()).sqrt()
}
impl Held {
    fn by(engine: &Engine, seat: usize) -> Self {
        let slot = &engine.seats[seat].slot;
        let (sequence, tokens) = (&slot.sequence, slot.sequence.position);
        assert_eq!(slot.live.ids.len(), tokens);
        let oldest = sequence.oldest_ring_token();
        let window = engine.model.config.sliding_window;
        assert!(
            oldest <= (tokens + 1).saturating_sub(window),
            "the next token cannot read its window"
        );
        let rings: Vec<_> = sequence.ring_kv(Access::Read).take(2).collect();
        let row = |ring: &Rows<'_>, floats: &[f32], token: usize| {
            floats[token % ring.slots * ring.width..][..ring.width].to_vec()
        };
        let floats = rings.iter().map(|ring| {
            let floats = ring.buffer.to_floats(ring.slots * ring.width);
            (ring, floats.unwrap())
        });
        let floats: Vec<_> = floats.collect();
        let rows = (oldest..tokens).map(|token| {
            let parts = floats.iter().map(|(ring, floats)| row(ring, floats, token));
            parts.collect::<Vec<_>>().concat()
        });
        let share = PAGE_BYTES / PAGE_LAYERS;
        let pages = sequence.coded() / PAGE_TOKENS;
        let tiles = (0..pages).flat_map(|i| {
            let (pages, start) = sequence.page(i);
            let bytes = pages.read(start * 2 + share).unwrap();
            let tiles = bytes[start * 2..].chunks(128 * 132);
            let codes = tiles.map(|tile| {
                let codes = tile[..128 * 128].iter();
                codes.map(|&code| f32::from(code.cast_signed())).collect()
            });
            codes.collect::<Vec<_>>()
        });
        Self {
            conversation: slot.live.clone(),
            oldest,
            rows: rows.collect(),
            tiles: tiles.collect(),
        }
    }
    /// The largest differences of a row and of a tile.
    fn distances(&self, other: &Self) -> [f32; 2] {
        let first = self.oldest.max(other.oldest);
        let rows = |held: &Self| held.rows[first - held.oldest..].to_vec();
        let most = |a: &[Vec<f32>], b: &[Vec<f32>]| {
            let distances = a.iter().zip(b).map(|(a, b)| distance(a, b));
            distances.fold(0., f32::max)
        };
        [
            most(&rows(self), &rows(other)),
            most(&self.tiles, &other.tiles),
        ]
    }
}

impl Engine {
    fn act(&mut self, clients: &mut [Client], act: &Act) {
        match *act {
            Act::Ask {
                client,
                ref kept,
                lines: (skip, lines),
                max_tokens,
            } => {
                let system = [source(0, 200), source(700, 60)][client % 2].clone();
                let client = &mut clients[client];
                client.received = None;
                // Whole turns, so that a question comes next.
                let turns = client.messages.len() / 2;
                client.messages.truncate(2 * kept.index(turns + 1));
                let mut question = request(system, source(skip, lines).into());
                let asked = question["messages"][0].clone();
                client.messages.push(asked);
                question["messages"] = json!(client.messages);
                question["max_tokens"] = json!(max_tokens);
                client.received = Some(self.submit(&question));
            }
            Act::Fork(from, to) => {
                // Clients with the same system prompt.
                let to = to / 2 * 2 + from % 2;
                clients[to].received = None;
                clients[to].messages = clients[from].messages.clone();
            }
            Act::HangUp(client) => clients[client].received = None,
            Act::Steps(steps) => (0..steps).for_each(|_| self.step()),
            Act::Pause(mut parts) => {
                self.finish();
                for seat in 0..self.seats.len() {
                    while parts > 0 && self.back_up_part(seat) {
                        parts -= 1;
                    }
                }
                if parts > 0 {
                    self.back_up();
                }
            }
            Act::Restart => {
                self.finish();
                let name = format!("outshine-acts-{}", std::process::id());
                let path = std::env::temp_dir().join(name);
                let root = self.root.clone();
                let file = HostCache::file(&path, &[&root], &self.seats[0].slot);
                self.cache_file = Some(file.unwrap());
                self.store_cache();
                self.forget();
                self.host_cache = HostCache::new(4 << 30);
                if path.exists() {
                    self.open_cache();
                    std::fs::remove_file(path).unwrap();
                }
            }
        }
        clients.iter_mut().for_each(Client::receive);
        let held = self.seats.iter().flat_map(|s| s.slot.sequence.pages());
        let pages = self.pool.free() + held.collect::<HashSet<_>>().len();
        assert_eq!(pages, CONTEXT / PAGE_TOKENS, "pages got lost");
    }
}

#[test]
#[ignore = "requires both checkpoints and exclusive GPU access"]
fn whatever_clients_do_every_slot_holds_its_conversation() {
    // The rings of eight conversations are the shortest, so that most prompts wrap.
    let mut engine = engine_for(8, CONTEXT, 4 << 30);
    engine.seats.truncate(3);
    let engine = RefCell::new(engine);
    let mut runner = TestRunner::new(ProptestConfig {
        failure_persistence: None,
        max_shrink_iters: 1000,
        max_shrink_time: 120_000,
        ..ProptestConfig::with_cases(cases(6))
    });
    let ran = runner.run(&vec(act(), 5..40), |acts| {
        let engine = &mut *engine.borrow_mut();
        // The last run may have failed anywhere.
        engine.waiting.clear();
        engine.seats.iter_mut().for_each(|seat| seat.turn = None);
        engine.forget();
        engine.host_cache = HostCache::new(4 << 30);
        let mut clients: Vec<_> = (0..CLIENTS).map(|_| Client::default()).collect();
        for act in acts {
            engine.act(&mut clients, &act);
        }
        engine.finish();
        clients.iter_mut().for_each(Client::receive);
        for client in &clients {
            prop_assert!(client.received.is_none(), "a request has no answer");
        }

        let used = |seat: &Seat| !seat.slot.live.ids.is_empty();
        let seats = (0..engine.seats.len()).filter(|&seat| used(&engine.seats[seat]));
        let mut held: Vec<_> = seats.map(|seat| Held::by(engine, seat)).collect();
        // Whole pages were copied ahead, and nothing can resume from them yet. The last token is
        // always read again, so of `WORTH_SAVING` tokens too few are left to bring back.
        let stored = engine.host_cache.transcripts();
        let stored = stored.filter(|t| t.ids.len() > WORTH_SAVING);
        let stored = stored.filter(|t| !t.ids.len().is_multiple_of(PAGE_TOKENS));
        let stored: Vec<_> = stored.cloned().collect();
        for conversation in stored.iter().take(4) {
            engine.forget();
            let (seat, reused, _) = engine.read(conversation, true);
            prop_assert_eq!(reused, conversation.ids.len() - 1);
            held.push(Held::by(engine, seat));
        }
        engine.host_cache = HostCache::new(0);
        for held in held {
            engine.forget();
            let (seat, reused, _) = engine.read(&held.conversation, true);
            prop_assert_eq!(reused, 0);
            let [row, tile] = held.distances(&Held::by(engine, seat));
            // Rounding moves them by up to 0.01 and 0.05, and one wrong token by more.
            prop_assert!(row < 0.05 && tile < 0.1, "{row} {tile}");
        }
        Ok(())
    });
    ran.unwrap_or_else(|error| panic!("{error}"));
}

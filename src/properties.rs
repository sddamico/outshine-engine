//! What has to hold for any input. The property tests and the fuzz targets of `fuzz`
//! share these checks, which panic where something does not hold.

use crate::{
    checkpoint, gemini,
    messages::{self, GeneratedCalls, Generation, MODEL, Output, Prepared},
    prompt::{Prompt, Transcript},
    responses,
    vision::{self, Media, PATCH, Patches},
};
use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{path::Path, sync::LazyLock};

const CHECKPOINT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/models/Muse-Glimmer-1.5-30B-NVFP4"
);
pub static PROMPT: LazyLock<Prompt> =
    LazyLock::new(|| Prompt::load(Path::new(CHECKPOINT)).expect("the checkpoint's tokenizer"));

/// The APIs that a client can speak.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Api {
    Messages,
    Responses,
    Gemini,
}
impl Api {
    pub const ALL: [Self; 3] = [Self::Messages, Self::Responses, Self::Gemini];

    fn prepare(self, request: Value) -> Result<Prepared> {
        match self {
            Self::Messages => messages::Request::deserialize(request)?,
            Self::Responses => responses::Request::deserialize(request)?.translate()?.0,
            Self::Gemini => gemini::Request::deserialize(request)?.translate(MODEL)?,
        }
        .prepare(1.)
    }
}

fn render(p: &Prompt, prepared: &Prepared) -> Result<String> {
    p.render(&prepared.messages, &prepared.tools, prepared.effort)
}
/// The control tokens among `ids`.
fn control(p: &Prompt, ids: &[u32]) -> Vec<String> {
    let first = p.token("<|begin_of_text|>").expect("a control token");
    let control = ids.iter().filter(|&&id| id >= first);
    control
        .map(|&id| p.decode(&[id]).expect("a known token"))
        .collect()
}

/// A request is refused or becomes a prompt in which only the template has written control
/// tokens: whole messages, and one placeholder for each image and video. Returns whether
/// there is a prompt.
pub fn request(api: Api, body: &[u8]) -> bool {
    let p = &*PROMPT;
    let Ok(body) = serde_json::from_slice(body) else {
        return false;
    };
    let Ok(prepared) = api.prepare(body) else {
        return false;
    };
    let Ok(text) = render(p, &prepared) else {
        return false;
    };
    let transcript = p.transcribe(&text, std::iter::empty()).expect("a prompt");
    let tokens = control(p, &transcript.ids);
    let mut tokens = tokens.iter().map(String::as_str);
    assert_eq!(tokens.next(), Some("<|begin_of_text|>"));
    let mut media = prepared.media.iter().map(|(media, _)| *media);
    let mut open = false;
    let mut last = "";
    for token in tokens {
        match token {
            "<|start|>" => assert!(!open, "a message starts in another one"),
            "<|message|>" => assert_eq!((open, last), (false, "<|start|>")),
            "<|eom|>" | "<|eot|>" => assert!(open, "{token} outside of a message"),
            _ => {
                let placeholder = media.next().map(Media::token);
                assert_eq!((open, Some(token)), (true, placeholder));
            }
        }
        open = match token {
            "<|message|>" => true,
            "<|eom|>" | "<|eot|>" => false,
            _ => open,
        };
        last = token;
    }
    assert_eq!((open, last), (false, "<|start|>"), "no reply can start");
    assert!(media.next().is_none(), "an image has no placeholder");
    true
}

/// The header of a safetensors file of `size` bytes is refused or keeps every tensor inside
/// the file.
pub fn safetensors(header: &[u8], size: u64) {
    let Ok(tensors) = checkpoint::tensors(header, size) else {
        return;
    };
    for tensor in tensors.values() {
        let [start, end] = tensor.data_offsets;
        assert!(start <= end && end <= size, "{tensor:?} of {size} bytes");
    }
}

/// The bytes of an image are refused or become the pixels that the encoder reads.
pub fn image(bytes: &[u8]) {
    let media = Media::Image;
    let Ok(image) = vision::decode(bytes) else {
        return;
    };
    let Ok(image) = vision::fit(&image, media) else {
        return;
    };
    let patches = Patches::of([&image; 2]);
    let values = patches.rows * patches.columns * 2 * 3 * PATCH * PATCH;
    assert_eq!(patches.pixels.len(), values);
    let normal = patches.pixels.iter().all(|value| value.abs() <= 1.);
    assert!(normal, "a pixel is out of range");
}

/// Tokens as a model could sample them. The tokenizer encodes `text` in pieces that end at
/// each `\u{1}`, and control tokens can be spelled out. Bytes that are no UTF-8 become the
/// tokens of single bytes.
pub fn sampled(p: &Prompt, text: &[u8]) -> Vec<u32> {
    let mut ids = Vec::new();
    for piece in text.split(|&b| b == 1) {
        for chunk in piece.utf8_chunks() {
            ids.extend(p.encode(chunk.valid()).expect("tokens"));
            ids.extend(chunk.invalid().iter().map(|&b| byte_token(p, b)));
        }
    }
    ids
}
/// GPT-2's alphabet has a letter for each byte. Those that no UTF-8 starts with, or only
/// goes on with, are Latin letters or follow them.
fn byte_token(p: &Prompt, byte: u8) -> u32 {
    let letter = match byte {
        0xa1..=0xac | 0xae..=0xff => char::from(byte),
        0x7f..=0xa0 => char::from_u32(u32::from(byte) - 0x7f + 0x121).expect("a letter"),
        _ => '\u{143}',
    };
    p.token(&letter.to_string()).expect("a token for each byte")
}

/// Assembles the blocks of a Messages stream, as Claude Code does.
#[derive(Default)]
pub struct Blocks {
    pub blocks: Vec<Value>,
    open: Option<String>,
}
impl Blocks {
    pub fn receive(&mut self, event: &Value) {
        let last = self.blocks.len().checked_sub(1);
        match event["type"].as_str().expect("a type") {
            "content_block_start" => {
                assert!(self.open.is_none(), "{event} in another block");
                assert_eq!(event["index"], self.blocks.len());
                self.blocks.push(event["content_block"].clone());
                self.open = Some(String::new());
            }
            "content_block_delta" => {
                assert_eq!(event["index"].as_u64(), last.map(|i| i as u64));
                let arguments = self.open.as_mut().expect("a delta in an open block");
                let delta = &event["delta"];
                let kind = delta["type"].as_str().expect("a type");
                if kind == "input_json_delta" {
                    arguments.push_str(delta["partial_json"].as_str().expect("text"));
                } else {
                    let field = kind.strip_suffix("_delta").expect("a delta");
                    let block = self.blocks.last_mut().expect("a block");
                    let Value::String(text) = &mut block[field] else {
                        panic!("{delta} in {block}");
                    };
                    text.push_str(delta[field].as_str().expect("text"));
                }
            }
            "content_block_stop" => {
                assert_eq!(event["index"].as_u64(), last.map(|i| i as u64));
                let arguments = self.open.take().expect("an open block stops");
                let block = self.blocks.last_mut().expect("a block");
                if block["type"] == "tool_use" {
                    block["input"] = serde_json::from_str(&arguments).expect("arguments");
                }
            }
            _ => {}
        }
    }
}
/// How the client got a reply.
pub struct Received {
    pub output: Output,
    pub events: Vec<Value>,
    /// The error that ended the reply, if any.
    pub failure: Option<String>,
}
/// The reply `ids` as the engine hands it on.
pub fn receive(p: &Prompt, ids: &[u32], generation: &Generation) -> Received {
    let mut output = Output::new(generation.stream, generation.reasoning);
    let mut events = Vec::new();
    let mut emit = |event| {
        events.push(event);
        Ok(())
    };
    let fed = ids.iter().try_for_each(|&id| {
        let ended = output.feed(
            id,
            p,
            &generation.tools,
            &generation.stop_sequences,
            &mut emit,
        );
        match ended {
            Ok(false) => Ok(()),
            Ok(true) => Err(None),
            Err(error) => Err(Some(error.to_string())),
        }
    });
    let failure = fed.err().flatten();
    if failure.is_none() {
        output.finish(&mut emit).expect("the end of the reply");
    }
    Received {
        output,
        events,
        failure,
    }
}

/// Whatever the model samples, the client gets a well-formed stream.
///
/// It has the blocks of the reply that is not streamed and no stop sequence, and what the
/// client sends back brings no control token into the next prompt.
pub fn reply(api: Api, reasoning: &str, stops: &[&str], text: &[u8]) {
    let mut session = Session::new(api, reasoning);
    let p = session.prompt;
    let ids = sampled(p, text);
    let mut generation = session.next_prompt().1;
    generation.stop_sequences = stops.iter().map(ToString::to_string).collect();
    let received = receive(p, &ids, &generation);
    generation.stream = false;
    let at_once = receive(p, &ids, &generation);
    generation.stream = true;

    let mut client = Blocks::default();
    for event in &received.events {
        client.receive(event);
    }
    let without_ids = |blocks: &[Value]| {
        let mut blocks = blocks.to_vec();
        for call in blocks.iter_mut().filter(|b| b["type"] == "tool_use") {
            call["id"].take();
        }
        blocks
    };
    assert_eq!(received.failure, at_once.failure);
    assert_eq!(client.blocks, received.output.blocks);
    assert_eq!(
        without_ids(&received.output.blocks),
        without_ids(&at_once.output.blocks)
    );
    assert_eq!(received.output.stop, at_once.output.stop);
    if received.failure.is_none() {
        assert!(client.open.is_none(), "a block stays open");
    }
    for block in client.blocks.iter().filter(|b| b["type"] == "text") {
        let text = block["text"].as_str().expect("text");
        assert!(!stops.iter().any(|s| text.contains(s)), "{text:?}");
    }

    session.receive(&received, &generation, true);
    let (next, _) = session.next_prompt();
    session.live = Transcript::default();
    let (cold, _) = session.next_prompt();
    assert_eq!(control(p, &next.ids), control(p, &cold.ids));
}

/// A client and a server without the model: `live` holds what its KV cache would.
pub struct Session {
    api: Api,
    pub prompt: &'static Prompt,
    pub request: Value,
    calls: GeneratedCalls,
    pub live: Transcript,
}
impl Session {
    /// `reasoning` is what a Messages client asks to see of it. The others ask for a
    /// summary or for nothing.
    #[must_use]
    pub fn new(api: Api, reasoning: &str) -> Self {
        let shown = reasoning == "summarized";
        let edit = json!({"type":"object","properties":{
            "path":{"type":"string"},"all":{"type":"boolean"},"code":{"type":"string"}}});
        let run = json!({"type":"object","properties":{
            "command":{"type":"string"},"limit":{"type":"number"},"options":{"type":"object"}}});
        let request = match api {
            Api::Messages => json!({
                "model":MODEL,"max_tokens":32000,"stream":true,
                "thinking":{"type":"adaptive","display":reasoning},
                "tools":[{"name":"Edit","input_schema":edit},{"name":"Run","input_schema":run}],
                "messages":[{"role":"user","content":"Fix the bug."}]}),
            Api::Responses => json!({
                "model":MODEL,"stream":true,
                "reasoning":{"summary":shown.then_some("auto")},
                "tools":[{"type":"function","name":"Edit","parameters":edit},
                    {"type":"function","name":"Run","parameters":run}],
                "input":[{"role":"user","content":"Fix the bug."}]}),
            Api::Gemini => json!({
                "generationConfig":{"thinkingConfig":{"includeThoughts":shown}},
                "tools":[{"functionDeclarations":[
                    {"name":"Edit","parametersJsonSchema":edit},
                    {"name":"Run","parametersJsonSchema":run}]}],
                "contents":[{"role":"user","parts":[{"text":"Fix the bug."}]}]}),
        };
        Self {
            api,
            prompt: &PROMPT,
            request,
            calls: GeneratedCalls::default(),
            live: Transcript::default(),
        }
    }
    #[must_use]
    pub fn next_prompt(&mut self) -> (Transcript, Generation) {
        let prepared = self.api.prepare(self.request.clone());
        let mut prepared = prepared.expect("the client's request");
        self.calls.restore(&mut prepared.messages);
        let text = render(self.prompt, &prepared).expect("a prompt");
        let known = std::iter::once(&self.live);
        let transcript = self.prompt.transcribe(&text, known);
        (transcript.expect("a transcript"), prepared.generation)
    }
    /// Pretends the model answers with `ids`, whose last token stays out of
    /// the KV cache when it was not drafted.
    pub fn turn(&mut self, ids: &[u32], drafted: bool) {
        let (prompt, generation) = self.next_prompt();
        self.live = prompt;
        let received = receive(self.prompt, ids, &generation);
        assert_eq!(received.failure, None);
        self.receive(&received, &generation, drafted);
    }
    fn receive(&mut self, received: &Received, generation: &Generation, drafted: bool) {
        assert!(generation.stream);
        let output = &received.output;
        self.calls.remember(&output.blocks);
        let finished = output.finished(self.prompt).expect("the finished messages");
        self.prompt
            .append_generated(&mut self.live, &output.ids, &finished)
            .expect("a transcript");
        self.live
            .truncate(self.live.ids.len() - usize::from(!drafted));
        let events = stream(&received.events);
        let (conversation, items) = match self.api {
            Api::Messages => ("messages", claude_code(&events)),
            Api::Responses => ("input", self.codex(&events)),
            Api::Gemini => ("contents", antigravity(&events)),
        };
        let conversation = self.request[conversation].as_array_mut();
        conversation.expect("a conversation").extend(items);
    }
    fn codex(&self, events: &[Value]) -> Vec<Value> {
        let request = responses::Request::deserialize(&self.request).expect("a request");
        let (_, mut translator) = request.translate().expect("a request");
        let events: Vec<_> = events.iter().flat_map(|e| translator.events(e)).collect();
        for (i, event) in events.iter().enumerate() {
            assert_eq!(event["sequence_number"], i);
        }
        let done = events
            .into_iter()
            .filter(|e| e["type"] == "response.output_item.done");
        let mut items: Vec<_> = done.map(|mut e| e["item"].take()).collect();
        assert_eq!(translator.into_response()["output"], json!(items));
        let calls = items.iter().filter(|i| i["type"] == "function_call");
        let mut results: Vec<_> = calls
            .map(|call| json!({"type":"function_call_output","call_id":call["call_id"],"output":"<|eot|>"}))
            .collect();
        if results.is_empty() {
            results.push(json!({"role":"user","content":"Go on."}));
        }
        items.extend(results);
        items
    }
}
/// The events of a whole reply with those of its content.
fn stream(content: &[Value]) -> Vec<Value> {
    let mut events = vec![
        json!({"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":1,"output_tokens":0}}}),
    ];
    events.extend_from_slice(content);
    events.extend([
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":1}}),
        json!({"type":"message_stop"}),
    ]);
    events
}
/// What Claude Code 2.1.355 sends after a reply: the assistant message and the results of
/// its calls.
fn claude_code(events: &[Value]) -> Vec<Value> {
    let mut client = Blocks::default();
    for event in events {
        client.receive(event);
    }
    let mut blocks = client.blocks;
    blocks.retain(|b| {
        let text = b["text"].as_str();
        text.is_none_or(|text| !text.trim().is_empty())
    });
    let mut results = Vec::new();
    for call in blocks.iter_mut().filter(|b| b["type"] == "tool_use") {
        send_back(call, "input");
        results.push(json!({"type":"tool_result","tool_use_id":call["id"],"content":"<|eot|>"}));
    }
    if results.is_empty() {
        results.push(json!({"type":"text","text":"Go on."}));
    }
    let mut messages = vec![json!({"role":"user","content":results})];
    if !blocks.is_empty() {
        messages.insert(0, json!({"role":"assistant","content":blocks}));
    }
    messages
}
/// What Antigravity's CLI sends after a reply.
fn antigravity(events: &[Value]) -> Vec<Value> {
    let mut translator = gemini::Translator::default();
    let chunks = events.iter().filter_map(|e| translator.chunk(e));
    let mut parts: Vec<_> = chunks
        .map(|mut chunk| chunk["candidates"][0]["content"]["parts"][0].take())
        .collect();
    let mut results = Vec::new();
    for call in parts.iter_mut().filter_map(|p| p.get_mut("functionCall")) {
        send_back(call, "args");
        results.push(json!({"functionResponse":{
            "id":call["id"],"name":call["name"],"response":{"output":"<|eot|>"}}}));
    }
    if results.is_empty() {
        results.push(json!({"text":"Go on."}));
    }
    vec![
        json!({"role":"model","parts":parts}),
        json!({"role":"user","parts":results}),
    ]
}
/// Changes the arguments of a call as clients do, which also fill in what the model left out.
fn send_back(call: &mut Value, arguments: &str) {
    let mut written = reprint(call[arguments].take());
    if call["name"] == "Edit"
        && let Value::Object(fields) = &mut written
    {
        fields.shift_insert(0, "replace_all".into(), json!(false));
    }
    call[arguments] = written;
}
/// JavaScript and JSON in Go have one number type.
fn reprint(value: Value) -> Value {
    match value {
        Value::Number(n) => {
            let text = format!("{}", n.as_f64().expect("a number"));
            serde_json::from_str(&text).expect("a number")
        }
        Value::Array(a) => a.into_iter().map(reprint).collect(),
        Value::Object(o) => o.into_iter().map(|(k, v)| (k, reprint(v))).collect(),
        plain @ (Value::Null | Value::Bool(_) | Value::String(_)) => plain,
    }
}

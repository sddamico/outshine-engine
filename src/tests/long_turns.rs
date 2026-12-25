//! Host time of a turn after a million tokens, stage by stage:
//! `cargo test --release host_time -- --ignored --nocapture`. Needs no GPU.
//!
//! `OUTSHINE_LONG_TEXT` names a file whose lines become the results of the tools, and
//! `OUTSHINE_LONG_BYTES` says how much of it.

use super::prompt;
use crate::{
    copy::Text,
    gemini,
    messages::{GeneratedCalls, MODEL, Prepared, Request},
    prompt::Generated,
    responses,
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde_json::{Value, json};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

/// Bytes of a tool result. Short ones make many messages, as in real sessions.
const RESULT: usize = 2 << 10;

/// One step of an agent: it thinks, says something, calls a tool and gets a result.
struct Step {
    reasoning: String,
    text: String,
    call: (String, Value),
    result: String,
}
/// Steps whose results are pieces of `text`, about `bytes` bytes in all.
fn steps(text: &str, bytes: usize) -> Vec<Step> {
    let lines: Vec<_> = text.lines().collect();
    let mut steps = Vec::new();
    let (mut at, mut total) = (0, 0);
    while total < bytes {
        let mut result = String::new();
        while result.len() < RESULT {
            let line = lines[at % lines.len()];
            at += 1;
            result.extend([&at.to_string(), "\t", line, "\n"]);
        }
        total += result.len();
        let i = steps.len();
        steps.push(Step {
            reasoning: format!(
                "Part {i} has to come next, as {} builds on it.",
                lines[at % 997]
            ),
            text: format!("Reading part {i}."),
            call: (
                format!("toolu_{i}"),
                json!({"file_path":format!("/work/src/part_{i}.rs"),"offset":at,"limit":120}),
            ),
            result,
        });
    }
    steps
}
fn tools() -> Vec<Value> {
    let tool = |i| {
        json!({"name":if i == 0 {"Read".into()} else {format!("Tool{i}")},
            "description":"Reads a part of a file. ".repeat(40),
            "input_schema":{"type":"object","properties":{
                "file_path":{"type":"string","description":"The absolute path"},
                "offset":{"type":"integer"},"limit":{"type":"integer"}},"required":["file_path"]}})
    };
    (0..20).map(tool).collect()
}
fn system() -> String {
    "You are a coding agent. Be brief and exact.\n".repeat(400)
}
fn signature(reasoning: &str) -> String {
    format!("glimmer-reasoning.v1:{}", BASE64.encode(reasoning))
}
fn messages_body(steps: &[Step]) -> Vec<u8> {
    let mut messages = vec![json!({"role":"user","content":"Review this project."})];
    for step in steps {
        messages.push(json!({"role":"assistant","content":[
            {"type":"thinking","thinking":step.reasoning,"signature":signature(&step.reasoning)},
            {"type":"text","text":step.text},
            {"type":"tool_use","id":step.call.0,"name":"Read","input":step.call.1}]}));
        messages.push(json!({"role":"user","content":[
            {"type":"tool_result","tool_use_id":step.call.0,"content":step.result}]}));
    }
    let body = json!({"model":MODEL,"max_tokens":32000,"stream":true,"system":system(),
        "tools":tools(),"thinking":{"type":"adaptive"},"messages":messages});
    body.to_string().into_bytes()
}
fn responses_body(steps: &[Step]) -> Vec<u8> {
    let mut input = vec![json!({"role":"user","content":"Review this project."})];
    for step in steps {
        input.extend([
            json!({"type":"reasoning","summary":[],"encrypted_content":signature(&step.reasoning)}),
            json!({"type":"message","role":"assistant","content":[{"type":"output_text","text":step.text}]}),
            json!({"type":"function_call","call_id":step.call.0,"name":"Read","arguments":step.call.1.to_string()}),
            json!({"type":"function_call_output","call_id":step.call.0,"output":step.result}),
        ]);
    }
    let tools = tools().into_iter().map(|t| {
        json!({"type":"function","name":t["name"],"description":t["description"],"parameters":t["input_schema"]})
    });
    let body = json!({"model":MODEL,"stream":true,"instructions":system(),
        "tools":tools.collect::<Vec<_>>(),"input":input});
    body.to_string().into_bytes()
}
fn gemini_body(steps: &[Step]) -> Vec<u8> {
    let mut contents = vec![json!({"role":"user","parts":[{"text":"Review this project."}]})];
    for step in steps {
        contents.push(json!({"role":"model","parts":[
            {"text":step.text,"thoughtSignature":BASE64.encode(signature(&step.reasoning))},
            {"functionCall":{"id":step.call.0,"name":"Read","args":step.call.1}}]}));
        contents.push(json!({"role":"user","parts":[
            {"functionResponse":{"id":step.call.0,"name":"Read","response":{"output":step.result}}}]}));
    }
    let tools = tools().into_iter().map(|t| {
        json!({"name":t["name"],"description":t["description"],"parametersJsonSchema":t["input_schema"]})
    });
    let body = json!({"systemInstruction":{"parts":[{"text":system()}]},"contents":contents,
        "tools":[{"functionDeclarations":tools.collect::<Vec<_>>()}]});
    body.to_string().into_bytes()
}

fn text() -> String {
    std::env::var("OUTSHINE_LONG_TEXT").map_or_else(
        |_| include_str!("../../kernels/engine.cu").repeat(30),
        |path| std::fs::read_to_string(path).unwrap(),
    )
}

/// The median of a few runs.
fn time<T>(name: &str, mut run: impl FnMut() -> T) -> T {
    let mut times = Vec::new();
    let mut last = None;
    for _ in 0..7 {
        let start = Instant::now();
        let result = black_box(run());
        times.push(start.elapsed());
        last = Some(result);
    }
    times.sort_unstable();
    report(name, times[3]);
    last.unwrap()
}
fn report(name: &str, time: Duration) {
    println!("{name:<44}{:>9.2} ms", time.as_secs_f64() * 1e3);
}

fn prepare(body: &[u8]) -> Prepared {
    let request: Request = serde_json::from_slice(body).unwrap();
    request.prepare(0.).unwrap()
}

#[test]
#[ignore = "takes a minute and reports times"]
fn host_time_of_a_long_turn() {
    let p = prompt();
    let bytes = std::env::var("OUTSHINE_LONG_BYTES").map_or(3_000_000, |n| n.parse().unwrap());
    let all = steps(&text(), bytes);
    let (new, old) = (all.as_slice(), &all[..all.len() - 1]);
    let body = messages_body(new);
    report(
        &format!("{} messages, {} bytes", 2 * new.len() + 1, body.len()),
        Duration::ZERO,
    );

    let request = || serde_json::from_slice::<Request>(&body).unwrap();
    time("messages: parse", request);
    time("messages: parse and prepare", || prepare(&body));
    let translated = responses_body(new);
    time("responses: parse, translate and prepare", || {
        let request: responses::Request = serde_json::from_slice(&translated).unwrap();
        request.translate().unwrap().0.prepare(0.).unwrap()
    });
    let translated = gemini_body(new);
    time("gemini: parse, translate and prepare", || {
        let request: gemini::Request = serde_json::from_slice(&translated).unwrap();
        request.translate(MODEL).unwrap().prepare(0.).unwrap()
    });
    time("count_tokens: parse and prepare", || {
        let mut value: Value = serde_json::from_slice(&body).unwrap();
        value["max_tokens"] = json!(1);
        let request: Request = serde_json::from_value(value).unwrap();
        request.prepare(0.).unwrap()
    });

    let mut prepared = prepare(&body);
    let mut calls = GeneratedCalls::default();
    for step in new {
        calls.remember(&[json!({"type":"tool_use","id":step.call.0,"input":step.call.1})]);
    }
    time("restore calls", || calls.restore(&mut prepared.messages));
    let render = |prepared: &Prepared| {
        p.render(&prepared.messages, &prepared.tools, prepared.effort)
            .unwrap()
    };
    let rendered = time("render", || render(&prepared));

    let start = Instant::now();
    let cold = p.transcribe(&rendered, std::iter::empty()).unwrap();
    report(
        &format!("transcribe {} tokens cold", cold.ids.len()),
        start.elapsed(),
    );
    let known = p
        .transcribe(
            &render(&prepare(&messages_body(old))),
            std::iter::once(&cold),
        )
        .unwrap();
    // The conversation in its slot and in the host cache, with two forks of it.
    let held = [known.clone(), known.clone(), known.clone(), known.clone()];
    let next = time("transcribe, 4 known", || {
        p.transcribe(&rendered, held.iter()).unwrap()
    });
    assert_eq!(next.ids, cold.ids);
    time("scan for placeholders", || {
        next.ids.iter().filter(|&&id| p.is_placeholder(id)).count()
    });
    time("common, once", || known.common(&next));
    time("clone a transcript", || next.clone());
    time("first message", || p.first_message(&next.ids));

    time("copy text, cold", || {
        let mut text = Text::default();
        text.resume(&next.ids);
        text
    });
    let mut text = Text::default();
    text.resume(&known.ids);
    time("copy text, back and forth", || {
        text.resume(&next.ids);
        text.resume(&known.ids);
    });

    let reply = p
        .encode("assistant to=user<|message|>Done.<|eot|>")
        .unwrap();
    let mut live = next.clone();
    time("append a reply and truncate", || {
        let finished = [Generated {
            end: reply.len(),
            text: "assistant to=user<|message|>Done.<|eot|>".into(),
        }];
        p.append_generated(&mut live, &reply, &finished).unwrap();
        live.truncate(next.ids.len());
    });
}

#[test]
#[ignore = "takes a few seconds"]
fn all_threads_encode_a_million_tokens_like_one() {
    let (p, text) = (prompt(), text());
    let whole = p.tokenizer.encode(text.as_str(), false).unwrap();
    // Not `assert_eq!`, which would print a million tokens twice.
    let same = p.encode(&text).unwrap() == whole.get_ids();
    assert!(same, "the tokens differ");
}

//! A request from its acceptance to the end of its reply.

use crate::{
    copy::Text,
    messages::{self, GeneratedCalls, Generation, Output, next_id},
    prompt::{Prompt, Transcript},
    sampling::Sampler,
    speculative::{End, Reply, Round, Stats, Walk},
    vision::MediaFeatures,
};
use anyhow::{Context, Result, anyhow};
use serde_json::{Value, json};
use std::{rc::Rc, time::Instant};
use tokio::sync::mpsc::{Sender, error::TrySendError};

/// Encoded images and videos, each with the hash of its file.
pub(super) type Features = Vec<(u64, Rc<MediaFeatures>)>;

pub(super) struct Turn {
    id: String,
    events: Sender<Value>,
    pub request: Generation,
    pub prompt: Transcript,
    pub features: Features,
    pub sampler: Sampler,
    /// Whether draft trees can carry the reply.
    pub speculative: bool,
    /// Tokens the reply can have.
    pub budget: usize,
    /// The first tokens of the prompt that are kept on their own, if any.
    pub opening: usize,
    /// Tokens of the prompt that were already computed.
    pub reused: usize,
    /// Set once the whole prompt is read.
    pub reply: Option<Reply>,
    output: Output,
    accepted: Instant,
    pub started: Instant,
    replied: Instant,
}

fn send(events: &Sender<Value>, event: Value) -> Result<()> {
    events.try_send(event).map_err(|error| match error {
        TrySendError::Closed(_) => anyhow!("client disconnected"),
        TrySendError::Full(_) => anyhow!("client stopped reading"),
    })
}

impl Turn {
    /// Tells the client that its request is accepted.
    pub fn open(
        events: Sender<Value>,
        request: Generation,
        (prompt, features): (Transcript, Features),
        sampler: Sampler,
        speculative: bool,
        budget: usize,
        accepted: Instant,
    ) -> Result<Self> {
        let turn = Self {
            id: format!("msg_{}", next_id()),
            events,
            output: Output::new(request.stream, request.reasoning),
            request,
            prompt,
            features,
            sampler,
            speculative,
            budget,
            opening: 0,
            reused: 0,
            reply: None,
            accepted,
            started: accepted,
            replied: accepted,
        };
        turn.emit(json!({"type":"message_start","message":{
            "id":turn.id,"type":"message","role":"assistant","content":[],"model":messages::MODEL,
            "stop_reason":null,"stop_sequence":null,
            "usage":{"input_tokens":turn.prompt.ids.len(),"output_tokens":0}
        }}))?;
        Ok(turn)
    }
    fn emit(&self, event: Value) -> Result<()> {
        send(&self.events, event)
    }
    pub fn abandoned(&self) -> bool {
        self.events.is_closed()
    }
    pub fn fail(&self, error: &anyhow::Error) {
        tracing::warn!(%error, "inference request failed");
        // The client may be gone, which is one reason to fail.
        let _ = self
            .emit(json!({"type":"error","error":{"type":"api_error","message":error.to_string()}}));
    }

    /// Hands tokens to the client as `Reply` emits them.
    fn feed(&mut self, p: &Prompt) -> Result<(&mut Reply, impl FnMut(u32) -> Result<bool>)> {
        let (output, request, events) = (&mut self.output, &self.request, &self.events);
        let mut emit = |event| send(events, event);
        let feed = move |token| {
            let (tools, stops) = (&request.tools, &request.stop_sequences);
            output.feed(token, p, tools, stops, &mut emit)
        };
        let reply = self.reply.as_mut().context("the prompt is not read")?;
        Ok((reply, feed))
    }
    /// Starts the reply with the token after the prompt, which `text` holds.
    pub fn reply(&mut self, p: &Prompt, text: Text, token: u32) -> Result<Option<End>> {
        self.replied = Instant::now();
        self.reply = Some(Reply::new(text, self.budget));
        self.emit_token(p, token)
    }
    pub fn emit_token(&mut self, p: &Prompt, token: u32) -> Result<Option<End>> {
        let (reply, mut feed) = self.feed(p)?;
        reply.emit(token, &mut feed)
    }
    pub fn advance(&mut self, p: &Prompt, round: &Round, walk: &Walk) -> Result<Option<End>> {
        let (reply, feed) = self.feed(p)?;
        reply.advance(round, walk, feed)
    }

    /// Sends the end of the reply.
    pub fn close(&mut self, end: End, calls: &mut GeneratedCalls) -> Result<()> {
        let events = &self.events;
        let mut emit = |event| send(events, event);
        self.output.finish(&mut emit)?;
        let Output { blocks, stop, .. } = &self.output;
        calls.remember(blocks);
        let reason = if stop.is_some() {
            "stop_sequence"
        } else if end == End::Budget {
            "max_tokens"
        } else if blocks.iter().any(|b| b["type"] == "tool_use") {
            "tool_use"
        } else {
            "end_turn"
        };
        let (input_tokens, output_tokens) = (self.prompt.ids.len(), self.output_tokens());
        self.emit(json!({"type":"message_delta","delta":{"stop_reason":reason,"stop_sequence":stop},"usage":{"output_tokens":output_tokens}}))?;
        self.emit(json!({"type":"message_stop"}))?;
        if !self.request.stream {
            self.emit(json!({"type":"result","message":{
                "id":self.id,"type":"message","role":"assistant","model":messages::MODEL,
                "content":blocks,"stop_reason":reason,"stop_sequence":stop,
                "usage":{"input_tokens":input_tokens,"output_tokens":output_tokens}
            }}))?;
        }
        let seconds = |from: Instant, to: Instant| (to - from).as_secs_f64();
        let now = Instant::now();
        tracing::info!(
            speculative = self.speculative,
            input_tokens,
            output_tokens,
            waited_seconds = seconds(self.accepted, self.started),
            prefill_seconds = seconds(self.started, self.replied),
            reused_prompt_tokens = self.reused,
            decode_tokens_per_second = output_tokens as f64 / seconds(self.replied, now),
            seconds = seconds(self.accepted, now),
            "request completed"
        );
        Ok(())
    }
    fn output_tokens(&self) -> usize {
        self.reply.as_ref().map_or(0, |reply| reply.tokens)
    }
    pub fn stats(&self) -> Stats {
        self.reply.as_ref().map_or_else(Stats::default, |r| r.stats)
    }
    /// Adds the reply to `live`, which holds the prompt.
    pub fn append_reply(&self, p: &Prompt, live: &mut Transcript) -> Result<()> {
        let finished = self.output.finished(p)?;
        p.append_generated(live, &self.output.ids, &finished)
    }
}

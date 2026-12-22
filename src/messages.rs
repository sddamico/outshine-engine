use crate::prompt::Effort;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub const MODEL: &str = "muse-glimmer-1.5";
#[derive(Deserialize)]
pub struct Request {
    pub model: String,
    pub messages: Vec<Message>,
    pub max_tokens: usize,
    #[serde(default)]
    pub system: Option<Content>,
    #[serde(default)]
    pub tools: Vec<Tool>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub stop_sequences: Vec<String>,
    #[serde(default)]
    pub tool_choice: Value,
    #[serde(default)]
    pub thinking: Value,
    #[serde(default)]
    output_config: Option<OutputConfig>,
}
#[derive(Deserialize)]
struct OutputConfig {
    effort: Option<Effort>,
}
#[derive(Clone, Copy, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
    System,
    Developer,
}
#[derive(Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: Content,
}
#[derive(Deserialize)]
#[serde(untagged)]
pub enum Content<B = Block> {
    Text(String),
    Blocks(Vec<B>),
}
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Block {
    Text {
        text: String,
    },
    Image {
        source: Source,
    },
    Video {
        source: Source,
    },
    ToolAddition {
        tool: ToolAddition,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
    ToolResult {
        tool_use_id: String,
        #[serde(default)]
        content: Option<Content<ResultPart>>,
        #[serde(default)]
        is_error: bool,
    },
    Thinking {
        thinking: String,
    },
}
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResultPart {
    Text { text: String },
    Image { source: Source },
    ToolReference { tool_name: String },
}
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolAddition {
    ToolReference { name: String },
    ToolDefinition { definition: Tool },
}
#[derive(Clone, Deserialize)]
pub struct Source {
    pub r#type: String,
    pub media_type: String,
    pub data: String,
}
#[derive(Clone, Deserialize)]
pub struct Tool {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub input_schema: Value,
    #[serde(default)]
    pub defer_loading: bool,
}
pub struct Prepared {
    pub messages: Value,
    pub tools: Value,
    pub media: Vec<(bool, Source)>,
    pub effort: Effort,
    pub multi_turn: bool,
    pub generation: Generation,
}
pub struct Generation {
    pub stream: bool,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub stop_sequences: Vec<String>,
    pub tools: Vec<Tool>,
}
pub fn validate_temperature(t: f32) -> Result<f32> {
    ensure!(
        (0.0..=1.0).contains(&t),
        "temperature must be between 0 and 1"
    );
    Ok(t)
}
fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
}
impl Tool {
    fn validate(&self) -> Result<()> {
        ensure!(valid_name(&self.name), "invalid tool name");
        ensure!(
            self.input_schema["type"] == "object",
            "tool input schema must be an object"
        );
        Ok(())
    }
    fn search_result(&self) -> String {
        format!(
            "<functions>\n<function>{}</function>\n</functions>",
            self.function()
        )
    }
    fn function(&self) -> Value {
        json!({"name":self.name, "description":self.description, "parameters":self.input_schema})
    }
}

// Claude Code sends newly discovered schemas back in the top-level tools
// array. Expand them at ToolSearch's result to keep the prompt prefix stable.
struct Tools {
    available: Vec<Tool>,
    deferred: BTreeMap<String, Tool>,
}

impl Tools {
    fn new(tools: Vec<Tool>) -> Result<Self> {
        let mut names = std::collections::BTreeSet::new();
        let mut available = Vec::new();
        let mut deferred = BTreeMap::new();
        for tool in tools {
            tool.validate()?;
            ensure!(names.insert(tool.name.clone()), "duplicate tool name");
            if tool.defer_loading {
                deferred.insert(tool.name.clone(), tool);
            } else {
                available.push(tool);
            }
        }
        Ok(Self {
            available,
            deferred,
        })
    }

    fn definitions(&self) -> Value {
        let definitions: Vec<_> = self
            .available
            .iter()
            .filter(|tool| !tool.defer_loading)
            .map(|tool| json!({"type":"function","function":tool.function()}))
            .collect();
        if definitions.is_empty() {
            Value::Null
        } else {
            Value::Array(definitions)
        }
    }

    fn load(&mut self, name: &str) -> Result<&Tool> {
        if let Some(tool) = self.deferred.remove(name) {
            self.available.push(tool);
        }
        self.available
            .iter()
            .find(|t| t.name == name)
            .context("tool reference has no matching definition")
    }

    fn announce(&mut self, addition: ToolAddition) -> Result<String> {
        let name = match addition {
            ToolAddition::ToolReference { name } => name,
            ToolAddition::ToolDefinition { definition } => {
                definition.validate()?;
                let name = definition.name.clone();
                if !self.deferred.contains_key(&name)
                    && !self.available.iter().any(|t| t.name == name)
                {
                    self.available.push(definition);
                }
                name
            }
        };
        let tool = self.load(&name)?;
        Ok(if tool.defer_loading {
            tool.search_result()
        } else {
            format!("Tool available: {name}")
        })
    }
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum PromptPart {
    Text { text: String },
    Image,
    Video,
}

// The template escapes each part separately. Join adjacent text first so
// a control token split across two parts is escaped as a single string.
fn append_text(parts: &mut Vec<PromptPart>, text: String) {
    if let Some(PromptPart::Text { text: previous }) = parts.last_mut() {
        previous.push_str(&text);
    } else {
        parts.push(PromptPart::Text { text });
    }
}

fn media_part(media: &mut Vec<(bool, Source)>, source: Source, video: bool) -> Result<PromptPart> {
    ensure!(source.r#type == "base64", "media source must use base64");
    ensure!(
        if video {
            source.media_type == "video/mp4"
        } else {
            ["image/png", "image/jpeg", "image/webp", "image/gif"]
                .contains(&source.media_type.as_str())
        },
        "unsupported media type"
    );
    media.push((video, source));
    Ok(if video {
        PromptPart::Video
    } else {
        PromptPart::Image
    })
}

fn tool_result(
    result: Option<Content<ResultPart>>,
    is_error: bool,
    tools: &mut Tools,
    media: &mut Vec<(bool, Source)>,
) -> Result<Vec<PromptPart>> {
    let mut body = Vec::new();
    if is_error {
        append_text(&mut body, "Tool error: ".into());
    }
    let parts = match result {
        None => return Ok(body),
        Some(Content::Text(text)) => vec![ResultPart::Text { text }],
        Some(Content::Blocks(parts)) => parts,
    };
    for part in parts {
        match part {
            ResultPart::Text { text } => append_text(&mut body, text),
            ResultPart::Image { source } => body.push(media_part(media, source, false)?),
            ResultPart::ToolReference { tool_name } => {
                append_text(&mut body, tools.load(&tool_name)?.search_result());
            }
        }
    }
    Ok(body)
}
impl Request {
    pub fn prepare(self, default_temperature: f32) -> Result<Prepared> {
        ensure!(self.model == MODEL, "unknown model; use {MODEL}");
        ensure!(!self.messages.is_empty(), "messages cannot be empty");
        ensure!(self.max_tokens > 0, "max_tokens must be positive");
        let temperature = validate_temperature(self.temperature.unwrap_or(default_temperature))?;
        ensure!(
            self.top_p
                .is_none_or(|p| p.is_finite() && p > 0. && p <= 1.),
            "top_p must be in (0,1]"
        );
        ensure!(self.top_k.is_none_or(|k| k > 0), "top_k must be positive");
        ensure!(
            self.stop_sequences.iter().all(|s| !s.is_empty()),
            "stop sequences cannot be empty"
        );
        let choice = self.tool_choice["type"].as_str().unwrap_or("auto");
        ensure!(
            ["auto", "none"].contains(&choice),
            "tool_choice currently supports auto and none"
        );
        let effort = self
            .output_config
            .and_then(|cfg| cfg.effort)
            .unwrap_or_else(|| {
                if self.thinking["type"] == "disabled" {
                    Effort::Low
                } else {
                    Effort::XHigh
                }
            });
        let mut tools = Tools::new(self.tools)?;
        let mut messages = Vec::new();
        let mut media = Vec::new();
        let mut calls = BTreeMap::<String, String>::new();
        let multi_turn = self.messages.len() > 1;
        let system = self.system.into_iter().map(|content| Message {
            role: Role::System,
            content,
        });
        for message in system.chain(self.messages) {
            let blocks = match message.content {
                Content::Text(text) => vec![Block::Text { text }],
                Content::Blocks(b) => b,
            };
            let mut content = Vec::new();
            let mut tool_calls = Vec::new();
            let mut reasoning = String::new();
            for block in blocks {
                let video = matches!(&block, Block::Video { .. });
                match block {
                    Block::Text { text } => append_text(&mut content, text),
                    Block::Image { source } | Block::Video { source } => {
                        ensure!(message.role == Role::User, "media requires a user message");
                        content.push(media_part(&mut media, source, video)?);
                    }
                    Block::ToolAddition { tool } => {
                        ensure!(
                            matches!(message.role, Role::System | Role::Developer),
                            "tool_addition requires a system or developer message"
                        );
                        append_text(&mut content, tools.announce(tool)?);
                    }
                    Block::ToolUse { id, name, input } => {
                        ensure!(
                            message.role == Role::Assistant
                                && valid_name(&name)
                                && input.is_object(),
                            "invalid tool_use"
                        );
                        ensure!(
                            calls.insert(id.clone(), name.clone()).is_none(),
                            "duplicate tool_use id"
                        );
                        tool_calls.push(json!({"id":id,"type":"function","function":{"name":name,"arguments":input}}));
                    }
                    Block::ToolResult {
                        tool_use_id,
                        content: result,
                        is_error,
                    } => {
                        ensure!(message.role == Role::User, "tool_result requires user role");
                        let name = calls
                            .remove(&tool_use_id)
                            .context("tool_result has no preceding tool_use")?;
                        if !content.is_empty() {
                            messages.push(
                                json!({"role":"user","content":std::mem::take(&mut content)}),
                            );
                        }
                        let body = tool_result(result, is_error, &mut tools, &mut media)?;
                        messages.push(json!({"role":"tool","tool_call_id":tool_use_id,"name":name,"content":body}));
                    }
                    Block::Thinking { thinking } => {
                        ensure!(
                            message.role == Role::Assistant,
                            "thinking requires assistant role"
                        );
                        reasoning.push_str(&thinking);
                    }
                }
            }
            if !content.is_empty() || !tool_calls.is_empty() || !reasoning.is_empty() {
                messages.push(json!({"role":message.role,"content":content,"tool_calls":tool_calls,"reasoning_content":reasoning}));
            }
        }
        Ok(Prepared {
            messages: Value::Array(messages),
            tools: if choice == "none" {
                Value::Null
            } else {
                tools.definitions()
            },
            media,
            effort,
            multi_turn,
            generation: Generation {
                stream: self.stream,
                max_tokens: self.max_tokens,
                temperature,
                top_p: self.top_p.unwrap_or(0.95),
                top_k: self.top_k.unwrap_or(64),
                stop_sequences: self.stop_sequences,
                tools: if choice == "none" {
                    Vec::new()
                } else {
                    tools.available
                },
            },
        })
    }
}

fn atem_parameter(schema: &Value, raw: &str) -> serde_json::Result<Value> {
    // ATEM leaves strings unquoted, including nullable MCP parameters.
    let kind = &schema["type"];
    let string = match kind.as_array() {
        None => kind == "string",
        Some(types) => {
            types.iter().any(|t| t == "string")
                && types
                    .iter()
                    .all(|t| t == "string" || (t == "null" && raw != "null"))
        }
    };
    if string {
        Ok(Value::String(raw.into()))
    } else {
        serde_json::from_str(raw)
    }
}

pub fn tool_block(body: &str, recipient: &str, tools: &[Tool], id: String) -> Result<Value> {
    let tool = tools
        .iter()
        .find(|t| t.name == recipient)
        .context("model requested an undeclared tool")?;
    let (invoked, body) = body
        .split_once("<atem:invoke name=\"")
        .and_then(|(_, tail)| tail.split_once("\">"))
        .context("invalid tool call envelope")?;
    // Glimmer sometimes repeats a plain tool name as its namespace (Read.Read).
    // The recipient must be declared and an actual qualified name wins.
    ensure!(
        invoked == recipient
            || (invoked.split_once('.') == Some((recipient, recipient))
                && !tools.iter().any(|t| t.name == invoked)),
        "invoked tool does not match the recipient"
    );
    let body = body
        .split_once("</atem:invoke>")
        .context("incomplete tool call")?
        .0;
    let mut rest = body;
    let mut input = serde_json::Map::new();
    while let Some((_, tail)) = rest.split_once("<atem:parameter name=\"") {
        let (name, tail) = tail.split_once("\">").context("invalid tool parameter")?;
        let (value, tail) = tail
            .split_once("</atem:parameter>")
            .context("incomplete tool parameter")?;
        rest = tail;
        ensure!(!input.contains_key(name), "duplicate tool parameter");
        let schema = &tool.input_schema["properties"][name];
        let parsed =
            atem_parameter(schema, value).with_context(|| format!("invalid parameter {name}"))?;
        input.insert(name.into(), parsed);
    }
    if let Some(required) = tool.input_schema["required"].as_array() {
        for field in required {
            ensure!(
                input.contains_key(field.as_str().context("invalid schema required")?),
                "missing required tool parameter"
            );
        }
    }
    Ok(json!({"type":"tool_use","id":id,"name":recipient,"input":input}))
}

pub struct Output {
    stream: bool,
    pub blocks: Vec<Value>,
    pub stop: Option<String>,
    header: String,
    recipient: Option<String>,
    body: Vec<u32>,
    decoded_bytes: usize,
    pending: String,
    opened: bool,
}
impl Output {
    pub fn new(stream: bool) -> Self {
        Self {
            stream,
            blocks: Vec::new(),
            stop: None,
            header: String::new(),
            recipient: None,
            body: Vec::new(),
            decoded_bytes: 0,
            pending: String::new(),
            opened: false,
        }
    }
    pub fn feed(
        &mut self,
        id: u32,
        p: &crate::prompt::Prompt,
        tools: &[Tool],
        stops: &[String],
        emit: &mut impl FnMut(Value) -> Result<()>,
    ) -> Result<bool> {
        if id == p.token("<|start|>")? {
            self.header.clear();
            return Ok(false);
        }
        if id == p.token("<|message|>")? {
            self.recipient = Some(
                self.header
                    .split("to=")
                    .nth(1)
                    .unwrap_or("user")
                    .trim()
                    .to_owned(),
            );
            self.body.clear();
            self.decoded_bytes = 0;
            self.pending.clear();
            self.opened = false;
            return Ok(false);
        }
        let end = id == p.token("<|eom|>")? || id == p.token("<|eot|>")? || id == 200001;
        if self.recipient.is_none() {
            if end {
                return Ok(id != p.token("<|eom|>")?);
            }
            self.header.push_str(&p.decode(&[id])?);
            return Ok(false);
        }
        let recipient = self.recipient.as_deref().unwrap();
        if !end && recipient != "self" {
            self.body.push(id);
        }
        if matches!(recipient, "user" | "commentary") {
            if self.stream || !stops.is_empty() || end {
                self.flush_text(p, stops, end, emit)?;
            }
        } else if recipient != "self" && end {
            let index = self.blocks.len();
            let block = tool_block(
                &p.decode(&self.body)?,
                recipient,
                tools,
                format!("toolu_{}", crate::server::next_id()),
            )?;
            emit(
                json!({"type":"content_block_start","index":index,"content_block":{"type":"tool_use","id":block["id"],"name":block["name"],"input":{}}}),
            )?;
            emit(
                json!({"type":"content_block_delta","index":index,"delta":{"type":"input_json_delta","partial_json":block["input"].to_string()}}),
            )?;
            self.blocks.push(block);
            self.opened = true;
        }
        if end || self.stop.is_some() {
            self.close_block(emit)?;
            self.recipient = None;
            self.header.clear();
        }
        Ok(self.stop.is_some() || id == p.token("<|eot|>")? || id == 200001)
    }
    fn flush_text(
        &mut self,
        p: &crate::prompt::Prompt,
        stops: &[String],
        end: bool,
        emit: &mut impl FnMut(Value) -> Result<()>,
    ) -> Result<()> {
        // Glimmer's byte-level tokens can end in the middle of a code point.
        // Decode that tail again with the next token, but publish its valid prefix once.
        if !self.body.is_empty() {
            let decoded = p.decode(&self.body)?;
            let valid = decoded.trim_end_matches('\u{fffd}');
            self.pending.push_str(&valid[self.decoded_bytes..]);
            if valid.len() == decoded.len() || end {
                self.body.clear();
                self.decoded_bytes = 0;
            } else {
                self.decoded_bytes = valid.len();
            }
        }
        let mut until = self.pending.len();
        if let Some((i, s)) = stops
            .iter()
            .filter_map(|s| self.pending.find(s).map(|i| (i, s)))
            .min_by_key(|(i, _)| *i)
        {
            until = i;
            self.stop = Some(s.clone());
        } else if !end && !stops.is_empty() {
            // Withhold any suffix that could still complete a stop sequence.
            for (i, _) in self.pending.char_indices() {
                if stops.iter().any(|s| s.starts_with(&self.pending[i..])) {
                    until = i;
                    break;
                }
            }
        }
        if until == 0 {
            return Ok(());
        }
        if !self.opened {
            let block = json!({"type":"text","text":""});
            emit(
                json!({"type":"content_block_start","index":self.blocks.len(),"content_block":block}),
            )?;
            self.blocks.push(block);
            self.opened = true;
        }
        let index = self.blocks.len() - 1;
        let Value::String(text) = &mut self.blocks[index]["text"] else {
            anyhow::bail!("expected an open text block");
        };
        let delta = &self.pending[..until];
        text.push_str(delta);
        emit(
            json!({"type":"content_block_delta","index":index,"delta":{"type":"text_delta","text":delta}}),
        )?;
        self.pending.drain(..until);
        Ok(())
    }
    fn close_block(&mut self, emit: &mut impl FnMut(Value) -> Result<()>) -> Result<()> {
        if self.opened {
            emit(json!({"type":"content_block_stop","index":self.blocks.len()-1}))?;
            self.opened = false;
        }
        Ok(())
    }
    pub fn finish(
        &mut self,
        p: &crate::prompt::Prompt,
        emit: &mut impl FnMut(Value) -> Result<()>,
    ) -> Result<()> {
        if self.stop.is_none() && matches!(self.recipient.as_deref(), Some("user" | "commentary")) {
            self.flush_text(p, &[], true, emit)?;
        }
        self.close_block(emit)
    }
}

pub fn sample(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    state: &mut u64,
) -> Result<u32> {
    ensure!(
        !logits.is_empty() && logits.iter().all(|x| x.is_finite()),
        "invalid logits"
    );
    if temperature == 0. {
        return Ok(logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32);
    }
    ensure!(
        temperature > 0. && top_k > 0 && top_p > 0. && top_p <= 1.,
        "invalid sampling settings"
    );
    let mut ranked: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    let k = top_k.min(ranked.len());
    ranked.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
    ranked.truncate(k);
    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    let max = ranked[0].1;
    let mut sum = 0.;
    for (_, v) in &mut ranked {
        *v = ((*v - max) / temperature).exp();
        sum += *v;
    }
    let mut cutoff = 0.;
    let mut len = 0;
    for (_, v) in &ranked {
        cutoff += *v;
        len += 1;
        if cutoff / sum >= top_p {
            break;
        }
    }
    ranked.truncate(len);
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    let mut draw = (*state as f64 / u64::MAX as f64) as f32 * cutoff;
    for (id, v) in &ranked {
        draw -= v;
        if draw <= 0. {
            return Ok(*id as u32);
        }
    }
    ranked
        .last()
        .map(|p| p.0 as u32)
        .context("empty sampling distribution")
}

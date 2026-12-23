use crate::{
    prompt::{Effort, Generated, Prompt},
    vision::Media,
};
use anyhow::{Context, Result, bail, ensure};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    sync::atomic::{AtomicU64, Ordering},
};

pub const MODEL: &str = "muse-glimmer-1.5-30b";
static NEXT_ID: AtomicU64 = AtomicU64::new(1);
/// An id that no other process on this machine uses at the same time.
pub fn next_id() -> String {
    format!(
        "{:x}_{:x}",
        std::process::id(),
        NEXT_ID.fetch_add(1, Ordering::Relaxed)
    )
}
#[derive(Deserialize)]
pub struct Request {
    pub model: String,
    pub messages: Vec<Message>,
    /// Required in a Messages request. Without one the reply can fill the context.
    #[serde(deserialize_with = "required")]
    pub max_tokens: Option<usize>,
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
    pub thinking: Option<Thinking>,
    #[serde(default)]
    pub output_config: Option<OutputConfig>,
}
fn required<'de, D: Deserializer<'de>>(field: D) -> std::result::Result<Option<usize>, D::Error> {
    usize::deserialize(field).map(Some)
}
#[derive(Deserialize)]
pub struct OutputConfig {
    pub effort: Option<Effort>,
}
#[derive(Deserialize)]
pub struct Thinking {
    pub r#type: ThinkingType,
    #[serde(default)]
    pub display: Option<ThinkingDisplay>,
}
#[derive(Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingType {
    Disabled,
    Enabled,
    Adaptive,
}
#[derive(Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingDisplay {
    Summarized,
    Omitted,
    Updates,
}
/// What the client sees of the private `self` channel. Every variant but
/// `Dropped` returns the reasoning in the block's signature, so the next
/// request can put it back into the prompt.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Reasoning {
    Dropped,
    Signed,
    Shown,
}
impl Thinking {
    const fn reasoning(&self) -> Reasoning {
        match (&self.r#type, &self.display) {
            (ThinkingType::Disabled, _) => Reasoning::Dropped,
            (_, Some(ThinkingDisplay::Omitted | ThinkingDisplay::Updates)) => Reasoning::Signed,
            _ => Reasoning::Shown,
        }
    }
}
const SIGNATURE: &str = "glimmer-reasoning.v1:";
fn sign(reasoning: &str) -> String {
    format!("{SIGNATURE}{}", BASE64.encode(reasoning))
}
/// The reasoning in a signature of this engine. Blocks from other models keep
/// only their visible text.
fn signed_reasoning(signature: &str) -> Result<Option<String>> {
    signature
        .strip_prefix(SIGNATURE)
        .map(|data| String::from_utf8(BASE64.decode(data)?).context("reasoning is not valid UTF-8"))
        .transpose()
        .context("malformed thinking signature")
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
/// Adds what `role` wrote. Other APIs split the reasoning, text and calls of a
/// reply, which are one turn here.
pub fn append(messages: &mut Vec<Message>, role: Role, blocks: Vec<Block>) {
    if role == Role::Assistant
        && let Some(Message {
            role: Role::Assistant,
            content: Content::Blocks(turn),
        }) = messages.last_mut()
    {
        turn.extend(blocks);
        return;
    }
    messages.push(Message {
        role,
        content: Content::Blocks(blocks),
    });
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
        #[serde(default)]
        thinking: String,
        #[serde(default)]
        signature: String,
    },
    RedactedThinking,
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
    /// The Messages API has none. The name of a tool in one starts with it.
    #[serde(skip)]
    pub namespace: Option<Namespace>,
}
#[derive(Clone)]
pub struct Namespace {
    pub name: String,
    pub description: String,
}
pub struct Prepared {
    pub messages: Value,
    pub tools: Value,
    pub media: Vec<(Media, Source)>,
    pub effort: Effort,
    pub generation: Generation,
}
pub struct Generation {
    pub stream: bool,
    pub max_tokens: Option<usize>,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub stop_sequences: Vec<String>,
    pub tools: Vec<Tool>,
    pub reasoning: Reasoning,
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
    /// The name within the namespace.
    pub fn short_name(&self) -> &str {
        self.namespace
            .as_ref()
            .and_then(|n| self.name.strip_prefix(&n.name)?.strip_prefix('.'))
            .unwrap_or(&self.name)
    }
    fn function(&self) -> Value {
        json!({"name":self.short_name(), "description":self.description, "parameters":self.input_schema})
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
        let mut definitions: Vec<Value> = Vec::new();
        for tool in self.available.iter().filter(|tool| !tool.defer_loading) {
            let function = json!({"type":"function","function":tool.function()});
            let Some(Namespace { name, description }) = &tool.namespace else {
                definitions.push(function);
                continue;
            };
            let open = definitions
                .last_mut()
                .filter(|d| d["type"] == "namespace" && d["name"] == name.as_str())
                .and_then(|d| d["tools"].as_array_mut());
            match open {
                Some(members) => members.push(function),
                None => definitions.push(json!({"type":"namespace","name":name,"description":description,"tools":[function]})),
            }
        }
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

fn media_part(media: &mut Vec<(Media, Source)>, source: Source, kind: Media) -> Result<PromptPart> {
    ensure!(source.r#type == "base64", "media source must use base64");
    let (types, part): (&[_], _) = match kind {
        Media::Image => (
            &["image/png", "image/jpeg", "image/webp", "image/gif"],
            PromptPart::Image,
        ),
        Media::Video => (&["video/mp4"], PromptPart::Video),
    };
    ensure!(
        types.contains(&source.media_type.as_str()),
        "unsupported media type"
    );
    media.push((kind, source));
    Ok(part)
}

fn tool_result(
    result: Option<Content<ResultPart>>,
    is_error: bool,
    tools: &mut Tools,
    media: &mut Vec<(Media, Source)>,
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
            ResultPart::Image { source } => body.push(media_part(media, source, Media::Image)?),
            ResultPart::ToolReference { tool_name } => {
                append_text(&mut body, tools.load(&tool_name)?.search_result());
            }
        }
    }
    Ok(body)
}
/// Arguments of recent tool calls as the model wrote them. Clients fill in
/// defaults before they send a call back, which would change tokens that are
/// already in the KV cache.
#[derive(Clone, Default, Serialize, Deserialize)]
pub struct GeneratedCalls {
    inputs: HashMap<String, Value>,
    /// Ids from oldest to newest.
    order: VecDeque<String>,
}
impl GeneratedCalls {
    const LIMIT: usize = 4096;

    pub fn remember(&mut self, blocks: &[Value]) {
        for block in blocks.iter().filter(|b| b["type"] == "tool_use") {
            let id = block["id"].as_str().unwrap_or_default().to_owned();
            self.order.push_back(id.clone());
            self.inputs.insert(id, block["input"].clone());
            if self.order.len() > Self::LIMIT
                && let Some(oldest) = self.order.pop_front()
            {
                self.inputs.remove(&oldest);
            }
        }
    }
    /// Undoes the additions of the client. A call whose arguments it changed
    /// stays as it is.
    pub fn restore(&self, messages: &mut Value) {
        let calls = messages
            .as_array_mut()
            .into_iter()
            .flatten()
            .filter_map(|m| m.get_mut("tool_calls")?.as_array_mut())
            .flatten();
        for call in calls {
            let written = call["id"].as_str().and_then(|id| self.inputs.get(id));
            let arguments = &mut call["function"]["arguments"];
            if let Some(written) = written
                && let Some(mut fields) = written.as_object().map(|w| w.iter())
                && fields.all(|(name, value)| arguments.get(name).is_some_and(|v| same(v, value)))
            {
                *arguments = written.clone();
            }
        }
    }
}
/// Equal once JavaScript has parsed and printed both, which turns `1.0` into `1`.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        (Value::Array(a), Value::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same(a, b))
        }
        (Value::Object(a), Value::Object(b)) => {
            a.len() == b.len() && a.iter().all(|(k, a)| b.get(k).is_some_and(|b| same(a, b)))
        }
        _ => a == b,
    }
}
/// Claude Code opens its system prompt with accounting for Anthropic. It holds
/// a hash that differs in every conversation, so none could share a prefix.
const BILLING_HEADER: &str = "x-anthropic-billing-header:";

/// Renders each block as the separate Glimmer message it was generated as, so
/// the prompt repeats the tokens already in the KV cache. Blocks without
/// content have no message.
fn assistant_turn(
    blocks: Vec<Block>,
    calls: &mut BTreeMap<String, String>,
) -> Result<Vec<Option<Value>>> {
    let last_call = blocks
        .iter()
        .rposition(|b| matches!(b, Block::ToolUse { .. }));
    let message = |(i, block)| {
        Ok(match block {
            // Clients drop blank text, which the Messages API rejects.
            Block::Text { text } if text.trim().is_empty() => None,
            Block::Text { text } => {
                let recipient = if last_call.is_some_and(|call| i < call) {
                    "commentary"
                } else {
                    "user"
                };
                Some(json!({"role":Role::Assistant,"content":text,"recipient":recipient}))
            }
            Block::Thinking {
                thinking,
                signature,
            } => {
                let reasoning = signed_reasoning(&signature)?.unwrap_or(thinking);
                (!reasoning.is_empty())
                    .then(|| json!({"role":Role::Assistant,"reasoning_content":reasoning}))
            }
            Block::RedactedThinking => None,
            Block::ToolUse { id, name, input } => {
                ensure!(valid_name(&name) && input.is_object(), "invalid tool_use");
                ensure!(
                    calls.insert(id.clone(), name.clone()).is_none(),
                    "duplicate tool_use id"
                );
                Some(json!({"role":Role::Assistant,"tool_calls":[
                    {"id":id,"type":"function","function":{"name":name,"arguments":input}}
                ]}))
            }
            Block::Image { .. }
            | Block::Video { .. }
            | Block::ToolResult { .. }
            | Block::ToolAddition { .. } => {
                bail!("assistant messages take text, thinking and tool_use")
            }
        })
    };
    blocks.into_iter().enumerate().map(message).collect()
}
/// The turns of a request as the chat template takes them.
struct Conversation {
    messages: Vec<Value>,
    media: Vec<(Media, Source)>,
    /// Names of the tools whose calls have no result yet, by the call's id.
    calls: BTreeMap<String, String>,
    tools: Tools,
}
impl Conversation {
    fn add(&mut self, message: Message) -> Result<()> {
        let role = message.role;
        let blocks = match message.content {
            Content::Text(text) => vec![Block::Text { text }],
            Content::Blocks(blocks) => blocks,
        };
        if role == Role::Assistant {
            let turn = assistant_turn(blocks, &mut self.calls)?;
            self.messages.extend(turn.into_iter().flatten());
            return Ok(());
        }
        let mut content = Vec::new();
        for block in blocks {
            match block {
                Block::Text { text }
                    if role == Role::System && text.starts_with(BILLING_HEADER) =>
                {
                    if let Some((_, instructions)) = text.split_once('\n') {
                        append_text(&mut content, instructions.into());
                    }
                }
                Block::Text { text } => append_text(&mut content, text),
                Block::Image { source } => {
                    content.push(self.media_part(role, source, Media::Image)?);
                }
                Block::Video { source } => {
                    content.push(self.media_part(role, source, Media::Video)?);
                }
                Block::ToolAddition { tool } => {
                    ensure!(
                        matches!(role, Role::System | Role::Developer),
                        "tool_addition requires a system or developer message"
                    );
                    append_text(&mut content, self.tools.announce(tool)?);
                }
                Block::ToolResult {
                    tool_use_id,
                    content: result,
                    is_error,
                } => {
                    ensure!(role == Role::User, "tool_result requires user role");
                    let name = self
                        .calls
                        .remove(&tool_use_id)
                        .context("tool_result has no preceding tool_use")?;
                    self.push(role, &std::mem::take(&mut content));
                    let body = tool_result(result, is_error, &mut self.tools, &mut self.media)?;
                    self.messages.push(json!({
                        "role":"tool","tool_call_id":tool_use_id,"name":name,"content":body
                    }));
                }
                Block::ToolUse { .. } | Block::Thinking { .. } | Block::RedactedThinking => {
                    bail!("tool_use and thinking require assistant role")
                }
            }
        }
        self.push(role, &content);
        Ok(())
    }
    fn media_part(&mut self, role: Role, source: Source, kind: Media) -> Result<PromptPart> {
        ensure!(role == Role::User, "media requires a user message");
        media_part(&mut self.media, source, kind)
    }
    fn push(&mut self, role: Role, content: &[PromptPart]) {
        if !content.is_empty() {
            self.messages.push(json!({"role":role,"content":content}));
        }
    }
}
impl Request {
    fn validate(&self) -> Result<()> {
        ensure!(self.model == MODEL, "unknown model; use {MODEL}");
        ensure!(!self.messages.is_empty(), "messages cannot be empty");
        ensure!(self.max_tokens != Some(0), "max_tokens must be positive");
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
        Ok(())
    }
    /// How much to think, which without an effort depends on whether to think at all.
    fn effort(&self) -> Effort {
        let asked = self.output_config.as_ref().and_then(|c| c.effort);
        asked.unwrap_or_else(|| match &self.thinking {
            Some(t) if t.r#type == ThinkingType::Disabled => Effort::Low,
            _ => Effort::XHigh,
        })
    }
    pub fn prepare(self, default_temperature: f32) -> Result<Prepared> {
        self.validate()?;
        let temperature = validate_temperature(self.temperature.unwrap_or(default_temperature))?;
        let tools_allowed = match self.tool_choice["type"].as_str() {
            None | Some("auto") => true,
            Some("none") => false,
            Some(_) => bail!("tool_choice currently supports auto and none"),
        };
        let reasoning = self
            .thinking
            .as_ref()
            .map_or(Reasoning::Dropped, Thinking::reasoning);
        let effort = self.effort();
        let mut conversation = Conversation {
            messages: Vec::new(),
            media: Vec::new(),
            calls: BTreeMap::new(),
            tools: Tools::new(self.tools)?,
        };
        let system = self.system.into_iter().map(|content| Message {
            role: Role::System,
            content,
        });
        for message in system.chain(self.messages) {
            conversation.add(message)?;
        }
        let tools = conversation.tools;
        let (definitions, available) = if tools_allowed {
            (tools.definitions(), tools.available)
        } else {
            (Value::Null, Vec::new())
        };
        Ok(Prepared {
            messages: Value::Array(conversation.messages),
            tools: definitions,
            media: conversation.media,
            effort,
            generation: Generation {
                stream: self.stream,
                max_tokens: self.max_tokens,
                temperature,
                top_p: self.top_p.unwrap_or(0.95),
                top_k: self.top_k.unwrap_or(64),
                stop_sequences: self.stop_sequences,
                reasoning,
                tools: available,
            },
        })
    }
}

fn atem_parameter(schema: &Value, raw: &str) -> serde_json::Result<Value> {
    // ATEM leaves strings unquoted, including nullable MCP parameters.
    let kind = &schema["type"];
    let string = kind.as_array().map_or(kind == "string", |types| {
        types.iter().any(|t| t == "string")
            && types
                .iter()
                .all(|t| t == "string" || (t == "null" && raw != "null"))
    });
    if string {
        Ok(Value::String(raw.into()))
    } else {
        serde_json::from_str(raw)
    }
}

pub fn tool_block(body: &str, recipient: &str, tools: &[Tool], id: &str) -> Result<Value> {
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
    reasoning: Reasoning,
    /// Every token of the turn.
    pub ids: Vec<u32>,
    /// Ends of the messages that the client can send back, and their blocks.
    finished: Vec<(usize, Option<usize>)>,
    pub blocks: Vec<Value>,
    pub stop: Option<String>,
    header: String,
    recipient: Option<String>,
    body: Vec<u32>,
    decoded_bytes: usize,
    pending: String,
    /// Reasoning of the open thinking block that `pending` already gave up.
    private: String,
    opened: bool,
}
impl Output {
    pub const fn new(stream: bool, reasoning: Reasoning) -> Self {
        Self {
            stream,
            reasoning,
            ids: Vec::new(),
            finished: Vec::new(),
            blocks: Vec::new(),
            stop: None,
            header: String::new(),
            recipient: None,
            body: Vec::new(),
            decoded_bytes: 0,
            pending: String::new(),
            private: String::new(),
            opened: false,
        }
    }
    pub fn feed(
        &mut self,
        id: u32,
        p: &Prompt,
        tools: &[Tool],
        stops: &[String],
        emit: &mut impl FnMut(Value) -> Result<()>,
    ) -> Result<bool> {
        self.ids.push(id);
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
        let turn_ends = p.ends_turn(id);
        let end = turn_ends || id == p.token("<|eom|>")?;
        let Some(recipient) = self.recipient.as_deref() else {
            if !end {
                self.header.push_str(&p.decode(&[id])?);
            }
            return Ok(turn_ends);
        };
        let private = recipient == "self";
        let dropped = private && self.reasoning == Reasoning::Dropped;
        if !end && !dropped {
            self.body.push(id);
        }
        if private {
            if end || (self.stream && self.reasoning == Reasoning::Shown) {
                self.flush_reasoning(p, end, emit)?;
            }
        } else if matches!(recipient, "user" | "commentary") {
            if self.stream || !stops.is_empty() || end {
                self.flush_text(p, stops, end, emit)?;
            }
        } else if end {
            let index = self.blocks.len();
            let block = tool_block(
                &p.decode(&self.body)?,
                recipient,
                tools,
                &format!("toolu_{}", next_id()),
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
            // The client never gets dropped reasoning or text after a stop.
            if self.stop.is_none() && !dropped {
                let block = self.opened.then(|| self.blocks.len() - 1);
                self.finished.push((self.ids.len(), block));
            }
            self.close_block(emit)?;
            self.recipient = None;
            self.header.clear();
        }
        Ok(self.stop.is_some() || turn_ends)
    }
    /// The finished messages as they will read once the client returns them.
    pub fn finished(&self, p: &Prompt) -> Result<Vec<Generated>> {
        let blocks = Deserialize::deserialize(Value::Array(self.blocks.clone()))?;
        let turn = assistant_turn(blocks, &mut BTreeMap::new())?;
        let mut texts = p.render_turn(&turn)?;
        let finished = self.finished.iter().map(|&(end, block)| Generated {
            end,
            text: block.map_or_default(|i| std::mem::take(&mut texts[i])),
        });
        Ok(finished.collect())
    }
    /// Moves the text of `body` to `pending`. Glimmer's byte-level tokens can
    /// end in the middle of a code point. Decode that tail again with the next
    /// token, but publish its valid prefix once.
    fn decode_body(&mut self, p: &Prompt, end: bool) -> Result<()> {
        if !self.body.is_empty() {
            let decoded = p.decode(&self.body)?;
            let valid = decoded.trim_end_matches('\u{fffd}');
            let new = valid.get(self.decoded_bytes..);
            self.pending.push_str(new.context("the text changed")?);
            if valid.len() == decoded.len() || end {
                self.body.clear();
                self.decoded_bytes = 0;
            } else {
                self.decoded_bytes = valid.len();
            }
        }
        Ok(())
    }
    fn open_block(
        &mut self,
        block: Value,
        emit: &mut impl FnMut(Value) -> Result<()>,
    ) -> Result<usize> {
        if !self.opened {
            emit(
                json!({"type":"content_block_start","index":self.blocks.len(),"content_block":block}),
            )?;
            self.blocks.push(block);
            self.opened = true;
        }
        Ok(self.blocks.len() - 1)
    }
    fn flush_reasoning(
        &mut self,
        p: &Prompt,
        end: bool,
        emit: &mut impl FnMut(Value) -> Result<()>,
    ) -> Result<()> {
        self.decode_body(p, end)?;
        if self.pending.is_empty() && !self.opened {
            return Ok(());
        }
        let index = self.open_block(
            json!({"type":"thinking","thinking":"","signature":""}),
            emit,
        )?;
        if self.reasoning == Reasoning::Shown && !self.pending.is_empty() {
            emit(
                json!({"type":"content_block_delta","index":index,"delta":{"type":"thinking_delta","thinking":self.pending}}),
            )?;
        }
        self.private.push_str(&std::mem::take(&mut self.pending));
        if end {
            let private = std::mem::take(&mut self.private);
            let signature = sign(&private);
            emit(
                json!({"type":"content_block_delta","index":index,"delta":{"type":"signature_delta","signature":signature}}),
            )?;
            self.blocks[index]["signature"] = signature.into();
            if self.reasoning == Reasoning::Shown {
                self.blocks[index]["thinking"] = private.into();
            }
        }
        Ok(())
    }
    fn flush_text(
        &mut self,
        p: &Prompt,
        stops: &[String],
        end: bool,
        emit: &mut impl FnMut(Value) -> Result<()>,
    ) -> Result<()> {
        self.decode_body(p, end)?;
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
            let suffixes = self
                .pending
                .char_indices()
                .map(|(i, _)| self.pending.split_at(i));
            let mut held = suffixes.filter(|(_, tail)| stops.iter().any(|s| s.starts_with(tail)));
            if let Some((ready, _)) = held.next() {
                until = ready.len();
            }
        }
        if until == 0 {
            return Ok(());
        }
        let index = self.open_block(json!({"type":"text","text":""}), emit)?;
        let Value::String(text) = &mut self.blocks[index]["text"] else {
            anyhow::bail!("expected an open text block");
        };
        let (delta, _) = self.pending.split_at(until);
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
    pub fn finish(&mut self, p: &Prompt, emit: &mut impl FnMut(Value) -> Result<()>) -> Result<()> {
        match self.recipient.as_deref() {
            Some("self") => self.flush_reasoning(p, true, emit)?,
            Some("user" | "commentary") if self.stop.is_none() => {
                self.flush_text(p, &[], true, emit)?;
            }
            _ => {}
        }
        self.close_block(emit)
    }
}

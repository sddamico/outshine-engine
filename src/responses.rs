//! The Responses API, which Codex speaks, translated to and from the Messages
//! contract that the engine implements. The server stores no responses, so every
//! request has to carry its whole conversation.
use crate::{
    messages::{
        self, Block, Content, Message, Namespace, OutputConfig, ResultPart, Role, Source, Thinking,
        ThinkingDisplay, ThinkingType, Tool, next_id,
    },
    prompt::Effort,
};
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Deserialize)]
pub struct Request {
    model: String,
    instructions: Option<String>,
    input: Input,
    #[serde(default)]
    tools: Vec<ToolEntry>,
    tool_choice: Option<Value>,
    max_output_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    reasoning: Option<ReasoningConfig>,
    text: Option<TextConfig>,
    previous_response_id: Option<String>,
    #[serde(default)]
    pub stream: bool,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum Input {
    Text(String),
    /// Read one by one, so that an error can name the item.
    Items(Vec<Value>),
}
#[derive(Deserialize)]
struct ReasoningConfig {
    effort: Option<String>,
    summary: Option<String>,
}
#[derive(Deserialize)]
struct TextConfig {
    #[serde(default)]
    format: Value,
}
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Item {
    Message {
        role: Role,
        content: Content<Part>,
    },
    Reasoning {
        #[serde(default)]
        summary: Vec<Part>,
        content: Option<Vec<Part>>,
        encrypted_content: Option<String>,
    },
    FunctionCall {
        call_id: String,
        name: String,
        namespace: Option<String>,
        arguments: String,
    },
    FunctionCallOutput {
        call_id: String,
        output: Content<Part>,
    },
}
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Part {
    #[serde(
        alias = "input_text",
        alias = "output_text",
        alias = "summary_text",
        alias = "reasoning_text"
    )]
    Text {
        text: String,
    },
    Refusal {
        refusal: String,
    },
    InputImage {
        image_url: String,
    },
}
#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ToolEntry {
    Function(Function),
    Namespace {
        name: String,
        #[serde(default)]
        description: String,
        tools: Vec<Self>,
    },
    /// Tools that `OpenAI`'s servers run, such as `web_search`, and free-form ones.
    #[serde(other)]
    Unsupported,
}
#[derive(Deserialize)]
struct Function {
    name: String,
    description: Option<String>,
    parameters: Option<Value>,
}

impl Function {
    fn tool(self, namespace: Option<Namespace>) -> Tool {
        Tool {
            name: qualified(namespace.as_ref().map(|n| n.name.as_str()), &self.name),
            description: self.description.unwrap_or_default(),
            input_schema: self
                .parameters
                .unwrap_or_else(|| json!({"type":"object","properties":{}})),
            defer_loading: false,
            namespace,
        }
    }
}
/// Glimmer calls the functions of a namespace as `namespace.function`.
fn qualified(namespace: Option<&str>, name: &str) -> String {
    namespace.map_or_else(|| name.into(), |namespace| format!("{namespace}.{name}"))
}
fn tools(entries: Vec<ToolEntry>) -> Result<Vec<Tool>> {
    let mut tools = Vec::new();
    for entry in entries {
        match entry {
            ToolEntry::Function(function) => tools.push(function.tool(None)),
            ToolEntry::Namespace {
                name,
                description,
                tools: members,
            } => {
                for member in members {
                    match member {
                        ToolEntry::Function(function) => {
                            tools.push(function.tool(Some(Namespace {
                                name: name.clone(),
                                description: description.clone(),
                            })));
                        }
                        ToolEntry::Namespace { .. } => bail!("namespaces cannot be nested"),
                        ToolEntry::Unsupported => {}
                    }
                }
            }
            ToolEntry::Unsupported => {}
        }
    }
    Ok(tools)
}
fn effort(name: &str) -> Result<Effort> {
    Ok(match name {
        "none" | "minimal" | "low" => Effort::Low,
        "medium" => Effort::Medium,
        "high" => Effort::High,
        "xhigh" | "max" => Effort::XHigh,
        _ => bail!("unknown reasoning effort {name}"),
    })
}
fn image(url: &str) -> Result<Source> {
    let (media_type, data) = url
        .strip_prefix("data:")
        .and_then(|url| url.split_once(";base64,"))
        .context("image_url must be a base64 data URL")?;
    Ok(Source {
        r#type: "base64".into(),
        media_type: media_type.into(),
        data: data.into(),
    })
}
fn parts(content: Content<Part>) -> Vec<Part> {
    match content {
        Content::Text(text) => vec![Part::Text { text }],
        Content::Blocks(parts) => parts,
    }
}
fn text(parts: Vec<Part>) -> String {
    parts
        .into_iter()
        .filter_map(|part| match part {
            Part::Text { text } | Part::Refusal { refusal: text } => Some(text),
            Part::InputImage { .. } => None,
        })
        .collect()
}
impl Item {
    fn message(self) -> Result<Message> {
        let (role, blocks) = match self {
            Self::Message { role, content } => {
                let block = |part| {
                    Ok(match part {
                        Part::Text { text } | Part::Refusal { refusal: text } => {
                            Block::Text { text }
                        }
                        Part::InputImage { image_url } => Block::Image {
                            source: image(&image_url)?,
                        },
                    })
                };
                let blocks: Result<_> = parts(content).into_iter().map(block).collect();
                (role, blocks?)
            }
            Self::Reasoning {
                summary,
                content,
                encrypted_content,
            } => (
                Role::Assistant,
                vec![Block::Thinking {
                    thinking: text(content.unwrap_or(summary)),
                    signature: encrypted_content.unwrap_or_default(),
                }],
            ),
            Self::FunctionCall {
                call_id,
                name,
                namespace,
                arguments,
            } => (
                Role::Assistant,
                vec![Block::ToolUse {
                    id: call_id,
                    name: qualified(namespace.as_deref(), &name),
                    input: serde_json::from_str(&arguments)
                        .context("function_call arguments must be JSON")?,
                }],
            ),
            Self::FunctionCallOutput { call_id, output } => {
                let part = |part| {
                    Ok(match part {
                        Part::Text { text } | Part::Refusal { refusal: text } => {
                            ResultPart::Text { text }
                        }
                        Part::InputImage { image_url } => ResultPart::Image {
                            source: image(&image_url)?,
                        },
                    })
                };
                let content: Result<_> = parts(output).into_iter().map(part).collect();
                (
                    Role::User,
                    vec![Block::ToolResult {
                        tool_use_id: call_id,
                        content: Some(Content::Blocks(content?)),
                        is_error: false,
                    }],
                )
            }
        };
        Ok(Message {
            role,
            content: Content::Blocks(blocks),
        })
    }
}
fn item(mut value: Value) -> Result<Message> {
    if let Some(fields) = value.as_object_mut() {
        fields.entry("type").or_insert_with(|| "message".into());
    }
    Item::deserialize(value)?.message()
}
fn conversation(input: Input) -> Result<Vec<Message>> {
    let items = match input {
        Input::Text(text) => {
            return Ok(vec![Message {
                role: Role::User,
                content: Content::Text(text),
            }]);
        }
        Input::Items(items) => items,
    };
    let mut messages: Vec<Message> = Vec::new();
    for (index, value) in items.into_iter().enumerate() {
        let next = item(value).with_context(|| format!("input[{index}]"))?;
        // Reasoning, text and calls are items of their own, but one turn.
        match (messages.last_mut(), next) {
            (
                Some(Message {
                    role: Role::Assistant,
                    content: Content::Blocks(turn),
                }),
                Message {
                    role: Role::Assistant,
                    content: Content::Blocks(blocks),
                },
            ) => turn.extend(blocks),
            (_, next) => messages.push(next),
        }
    }
    Ok(messages)
}
impl Request {
    pub fn translate(self) -> Result<(messages::Request, Translator)> {
        ensure!(
            self.previous_response_id.is_none(),
            "responses are not stored; send the whole conversation as input"
        );
        ensure!(
            self.text
                .is_none_or(|t| t.format.is_null() || t.format["type"] == "text"),
            "text.format supports only text"
        );
        let tools = tools(self.tools)?;
        let translator = Translator::new(&self.model, &tools);
        let (strength, summary) = self
            .reasoning
            .map_or((None, None), |r| (r.effort, r.summary));
        let display = if summary.is_some() {
            ThinkingDisplay::Summarized
        } else {
            ThinkingDisplay::Omitted
        };
        let request = messages::Request {
            model: self.model,
            messages: conversation(self.input)?,
            max_tokens: self.max_output_tokens,
            system: self.instructions.map(Content::Text),
            tools,
            stream: self.stream,
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: None,
            stop_sequences: Vec::new(),
            tool_choice: match self.tool_choice {
                Some(Value::String(choice)) => json!({"type":choice}),
                choice => choice.unwrap_or_default(),
            },
            thinking: Some(Thinking {
                r#type: ThinkingType::Adaptive,
                display: Some(display),
            }),
            output_config: Some(OutputConfig {
                effort: strength.as_deref().map(effort).transpose()?,
            }),
        };
        Ok((request, translator))
    }
}

/// Turns the events of a Messages stream into those of a Responses stream.
pub struct Translator {
    response: Value,
    /// Namespace and name of each function in one, by its qualified name.
    namespaces: HashMap<String, (String, String)>,
    /// The output item that is being generated, and its text or arguments.
    item: Value,
    text: String,
    sequence: u64,
}
impl Translator {
    fn new(model: &str, tools: &[Tool]) -> Self {
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |t| t.as_secs());
        let namespaces = tools.iter().filter_map(|tool| {
            let namespace = tool.namespace.as_ref()?.name.clone();
            Some((tool.name.clone(), (namespace, tool.short_name().into())))
        });
        Self {
            response: json!({"id":format!("resp_{}", next_id()),"object":"response","created_at":created,
                "status":"in_progress","model":model,"output":[],"error":null,"incomplete_details":null,"usage":null}),
            namespaces: namespaces.collect(),
            item: Value::Null,
            text: String::new(),
            sequence: 0,
        }
    }
    /// The response as far as it has come.
    pub fn into_response(self) -> Value {
        self.response
    }
    fn event(&mut self, kind: &str, fields: Value) -> Value {
        let mut event = json!({"type":kind,"sequence_number":self.sequence});
        self.sequence += 1;
        if let (Value::Object(event), Value::Object(fields)) = (&mut event, fields) {
            event.extend(fields);
        }
        event
    }
    /// An event about the open item.
    fn item_event(&mut self, kind: &str, mut fields: Value) -> Value {
        fields["item_id"] = self.item["id"].clone();
        fields["output_index"] = self.output().len().into();
        self.event(kind, fields)
    }
    #[expect(clippy::expect_used, reason = "`new` puts the list there")]
    fn output(&mut self) -> &mut Vec<Value> {
        self.response["output"]
            .as_array_mut()
            .expect("the output is a list")
    }
    fn whole(&mut self, kind: &str) -> Value {
        let response = self.response.clone();
        self.event(kind, json!({"response":response}))
    }
    pub fn events(&mut self, event: &Value) -> Vec<Value> {
        match event["type"].as_str().unwrap_or_default() {
            "message_start" => {
                self.response["usage"] = event["message"]["usage"].clone();
                vec![
                    self.whole("response.created"),
                    self.whole("response.in_progress"),
                ]
            }
            "content_block_start" => self.open(&event["content_block"]),
            "content_block_delta" => self.delta(&event["delta"]),
            "content_block_stop" => self.close(),
            "message_delta" => {
                let input = self.response["usage"]["input_tokens"].as_u64().unwrap_or(0);
                let output = event["usage"]["output_tokens"].as_u64().unwrap_or(0);
                self.response["usage"] = json!({"input_tokens":input,"output_tokens":output,"total_tokens":input + output});
                self.response["status"] = if event["delta"]["stop_reason"] == "max_tokens" {
                    self.response["incomplete_details"] = json!({"reason":"max_output_tokens"});
                    "incomplete"
                } else {
                    "completed"
                }
                .into();
                Vec::new()
            }
            "message_stop" if self.response["status"] == "incomplete" => {
                vec![self.whole("response.incomplete")]
            }
            "message_stop" => vec![self.whole("response.completed")],
            "error" => {
                self.response["status"] = "failed".into();
                self.response["error"] =
                    json!({"code":"server_error","message":event["error"]["message"]});
                vec![self.whole("response.failed")]
            }
            _ => Vec::new(),
        }
    }
    fn open(&mut self, block: &Value) -> Vec<Value> {
        self.text.clear();
        let id = next_id();
        self.item = match block["type"].as_str() {
            Some("thinking") => json!({"id":format!("rs_{id}"),"type":"reasoning","summary":[]}),
            Some("tool_use") => {
                let name = block["name"].as_str().unwrap_or_default();
                let mut call = json!({"id":format!("fc_{id}"),"type":"function_call","status":"in_progress",
                    "call_id":block["id"],"name":name,"arguments":""});
                if let Some((namespace, name)) = self.namespaces.get(name) {
                    call["namespace"] = namespace.as_str().into();
                    call["name"] = name.as_str().into();
                }
                call
            }
            _ => {
                json!({"id":format!("msg_{id}"),"type":"message","role":"assistant","status":"in_progress","content":[]})
            }
        };
        let fields = json!({"output_index":self.output().len(),"item":self.item});
        let mut events = vec![self.event("response.output_item.added", fields)];
        if self.item["type"] == "message" {
            let part = json!({"content_index":0,"part":output_text("")});
            events.push(self.item_event("response.content_part.added", part));
        }
        events
    }
    fn delta(&mut self, delta: &Value) -> Vec<Value> {
        let (kind, field, mut fields) = match delta["type"].as_str() {
            Some("text_delta") => (
                "response.output_text.delta",
                "text",
                json!({"content_index":0}),
            ),
            Some("thinking_delta") => (
                "response.reasoning_summary_text.delta",
                "thinking",
                json!({"summary_index":0}),
            ),
            Some("input_json_delta") => (
                "response.function_call_arguments.delta",
                "partial_json",
                json!({}),
            ),
            _ => {
                self.item["encrypted_content"] = delta["signature"].clone();
                return Vec::new();
            }
        };
        let mut events = Vec::new();
        if field == "thinking" && self.text.is_empty() {
            let part = json!({"summary_index":0,"part":summary_text("")});
            events.push(self.item_event("response.reasoning_summary_part.added", part));
        }
        self.text
            .push_str(delta[field].as_str().unwrap_or_default());
        fields["delta"] = delta[field].clone();
        events.push(self.item_event(kind, fields));
        events
    }
    fn close(&mut self) -> Vec<Value> {
        let text = std::mem::take(&mut self.text);
        let mut events = Vec::new();
        match self.item["type"].as_str() {
            Some("message") => {
                let part = output_text(&text);
                let done = json!({"content_index":0,"text":text});
                events.push(self.item_event("response.output_text.done", done));
                let done = json!({"content_index":0,"part":part});
                events.push(self.item_event("response.content_part.done", done));
                self.item["content"] = json!([part]);
                self.item["status"] = "completed".into();
            }
            Some("function_call") => {
                let done = json!({"arguments":text});
                events.push(self.item_event("response.function_call_arguments.done", done));
                self.item["arguments"] = text.into();
                self.item["status"] = "completed".into();
            }
            _ if !text.is_empty() => {
                let part = summary_text(&text);
                let done = json!({"summary_index":0,"text":text});
                events.push(self.item_event("response.reasoning_summary_text.done", done));
                let done = json!({"summary_index":0,"part":part});
                events.push(self.item_event("response.reasoning_summary_part.done", done));
                self.item["summary"] = json!([part]);
            }
            _ => {}
        }
        let item = self.item.take();
        let done = json!({"output_index":self.output().len(),"item":item});
        events.push(self.event("response.output_item.done", done));
        self.output().push(item);
        events
    }
}
fn output_text(text: &str) -> Value {
    json!({"type":"output_text","text":text,"annotations":[]})
}
fn summary_text(text: &str) -> Value {
    json!({"type":"summary_text","text":text})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn translate(request: Value) -> Result<(messages::Prepared, Translator)> {
        let (request, translator) = Request::deserialize(request)?.translate()?;
        Ok((request.prepare(1.)?, translator))
    }
    fn agents() -> Value {
        json!([
            {"type":"function","name":"exec","description":"Run","strict":false,"parameters":{"type":"object","properties":{}}},
            {"type":"namespace","name":"agents","description":"Other agents","tools":[
                {"type":"function","name":"spawn","description":"Start","parameters":{"type":"object","properties":{}}},
                {"type":"function","name":"wait","description":"Wait","parameters":{"type":"object","properties":{}}}]},
            {"type":"web_search","external_web_access":false}
        ])
    }
    /// The Messages events of a turn that thinks, answers and calls a tool.
    fn turn() -> Vec<Value> {
        vec![
            json!({"type":"message_start","message":{"usage":{"input_tokens":10,"output_tokens":0}}}),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Spawn "}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"one."}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"glimmer-reasoning.v1:U3Bhd24gb25lLg=="}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}),
            json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Starting."}}),
            json!({"type":"content_block_stop","index":1}),
            json!({"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_1","name":"agents.spawn","input":{}}}),
            json!({"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"n\":1}"}}),
            json!({"type":"content_block_stop","index":2}),
            json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":7}}),
            json!({"type":"message_stop"}),
        ]
    }

    #[test]
    fn output_items_return_as_the_turn_they_came_from() {
        let question = json!({"role":"user","content":"Go"});
        let request =
            |input: Value| json!({"model":messages::MODEL,"tools":agents(),"input":input});
        let (_, mut translator) = translate(request(json!([question]))).unwrap();
        for event in turn() {
            translator.events(&event);
        }
        let mut input = vec![question];
        input.extend(translator.output().clone());
        input.push(json!({"type":"function_call_output","call_id":"toolu_1","output":"started"}));

        let (prepared, _) = translate(request(input.into())).unwrap();
        assert_eq!(
            prepared.messages,
            json!([
                {"role":"user","content":[{"type":"text","text":"Go"}]},
                {"role":"assistant","reasoning_content":"Spawn one."},
                {"role":"assistant","content":"Starting.","recipient":"commentary"},
                {"role":"assistant","tool_calls":[{"id":"toolu_1","type":"function","function":{"name":"agents.spawn","arguments":{"n":1}}}]},
                {"role":"tool","tool_call_id":"toolu_1","name":"agents.spawn","content":[{"type":"text","text":"started"}]}
            ])
        );
    }

    #[test]
    fn stream_is_complete_and_names_the_namespace() {
        let request = json!({"model":messages::MODEL,"tools":agents(),"input":"Go"});
        let (_, mut translator) = translate(request).unwrap();
        let events: Vec<_> = turn().iter().flat_map(|e| translator.events(e)).collect();
        for (i, event) in events.iter().enumerate() {
            assert_eq!(event["sequence_number"], i);
        }
        let done: Vec<_> = events
            .iter()
            .filter(|e| e["type"] == "response.output_item.done")
            .collect();
        assert_eq!(done[0]["item"]["summary"][0]["text"], "Spawn one.");
        assert_eq!(done[1]["item"]["content"][0]["text"], "Starting.");
        let call = &done[2]["item"];
        assert_eq!(
            [&call["namespace"], &call["name"], &call["arguments"]],
            ["agents", "spawn", "{\"n\":1}"]
        );
        let last = events.last().unwrap();
        assert_eq!(last["type"], "response.completed");
        assert_eq!(last["response"]["usage"]["total_tokens"], 17);
        assert_eq!(last["response"]["output"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn a_cut_off_reply_is_incomplete_and_an_error_fails() {
        let request = || json!({"model":messages::MODEL,"input":"Go"});
        let (_, mut translator) = translate(request()).unwrap();
        translator.events(&json!({"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":1}}));
        let events = translator.events(&json!({"type":"message_stop"}));
        assert_eq!(events[0]["type"], "response.incomplete");

        let (_, mut translator) = translate(request()).unwrap();
        let events = translator.events(
            &json!({"type":"error","error":{"type":"api_error","message":"out of memory"}}),
        );
        assert_eq!(events[0]["type"], "response.failed");
        assert_eq!(events[0]["response"]["error"]["message"], "out of memory");
    }

    #[test]
    fn functions_keep_their_namespace_in_the_prompt() {
        let request = json!({"model":messages::MODEL,"tools":agents(),"input":"Go"});
        let (prepared, _) = translate(request).unwrap();
        let tools = prepared.tools.as_array().unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[1]["name"], "agents");
        assert_eq!(tools[1]["tools"][1]["function"]["name"], "wait");
    }

    #[test]
    fn unsupported_input_is_named() {
        let request = json!({"model":messages::MODEL,"input":[
            {"role":"user","content":"Go"},{"type":"computer_call"}]});
        let error = translate(request).err().unwrap();
        assert!(format!("{error:#}").starts_with("input[1]: unknown variant `computer_call`"));
    }
}

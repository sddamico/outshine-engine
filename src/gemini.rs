//! The Gemini API, which Antigravity's CLI speaks, translated to and from the Messages
//! contract that the engine implements. Only its streaming method, as that client uses no
//! other.
use crate::{
    messages::{
        self, Block, Content, Message, OutputConfig, ResultPart, Role, Source, Thinking,
        ThinkingDisplay, ThinkingType, Tool,
    },
    prompt::Effort,
};
use anyhow::{Context, Result, ensure};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Request {
    /// Read one by one, so that an error can name the entry.
    contents: Vec<Value>,
    system_instruction: Option<Turn>,
    #[serde(default)]
    tools: Vec<ToolEntry>,
    #[serde(default)]
    tool_config: ToolConfig,
    #[serde(default)]
    generation_config: GenerationConfig,
}
#[derive(Deserialize)]
struct Turn {
    role: Option<Author>,
    #[serde(default)]
    parts: Vec<Part>,
}
#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Author {
    User,
    Model,
}
/// The field that is set tells the kind.
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Part {
    text: Option<String>,
    #[serde(default)]
    thought: bool,
    thought_signature: Option<String>,
    inline_data: Option<Blob>,
    function_call: Option<Call>,
    function_response: Option<CallResult>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Blob {
    mime_type: String,
    data: String,
}
#[derive(Deserialize)]
struct Call {
    id: String,
    name: String,
    #[serde(default)]
    args: serde_json::Map<String, Value>,
}
#[derive(Deserialize)]
struct CallResult {
    id: String,
    #[serde(default)]
    response: serde_json::Map<String, Value>,
    #[serde(default)]
    parts: Vec<Part>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct ToolEntry {
    /// The other kinds of tools run on Google's servers.
    #[serde(default)]
    function_declarations: Vec<Function>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Function {
    name: String,
    #[serde(default)]
    description: String,
    parameters: Option<Value>,
    parameters_json_schema: Option<Value>,
}
#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ToolConfig {
    #[serde(default)]
    function_calling_config: FunctionCalling,
}
#[derive(Default, Deserialize)]
struct FunctionCalling {
    mode: Option<String>,
}
#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GenerationConfig {
    max_output_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    #[serde(default)]
    stop_sequences: Vec<String>,
    response_mime_type: Option<String>,
    #[serde(default)]
    thinking_config: ThinkingConfig,
}
#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ThinkingConfig {
    #[serde(default)]
    include_thoughts: bool,
    thinking_level: Option<String>,
}

impl Blob {
    fn source(self) -> Source {
        Source {
            r#type: "base64".into(),
            media_type: self.mime_type,
            data: self.data,
        }
    }
}
impl CallResult {
    fn block(self) -> Result<Block> {
        // Clients put what a function returned in `output`, or in `error`.
        let field = |key| match self.response.get(key) {
            Some(Value::String(text)) if self.response.len() == 1 => Some(text.clone()),
            _ => None,
        };
        let error = field("error");
        let is_error = error.is_some();
        let text = error.or_else(|| field("output"));
        let text = text.unwrap_or_else(|| Value::Object(self.response.clone()).to_string());
        let mut content = vec![ResultPart::Text { text }];
        for part in self.parts {
            let blob = part.inline_data.context("unsupported part in a result")?;
            content.push(ResultPart::Image {
                source: blob.source(),
            });
        }
        Ok(Block::ToolResult {
            tool_use_id: self.id,
            content: Some(Content::Blocks(content)),
            is_error,
        })
    }
}
impl Part {
    /// The block and who wrote it, which clients get wrong for results.
    fn block(self, author: Role) -> Result<(Role, Block)> {
        if let Some(result) = self.function_response {
            return Ok((Role::User, result.block()?));
        }
        if let Some(Call { id, name, args }) = self.function_call {
            let input = args.into();
            return Ok((Role::Assistant, Block::ToolUse { id, name, input }));
        }
        if let Some(blob) = self.inline_data {
            let video = blob.mime_type.starts_with("video/");
            let source = blob.source();
            let block = if video {
                Block::Video { source }
            } else {
                Block::Image { source }
            };
            return Ok((author, block));
        }
        let text = self.text.context("unsupported kind of part")?;
        Ok((author, Block::Text { text }))
    }
}
/// A stream has the text in pieces, which some clients return as they came.
fn joined(parts: Vec<Part>) -> Vec<Part> {
    let mut joined: Vec<Part> = Vec::new();
    for part in parts {
        match (joined.last_mut(), &part) {
            (
                Some(Part {
                    text: Some(text),
                    thought,
                    ..
                }),
                Part {
                    text: Some(more),
                    thought: same,
                    thought_signature: None,
                    ..
                },
            ) if thought == same => text.push_str(more),
            _ => joined.push(part),
        }
    }
    joined
}
/// The signature that `Translator` encoded, or nothing for one of another model.
fn signature(encoded: Option<&str>) -> String {
    encoded
        .and_then(|encoded| BASE64.decode(encoded).ok())
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .unwrap_or_default()
}
impl Turn {
    /// Adds the turn to the conversation, in which results are the user's.
    fn append(self, messages: &mut Vec<Message>) -> Result<()> {
        let author = match self.role {
            Some(Author::Model) => Role::Assistant,
            Some(Author::User) | None => Role::User,
        };
        let mut thinking = String::new();
        for part in joined(self.parts) {
            if part.thought {
                thinking = part.text.unwrap_or_default();
                continue;
            }
            // The part after the reasoning carries its signature.
            let signature = signature(part.thought_signature.as_deref());
            if !thinking.is_empty() || !signature.is_empty() {
                let thinking = std::mem::take(&mut thinking);
                let reasoning = Block::Thinking {
                    thinking,
                    signature,
                };
                messages::append(messages, Role::Assistant, vec![reasoning]);
            }
            let (role, block) = part.block(author)?;
            messages::append(messages, role, vec![block]);
        }
        Ok(())
    }
}
impl Function {
    fn tool(self) -> Result<Tool> {
        ensure!(
            self.parameters.is_none(),
            "function {} needs its parameters in parametersJsonSchema",
            self.name
        );
        Ok(Tool {
            name: self.name,
            description: self.description,
            input_schema: self
                .parameters_json_schema
                .unwrap_or_else(|| json!({"type":"object","properties":{}})),
            defer_loading: false,
            namespace: None,
        })
    }
}
impl Request {
    /// The request to `model`, which the URL names.
    pub fn translate(self, model: &str) -> Result<messages::Request> {
        let config = self.generation_config;
        ensure!(
            config
                .response_mime_type
                .is_none_or(|kind| kind == "text/plain"),
            "responseMimeType supports only text/plain"
        );
        let mut messages = Vec::new();
        for (index, content) in self.contents.into_iter().enumerate() {
            Turn::deserialize(content)
                .map_err(Into::into)
                .and_then(|turn| turn.append(&mut messages))
                .with_context(|| format!("contents[{index}]"))?;
        }
        let system = self.system_instruction.map(|turn| {
            let text = turn.parts.into_iter().filter_map(|part| part.text);
            Content::Text(text.collect())
        });
        let functions = self.tools.into_iter().flat_map(|t| t.function_declarations);
        let mode = self.tool_config.function_calling_config.mode;
        let thinking = config.thinking_config;
        let level = thinking.thinking_level.map(|l| l.to_lowercase());
        Ok(messages::Request {
            model: model.into(),
            messages,
            max_tokens: config.max_output_tokens,
            system,
            tools: functions.map(Function::tool).collect::<Result<_>>()?,
            stream: true,
            temperature: config.temperature,
            top_p: config.top_p,
            top_k: config.top_k,
            stop_sequences: config.stop_sequences,
            tool_choice: mode.map_or(Value::Null, |mode| json!({"type":mode.to_lowercase()})),
            thinking: Some(Thinking {
                r#type: ThinkingType::Adaptive,
                display: Some(if thinking.include_thoughts {
                    ThinkingDisplay::Summarized
                } else {
                    ThinkingDisplay::Omitted
                }),
            }),
            output_config: Some(OutputConfig {
                effort: level.as_deref().map(Effort::named).transpose()?,
            }),
        })
    }
}

/// Turns the events of a Messages stream into the chunks of a Gemini stream.
#[derive(Default)]
pub struct Translator {
    id: Value,
    input_tokens: u64,
    /// Of the reasoning before the next part, encoded as the client's bytes have to be.
    signature: Option<String>,
    /// The call that is being generated, and its arguments so far.
    call: Option<(Value, String)>,
}
impl Translator {
    pub fn chunk(&mut self, event: &Value) -> Option<Value> {
        match event["type"].as_str()? {
            "message_start" => {
                self.id = event["message"]["id"].clone();
                self.input_tokens = event["message"]["usage"]["input_tokens"].as_u64()?;
                None
            }
            "content_block_start" if event["content_block"]["type"] == "tool_use" => {
                self.call = Some((event["content_block"].clone(), String::new()));
                None
            }
            // Reasoning right after other reasoning, whose signature needs a part of its own.
            "content_block_start"
                if event["content_block"]["type"] == "thinking" && self.signature.is_some() =>
            {
                let part = self.signed(json!({"text":""}));
                Some(self.candidate(&part))
            }
            "content_block_delta" => self.delta(&event["delta"]),
            "content_block_stop" => {
                let (call, arguments) = self.call.take()?;
                let args: Value = serde_json::from_str(&arguments).unwrap_or_default();
                let call = json!({"id":call["id"],"name":call["name"],"args":args});
                let part = self.signed(json!({"functionCall":call}));
                Some(self.candidate(&part))
            }
            "message_delta" => {
                let part = self.signed(json!({"text":""}));
                let mut chunk = self.candidate(&part);
                chunk["candidates"][0]["finishReason"] =
                    if event["delta"]["stop_reason"] == "max_tokens" {
                        "MAX_TOKENS"
                    } else {
                        "STOP"
                    }
                    .into();
                let output = event["usage"]["output_tokens"].as_u64()?;
                chunk["usageMetadata"] = json!({"promptTokenCount":self.input_tokens,
                    "candidatesTokenCount":output,"totalTokenCount":self.input_tokens + output});
                Some(chunk)
            }
            // Google's client takes a comment for a broken chunk.
            "ping" => Some(json!({})),
            "error" => {
                let message = event["error"]["message"].as_str().unwrap_or_default();
                Some(error(500, message))
            }
            _ => None,
        }
    }
    fn delta(&mut self, delta: &Value) -> Option<Value> {
        let part = match delta["type"].as_str()? {
            "thinking_delta" => json!({"text":delta["thinking"],"thought":true}),
            "text_delta" => self.signed(json!({"text":delta["text"]})),
            "signature_delta" => {
                self.signature = Some(BASE64.encode(delta["signature"].as_str()?));
                return None;
            }
            "input_json_delta" => {
                let (_, arguments) = self.call.as_mut()?;
                arguments.push_str(delta["partial_json"].as_str()?);
                return None;
            }
            _ => return None,
        };
        Some(self.candidate(&part))
    }
    fn signed(&mut self, mut part: Value) -> Value {
        if let Some(signature) = self.signature.take() {
            part["thoughtSignature"] = signature.into();
        }
        part
    }
    fn candidate(&self, part: &Value) -> Value {
        json!({"candidates":[{"index":0,"content":{"role":"model","parts":[part]}}],
            "modelVersion":messages::MODEL,"responseId":self.id})
    }
}
/// An error as Google's APIs report it.
pub fn error(code: u16, message: &str) -> Value {
    let status = match code {
        400 => "INVALID_ARGUMENT",
        404 => "NOT_FOUND",
        503 => "UNAVAILABLE",
        _ => "INTERNAL",
    };
    json!({"error":{"code":code,"message":message,"status":status}})
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prepare(contents: &Value) -> Result<messages::Prepared> {
        let request = json!({
            "systemInstruction":{"parts":[{"text":"Be brief."}]},
            "contents":contents,
            "generationConfig":{"maxOutputTokens":100,"thinkingConfig":{"includeThoughts":true,"thinkingLevel":"HIGH"}},
            "tools":[{"functionDeclarations":[
                {"name":"ls","description":"List","parametersJsonSchema":{"type":"object","properties":{}}}]},
                {"googleSearch":{}}]});
        Request::deserialize(request)?
            .translate(messages::MODEL)?
            .prepare(1.)
    }
    /// The Messages events of a turn that thinks, answers and calls a tool.
    fn turn() -> Vec<Value> {
        vec![
            json!({"type":"message_start","message":{"id":"msg_1","usage":{"input_tokens":10,"output_tokens":0}}}),
            json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"List it."}}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"glimmer-reasoning.v1:TGlzdCBpdC4="}}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}),
            json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"One "}}),
            json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"moment."}}),
            json!({"type":"content_block_stop","index":1}),
            json!({"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_1","name":"ls","input":{}}}),
            json!({"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"n\":1}"}}),
            json!({"type":"content_block_stop","index":2}),
            json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":7}}),
            json!({"type":"message_stop"}),
        ]
    }
    fn chunks(events: &[Value]) -> Vec<Value> {
        let mut translator = Translator::default();
        events.iter().filter_map(|e| translator.chunk(e)).collect()
    }
    fn part(chunk: &Value) -> &Value {
        &chunk["candidates"][0]["content"]["parts"][0]
    }

    /// The prompt that a client's next request makes of the turn and the call's result.
    fn returned(turn: &Value, author: &str) -> messages::Prepared {
        let result = json!({"id":"toolu_1","name":"ls","response":{"output":"a.txt"}});
        let contents = json!([
            {"role":"user","parts":[{"text":"Go"}]},
            {"role":"model","parts":turn},
            {"role":author,"parts":[{"functionResponse":result}]}
        ]);
        prepare(&contents).unwrap()
    }

    #[test]
    fn a_turn_returns_as_it_was_written() {
        let chunks = chunks(&turn());
        let as_it_came: Vec<_> = chunks.iter().map(part).collect();
        let prepared = returned(&json!(as_it_came), "user");
        assert_eq!(
            prepared.messages,
            json!([
                {"role":"system","content":[{"type":"text","text":"Be brief."}]},
                {"role":"user","content":[{"type":"text","text":"Go"}]},
                {"role":"assistant","reasoning_content":"List it."},
                {"role":"assistant","content":"One moment.","recipient":"commentary"},
                {"role":"assistant","tool_calls":[{"id":"toolu_1","type":"function","function":{"name":"ls","arguments":{"n":1}}}]},
                {"role":"tool","tool_call_id":"toolu_1","name":"ls","content":[{"type":"text","text":"a.txt"}]}
            ])
        );

        // agy 1.6.3 joins the text, signs a call that has no signature with a
        // placeholder, and leaves the results to the model.
        let text = &part(&chunks[1])["thoughtSignature"];
        let mut call = part(&chunks[3]).clone();
        call["thoughtSignature"] = "c2tpcF90aG91Z2h0X3NpZ25hdHVyZV92YWxpZGF0b3I=".into();
        let joined = json!({"text":"One moment.","thoughtSignature":text});
        let by_agy = returned(&json!([part(&chunks[0]), joined, call]), "model");
        assert_eq!(by_agy.messages, prepared.messages);

        assert_eq!(prepared.tools.as_array().unwrap().len(), 1);
        assert!(matches!(prepared.effort, Effort::High));
    }

    #[test]
    fn reasoning_without_text_or_calls_keeps_its_signature() {
        let mut events = turn();
        events.drain(5..12);
        let chunks = chunks(&events);
        let last = chunks.last().unwrap();
        assert!(part(last)["thoughtSignature"].is_string());
        assert_eq!(last["candidates"][0]["finishReason"], "STOP");
        assert_eq!(last["usageMetadata"]["totalTokenCount"], 17);
    }

    #[test]
    fn a_cut_off_reply_and_an_error_say_so() {
        let end = json!({"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":1}});
        let failure =
            json!({"type":"error","error":{"type":"api_error","message":"out of memory"}});
        let chunks = chunks(&[end, failure]);
        assert_eq!(chunks[0]["candidates"][0]["finishReason"], "MAX_TOKENS");
        assert_eq!(
            chunks[1]["error"],
            json!({"code":500,"message":"out of memory","status":"INTERNAL"})
        );
    }

    #[test]
    fn unsupported_input_is_named() {
        let error = |part: Value| {
            let contents =
                json!([{"role":"user","parts":[{"text":"Go"}]},{"role":"user","parts":[part]}]);
            format!("{:#}", prepare(&contents).err().unwrap())
        };
        let file = json!({"fileData":{"fileUri":"gs://a/b"}});
        assert_eq!(error(file), "contents[1]: unsupported kind of part");
    }
}

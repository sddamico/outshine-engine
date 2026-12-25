use crate::vision::Media;
use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{collections::HashSet, path::Path};

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    Low,
    Medium,
    High,
    #[serde(alias = "max")]
    XHigh,
}
impl Effort {
    /// The nearest to a level of the clients that name more of them than Glimmer has.
    pub fn named(level: &str) -> Result<Self> {
        Ok(match level {
            "none" | "minimal" | "low" => Self::Low,
            "medium" => Self::Medium,
            "high" => Self::High,
            "xhigh" | "max" => Self::XHigh,
            _ => bail!("unknown reasoning effort {level}"),
        })
    }
}

/// `json.dumps(value, ensure_ascii=False)`, which rendered the tool schemas and
/// arguments Glimmer was trained on.
struct PythonFormatter;
impl serde_json::ser::Formatter for PythonFormatter {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        writer.write_all(if first { b"" } else { b", " })
    }
    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        writer.write_all(if first { b"" } else { b", " })
    }
    fn begin_object_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
    ) -> std::io::Result<()> {
        writer.write_all(b": ")
    }
    fn write_f64<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        value: f64,
    ) -> std::io::Result<()> {
        writer.write_all(python_float(value).as_bytes())
    }
}
/// `repr(value)`
#[expect(clippy::expect_used, reason = "`{:e}` always writes a whole exponent")]
fn python_float(value: f64) -> String {
    let scientific = format!("{value:e}");
    let (digits, exponent) = scientific.split_once('e').expect("exponent");
    match exponent.parse::<i32>().expect("integer exponent") {
        -4..16 => format!("{value:?}"),
        e => format!("{digits}e{e:+03}"),
    }
}
fn python_string(
    state: &minijinja::State<'_, '_>,
    value: &minijinja::Value,
) -> std::result::Result<minijinja::Value, minijinja::Error> {
    if value.is_number() && !value.is_integer() {
        Ok(python_float(f64::try_from(value.clone())?).into())
    } else {
        minijinja::filters::string(state, value)
    }
}
fn python_json(value: &minijinja::Value) -> std::result::Result<String, minijinja::Error> {
    let mut out = Vec::new();
    value
        .serialize(&mut serde_json::Serializer::with_formatter(
            &mut out,
            PythonFormatter,
        ))
        .map_err(|e| {
            minijinja::Error::new(minijinja::ErrorKind::BadSerialization, e.to_string())
        })?;
    String::from_utf8(out)
        .map_err(|e| minijinja::Error::new(minijinja::ErrorKind::BadSerialization, e.to_string()))
}

/// How the prompt shows text from users, tools and earlier replies that could
/// read as a control token.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Escapes {
    /// Breaks up strings that spell a control token. Code such as `f <| x`,
    /// `a <|> b` or `<video>` stays as it is.
    #[default]
    ControlTokens,
    /// Breaks up every `<|`, `<image>` and `<video>`, as the checkpoint's
    /// template does.
    Template,
}
/// Messages that one thread renders at a time.
const PART: usize = 128;
/// What the template takes.
#[derive(Serialize)]
struct Conversation<'a> {
    messages: Vec<&'a Value>,
    tools: &'a Value,
    reasoning_effort: Effort,
    add_generation_prompt: bool,
    bos_token: &'static str,
    current_date: Option<&'static str>,
}
/// The part of the template that `Escapes::ControlTokens` replaces.
const TEMPLATE_ESCAPES: &str = "| replace('<|', '< |')
        | replace('<image>', '< image>')
        | replace('<video>', '< video>')";

fn break_control_tokens(text: &str, control: &HashSet<String>) -> String {
    let mut out = String::with_capacity(text.len());
    for (i, piece) in text.split("<|").enumerate() {
        if i > 0 {
            let name = piece.bytes().take_while(|&b| is_name(b)).count();
            let token = piece.get(..name + "|>".len());
            let spelled = token.is_some_and(|token| control.contains(&format!("<|{token}")));
            out.push_str(if spelled { "< |" } else { "<|" });
        }
        out.push_str(piece);
    }
    out
}
const fn is_name(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

pub struct Prompt {
    pub tokenizer: tokenizers::Tokenizer,
    templates: minijinja::Environment<'static>,
    cuts: [u32; CUTS.len()],
    assistant: u32,
    /// Every control token comes after the plain ones.
    first_control: u32,
    placeholders: [u32; 2],
    turn_ends: [u32; 2],
}
/// The byte that a letter of a byte-level token stands for. Printable bytes of Latin-1 stand
/// for themselves, and the others follow it in order.
fn byte(letter: char) -> Option<u8> {
    let code = u32::from(letter);
    u8::try_from(match code {
        0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff => code,
        0x100..=0x120 => code - 0x100,
        0x121..=0x142 => code - 0x121 + 0x7f,
        0x143 => 0xad,
        _ => return None,
    })
    .ok()
}
fn token_id(tokenizer: &tokenizers::Tokenizer, text: &str) -> Result<u32> {
    let id = tokenizer.token_to_id(text);
    id.with_context(|| format!("missing token {text}"))
}

/// Text of a conversation, as the template renders it, with the token ids it
/// stands for. Generated turns keep the ids the model sampled, even where they
/// spell something else than the turn the client sends back.
#[derive(Clone, Default, Serialize, Deserialize)]
pub struct Transcript {
    text: String,
    pub ids: Vec<u32>,
    /// Edges of control tokens. The tokenizer never merges across them, so the
    /// text after a cut can be encoded on its own.
    cuts: Vec<Cut>,
    /// First token of each image or video, with a hash of its data.
    media: Vec<(usize, u64)>,
}
#[derive(Clone, Copy, Serialize, Deserialize)]
struct Cut {
    byte: usize,
    token: usize,
}
/// Length of the beginning that two lists share. Whole blocks are compared at once, as a
/// conversation can have a million tokens.
pub fn shared<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    const BLOCK: usize = 512;
    let [blocks_a, blocks_b] = [a, b].map(|list| list.as_chunks::<BLOCK>().0);
    let blocks = blocks_a.iter().zip(blocks_b);
    let same = BLOCK * blocks.take_while(|(a, b)| a == b).count();
    let rest = a[same..].iter().zip(&b[same..]);
    same + rest.take_while(|(a, b)| a == b).count()
}
/// Bytes of a text that one thread encodes at a time, and after which it can be split.
pub const PIECE: usize = 32 << 10;
/// Splits `text` into pieces that encode to the same tokens as the whole. The tokenizer
/// joins a line break only with what is before it, and with white space and slashes after it.
fn pieces(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut rest = text;
    loop {
        let ends = rest.as_bytes().windows(2).enumerate().skip(PIECE);
        let end = |&(_, pair): &(usize, &[u8])| matches!(pair, [b'\n', next] if next.is_ascii_graphic() && *next != b'/');
        let Some((before, _)) = ends.into_iter().find(end) else {
            pieces.push(rest);
            return pieces;
        };
        let (piece, after) = rest.split_at(before + 1);
        pieces.push(piece);
        rest = after;
    }
}
const CUTS: [&str; 4] = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"];
const ASSISTANT: &str = "assistant";

/// A message the model finished.
pub struct Generated {
    /// End of its tokens in the turn.
    pub end: usize,
    /// The message in the next prompt, from its role on. Empty if clients leave
    /// it out.
    pub text: String,
}

impl Transcript {
    /// Leading tokens that both conversations agree on.
    pub fn common(&self, other: &Self) -> usize {
        let n = shared(&self.ids, &other.ids);
        // Placeholders are the same for every image.
        self.media
            .iter()
            .chain(&other.media)
            .filter(|m| !(self.media.contains(m) && other.media.contains(m)))
            .map(|&(token, _)| token)
            .fold(n, usize::min)
    }
    pub fn truncate(&mut self, tokens: usize) {
        if tokens >= self.ids.len() {
            return;
        }
        self.ids.truncate(tokens);
        self.cuts
            .truncate(self.cuts.partition_point(|c| c.token <= tokens));
        self.media.retain(|&(token, _)| token < tokens);
        // Only the text up to the last cut still has its tokens.
        self.text.truncate(self.cuts.last().map_or(0, |c| c.byte));
    }
    pub fn add_media(&mut self, token: usize, hash: u64) {
        self.media.push((token, hash));
    }
    /// The last cut inside the text shared with `text`.
    fn shared_cut(&self, text: &str) -> usize {
        let shared = shared(self.text.as_bytes(), text.as_bytes());
        // Content never spells a control token, because the template breaks it.
        let control = |byte: usize| {
            let (before, after) = text.split_at(byte);
            CUTS.iter()
                .any(|cut| after.starts_with(cut) || before.ends_with(cut))
        };
        let within = &self.cuts[..self.cuts.partition_point(|c| c.byte <= shared)];
        within
            .iter()
            .rposition(|c| control(c.byte))
            .map_or(0, |last| last + 1)
    }
}

impl Prompt {
    pub fn load(root: &Path) -> Result<Self> {
        Self::with_escapes(root, Escapes::default())
    }
    pub fn with_escapes(root: &Path, escapes: Escapes) -> Result<Self> {
        let tokenizer = tokenizers::Tokenizer::from_file(root.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("cannot read tokenizer.json of the checkpoint: {e}"))?;
        let mut template = std::fs::read_to_string(root.join("chat_template.jinja"))
            .context("cannot read chat_template.jinja of the checkpoint")?
            .replace("{%- generation %}", "")
            .replace("{%- endgeneration %}", "")
            // Minijinja walks a slice from its start for each message it looks up there.
            .replace("messages[1:]", "messages[1:] | list");
        let mut templates = minijinja::Environment::new();
        templates.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        templates.add_function(
            "raise_exception",
            |message: String| -> std::result::Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    message,
                ))
            },
        );
        templates.add_filter("tojson", python_json);
        templates.add_filter("string", python_string);
        if escapes == Escapes::ControlTokens {
            let control: HashSet<String> = tokenizer
                .get_added_tokens_decoder()
                .into_values()
                .map(|token| token.content)
                .collect();
            ensure!(
                template.contains(TEMPLATE_ESCAPES)
                    && control.iter().all(|token| {
                        let name = token.strip_prefix("<|").and_then(|t| t.strip_suffix("|>"));
                        name.is_some_and(|name| name.bytes().all(is_name))
                    }),
                "unknown control tokens; use the template's own escapes"
            );
            template = template.replace(TEMPLATE_ESCAPES, "| break_control_tokens");
            templates.add_filter("break_control_tokens", move |value: minijinja::Value| {
                let broken = value
                    .as_str()
                    .filter(|text| text.contains("<|"))
                    .map(|text| break_control_tokens(text, &control).into());
                broken.unwrap_or(value)
            });
        }
        templates.add_template_owned("chat", template)?;
        let mut cuts = [0; CUTS.len()];
        let token = |text| token_id(&tokenizer, text);
        for (id, text) in cuts.iter_mut().zip(CUTS) {
            *id = token(text)?;
        }
        Ok(Self {
            assistant: token(ASSISTANT)?,
            first_control: u32::try_from(tokenizer.get_vocab_size(false))?,
            placeholders: [token(Media::Image.token())?, token(Media::Video.token())?],
            turn_ends: [token("<|eot|>")?, token("<|end_of_text|>")?],
            tokenizer,
            templates,
            cuts,
        })
    }
    /// The prompt for a list of messages. Several threads share a long one.
    pub fn render(&self, messages: &Value, tools: &Value, effort: Effort) -> Result<String> {
        let messages = messages.as_array().context("the messages are no list")?;
        self.render_parts(messages, tools, effort, PART)
    }
    /// Renders `size` messages at a time. The template writes each message on its own but
    /// for the end of a tool call, which depends on whose message is next.
    pub fn render_parts(
        &self,
        messages: &[Value],
        tools: &Value,
        effort: Effort,
        size: usize,
    ) -> Result<String> {
        let system = json!({"role":"system","content":"-"});
        let parts = messages.len().div_ceil(size).max(1);
        let part = |i: usize| -> Result<String> {
            let end = messages.len().min((i + 1) * size);
            let next = messages
                .get(end)
                .map(|next| json!({"role":next["role"],"name":"-","content":"-"}));
            // Only the first part opens with the instructions, and with the tools.
            let (opening, tools) = if i == 0 {
                (None, tools)
            } else {
                (Some(&system), &Value::Null)
            };
            let shown = opening
                .into_iter()
                .chain(&messages[i * size..end])
                .chain(&next);
            let text = self.templates.get_template("chat")?.render(Conversation {
                messages: shown.collect(),
                tools,
                reasoning_effort: effort,
                add_generation_prompt: next.is_none(),
                bos_token: "<|begin_of_text|>",
                current_date: None,
            })?;
            let [start, .., end] = CUTS;
            let mut own = text.as_str();
            if opening.is_some() {
                (_, own) = own.split_once(end).context("no system message")?;
            }
            if next.is_some() {
                let last = own.rfind(start).context("no next message")?;
                (own, _) = own.split_at(last);
            }
            Ok(own.to_owned())
        };
        (0..parts).into_par_iter().map(part).collect()
    }
    /// Encodes `text`, taking the tokens of its longest known beginning from
    /// `known`.
    pub fn transcribe<'a>(
        &self,
        text: &str,
        known: impl Iterator<Item = &'a Transcript>,
    ) -> Result<Transcript> {
        let mut out = Transcript::default();
        if let Some((cuts, known)) = known
            .map(|t| (t.shared_cut(text), t))
            .max_by_key(|&(cuts, t)| cuts.checked_sub(1).map(|i| t.cuts[i].byte))
            && let Some(&Cut { byte, token }) = known.cuts[..cuts].last()
        {
            let (shared, _) = text
                .split_at_checked(byte)
                .context("a cut in a character")?;
            out.text.push_str(shared);
            out.ids.extend_from_slice(&known.ids[..token]);
            out.cuts.extend_from_slice(&known.cuts[..cuts]);
        }
        let tail = text.get(out.text.len()..).context("a cut in a character")?;
        let ids = self.encode(tail)?;
        self.append(&mut out, tail, &ids);
        Ok(out)
    }
    /// Length of the first message, which holds the instructions and tools.
    pub fn first_message(&self, ids: &[u32]) -> usize {
        let [.., end] = self.cuts;
        ids.iter().position(|&id| id == end).map_or(0, |i| i + 1)
    }
    /// The text of each message of an assistant turn, from its role on.
    pub fn render_turn(&self, messages: &[Option<Value>]) -> Result<Vec<String>> {
        let present: Vec<_> = messages.iter().flatten().collect();
        let text = self.render(&json!(present), &Value::Null, Effort::Low)?;
        // The system message comes before the turn.
        let mut texts = text.split(CUTS[0]).skip(2).map(str::to_owned);
        let texts = messages
            .iter()
            .map(|m| m.as_ref().and_then(|_| texts.next()));
        Ok(texts.map(Option::unwrap_or_default).collect())
    }
    /// Adds a turn the model generated, whose first messages are `finished`.
    /// The next prompt that repeats their text gets the tokens in `ids`.
    pub fn append_generated(
        &self,
        transcript: &mut Transcript,
        ids: &[u32],
        finished: &[Generated],
    ) -> Result<()> {
        // The prompt ends with the role of the first message.
        let mut open = true;
        let mut start = 0;
        for &Generated { end, ref text } in finished {
            let message = &ids[start..end];
            if !self.is_message(message, start == 0) {
                break;
            }
            let token = transcript.ids.len() + message.len();
            if let Some(after_role) = text.strip_prefix(ASSISTANT) {
                if !open {
                    transcript.text.push_str(CUTS[0]);
                    transcript.text.push_str(ASSISTANT);
                }
                open = false;
                transcript.text.push_str(after_role);
                // The KV cache often lacks the last token of a turn.
                transcript.cuts.push(Cut {
                    byte: transcript.text.rfind("<|").context("open message")?,
                    token: token - 1,
                });
            }
            transcript.ids.extend_from_slice(message);
            transcript.cuts.push(Cut {
                byte: transcript.text.len(),
                token,
            });
            start = end;
        }
        // No cuts in the rest, whose plain tokens can spell control tokens.
        transcript.ids.extend_from_slice(&ids[start..]);
        Ok(())
    }
    /// Whether `ids` are one assistant message without control tokens in its
    /// content. The client gets those as text, and sending that text back must
    /// not turn it into control tokens.
    fn is_message(&self, ids: &[u32], role_in_prompt: bool) -> bool {
        let [start, message, ..] = self.cuts;
        let ids = match ids {
            ids if role_in_prompt => ids,
            [first, role, ids @ ..] if (*first, *role) == (start, self.assistant) => ids,
            _ => return false,
        };
        let mut control = ids.iter().filter(|&&id| id >= self.first_control);
        control.next() == Some(&message) && control.next() == ids.last() && control.next().is_none()
    }
    fn append(&self, transcript: &mut Transcript, text: &str, ids: &[u32]) {
        let (bytes, tokens) = (transcript.text.len(), transcript.ids.len());
        let mut at = 0;
        for (i, id) in ids.iter().enumerate() {
            if let Some(control) = self.cuts.iter().position(|c| c == id) {
                let Some(found) = text.get(at..).and_then(|t| t.find(CUTS[control])) else {
                    break;
                };
                at += found + CUTS[control].len();
                transcript.cuts.push(Cut {
                    byte: bytes + at,
                    token: tokens + i + 1,
                });
            }
        }
        transcript.text.push_str(text);
        transcript.ids.extend_from_slice(ids);
    }
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoded = self.tokenizer.encode_batch_fast(pieces(text), false);
        let encoded = encoded.map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(encoded
            .iter()
            .flat_map(tokenizers::Encoding::get_ids)
            .copied()
            .collect())
    }
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(ids, false)
            .map_err(|e| anyhow::anyhow!("{e}"))
    }
    /// The bytes that the token `id` stands for, which can be a part of a character.
    pub fn bytes(&self, id: u32) -> Vec<u8> {
        let token = self.tokenizer.id_to_token(id).unwrap_or_default();
        let mut bytes = Vec::with_capacity(token.len());
        for letter in token.chars() {
            match byte(letter) {
                Some(byte) => bytes.push(byte),
                None => bytes.extend_from_slice(letter.encode_utf8(&mut [0; 4]).as_bytes()),
            }
        }
        bytes
    }
    pub fn token(&self, text: &str) -> Result<u32> {
        token_id(&self.tokenizer, text)
    }
    /// Whether `id` stands for one embedding of an image or a video.
    pub fn is_placeholder(&self, id: u32) -> bool {
        self.placeholders.contains(&id)
    }
    /// Whether the model ends its turn with `id`.
    pub fn ends_turn(&self, id: u32) -> bool {
        self.turn_ends.contains(&id)
    }
}

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::Path;

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    Low,
    Medium,
    High,
    #[serde(alias = "max")]
    XHigh,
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
fn python_float(value: f64) -> String {
    let scientific = format!("{value:e}");
    let (digits, exponent) = scientific.split_once('e').expect("exponent");
    match exponent.parse::<i32>().expect("integer exponent") {
        -4..16 => format!("{value:?}"),
        e => format!("{digits}e{e:+03}"),
    }
}
fn python_string(
    state: &minijinja::State,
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
    Ok(String::from_utf8(out).expect("JSON is UTF-8"))
}

pub struct Prompt {
    pub tokenizer: tokenizers::Tokenizer,
    templates: minijinja::Environment<'static>,
    cuts: [u32; CUTS.len()],
}

/// Text of a conversation with the token ids it stands for. Generated turns
/// keep the ids the model sampled, which the tokenizer could split differently.
#[derive(Clone, Default)]
pub struct Transcript {
    text: String,
    pub ids: Vec<u32>,
    /// Ends of control tokens. The tokenizer never merges across them, so the
    /// text after a cut can be encoded on its own.
    cuts: Vec<Cut>,
    /// First token of each image or video, with a hash of its data.
    media: Vec<(usize, u64)>,
}
#[derive(Clone, Copy)]
struct Cut {
    byte: usize,
    token: usize,
}
const CUTS: [&str; 4] = ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>"];

impl Transcript {
    /// Leading tokens that both conversations agree on.
    pub fn common(&self, other: &Self) -> usize {
        let n = self
            .ids
            .iter()
            .zip(&other.ids)
            .take_while(|(a, b)| a == b)
            .count();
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
        let shared = self
            .text
            .bytes()
            .zip(text.bytes())
            .take_while(|(a, b)| a == b)
            .count();
        self.cuts.partition_point(|c| c.byte <= shared)
    }
}

impl Prompt {
    pub fn load(root: &Path) -> Result<Self> {
        let tokenizer = tokenizers::Tokenizer::from_file(root.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let template = std::fs::read_to_string(root.join("chat_template.jinja"))?
            .replace("{%- generation %}", "")
            .replace("{%- endgeneration %}", "");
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
        templates.add_template_owned("chat", template)?;
        let mut cuts = [0; CUTS.len()];
        for (id, text) in cuts.iter_mut().zip(CUTS) {
            *id = tokenizer
                .token_to_id(text)
                .with_context(|| format!("missing token {text}"))?;
        }
        Ok(Self {
            tokenizer,
            templates,
            cuts,
        })
    }
    pub fn render(&self, messages: &Value, tools: &Value, effort: Effort) -> Result<String> {
        Ok(self.templates.get_template("chat")?.render(json!({"messages":messages,"tools":tools,"reasoning_effort":effort,"add_generation_prompt":true,"bos_token":"<|begin_of_text|>","current_date":null}))?)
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
            out.text.push_str(&text[..byte]);
            out.ids.extend_from_slice(&known.ids[..token]);
            out.cuts.extend_from_slice(&known.cuts[..cuts]);
        }
        let tail = &text[out.text.len()..];
        let ids = self.encode(tail)?;
        self.append(&mut out, tail, &ids);
        Ok(out)
    }
    /// Length of the first message, which holds the instructions and tools.
    pub fn first_message(&self, ids: &[u32]) -> usize {
        let [.., end] = self.cuts;
        ids.iter().position(|&id| id == end).map_or(0, |i| i + 1)
    }
    /// Adds a turn the model generated.
    pub fn append_generated(&self, transcript: &mut Transcript, ids: &[u32]) -> Result<()> {
        let text = self.decode(ids)?;
        self.append(transcript, &text, ids);
        Ok(())
    }
    fn append(&self, transcript: &mut Transcript, text: &str, ids: &[u32]) {
        let (bytes, tokens) = (transcript.text.len(), transcript.ids.len());
        let mut at = 0;
        for (i, id) in ids.iter().enumerate() {
            if let Some(control) = self.cuts.iter().position(|c| c == id) {
                let Some(found) = text[at..].find(CUTS[control]) else {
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
        Ok(self
            .tokenizer
            .encode_fast(text, false)
            .map_err(|e| anyhow::anyhow!("{e}"))?
            .get_ids()
            .to_vec())
    }
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(ids, false)
            .map_err(|e| anyhow::anyhow!("{e}"))
    }
    pub fn token(&self, text: &str) -> Result<u32> {
        self.tokenizer
            .token_to_id(text)
            .with_context(|| format!("missing token {text}"))
    }
}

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

pub struct Prompt {
    pub tokenizer: tokenizers::Tokenizer,
    template: String,
}

/// The Glimmer tokenizer treats <|start|> as a standalone token. Splitting
/// after it lets the next turn retokenize the assistant header and its body
/// together, even when the next recipient changes.
#[derive(Default)]
pub(crate) struct PromptPrefix {
    text: String,
    ids: Vec<u32>,
}

impl PromptPrefix {
    pub fn encode(&self, prompt: &Prompt, text: &str) -> Result<Vec<u32>> {
        if !self.ids.is_empty()
            && let Some(tail) = text.strip_prefix(&self.text)
        {
            let suffix = prompt.encode(tail)?;
            let mut ids = Vec::with_capacity(self.ids.len() + suffix.len());
            ids.extend_from_slice(&self.ids);
            ids.extend(suffix);
            Ok(ids)
        } else {
            prompt.encode(text)
        }
    }

    pub fn remember(&mut self, prompt: &Prompt, mut text: String, ids: &[u32]) -> Result<()> {
        const START: &str = "<|start|>";
        let start = prompt.token(START)?;
        let byte = text.rfind(START).context("missing message header")?;
        let token = ids
            .iter()
            .rposition(|&id| id == start)
            .context("missing header token")?;
        text.truncate(byte + START.len());
        self.text = text;
        self.ids.clear();
        self.ids.extend_from_slice(&ids[..=token]);
        Ok(())
    }
}

impl Prompt {
    pub fn load(root: &Path) -> Result<Self> {
        let tokenizer = tokenizers::Tokenizer::from_file(root.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let template = std::fs::read_to_string(root.join("chat_template.jinja"))?
            .replace("{%- generation %}", "")
            .replace("{%- endgeneration %}", "");
        Ok(Self {
            tokenizer,
            template,
        })
    }
    pub fn render(&self, messages: &Value, tools: &Value, effort: Effort) -> Result<String> {
        let mut env = minijinja::Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function(
            "raise_exception",
            |message: String| -> std::result::Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    message,
                ))
            },
        );
        env.add_template("chat", &self.template)?;
        Ok(env.get_template("chat")?.render(json!({"messages":messages,"tools":tools,"reasoning_effort":effort,"add_generation_prompt":true,"bos_token":"<|begin_of_text|>","current_date":null}))?)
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

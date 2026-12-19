use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::path::Path;

pub struct Prompt {
    pub tokenizer: tokenizers::Tokenizer,
    template: String,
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
    pub fn render(&self, messages: &Value, tools: &Value, effort: &str) -> Result<String> {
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
            .encode(text, false)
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

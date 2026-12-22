//! Close a looping private Glimmer message, keeping the next recipient
//! open so the model can still select a tool.
use crate::prompt::Prompt;
use anyhow::Result;
use std::collections::HashMap;

const CHECK: usize = 512;
const WINDOW: usize = 2048;
const HISTORY: usize = 8192;
const PASSAGE: usize = 16;

fn repeats(tokens: &[u32]) -> bool {
    if tokens.len() < WINDOW {
        return false;
    }
    // Count exact token sequences. Require at least three copies of a
    // passage and a quarter of the recent window covered by such passages.
    let mut counts = HashMap::with_capacity(tokens.len());
    for phrase in tokens.windows(PASSAGE) {
        *counts.entry(phrase).or_insert(0usize) += 1;
    }
    let mut covered = 0;
    let mut end = 0;
    for (i, phrase) in tokens[tokens.len() - WINDOW..].windows(PASSAGE).enumerate() {
        if counts[phrase] >= 3 {
            covered += i + PASSAGE - end.max(i);
            end = i + PASSAGE;
        }
    }
    covered >= WINDOW / 4
}

pub struct ReasoningGuard {
    open: Vec<u32>,
    close: Vec<u32>,
    answer: Vec<u32>,
    matched: usize,
    tokens: Vec<u32>,
    pending: std::vec::IntoIter<u32>,
    concluded: bool,
}

impl ReasoningGuard {
    pub fn new(prompt: &Prompt) -> Result<Self> {
        Ok(Self {
            open: prompt.encode(" to=self<|message|>")?,
            close: prompt.encode("<|eom|><|start|>assistant")?,
            answer: prompt.encode("<|eom|><|start|>assistant to=user<|message|>")?,
            matched: 0,
            tokens: Vec::new(),
            pending: Vec::new().into_iter(),
            concluded: false,
        })
    }

    pub fn next_control(&mut self) -> Option<u32> {
        self.pending.next()
    }

    pub fn observe(&mut self, token: u32) {
        if self.matched < self.open.len() {
            self.matched = if token == self.open[self.matched] {
                self.matched + 1
            } else {
                usize::from(token == self.open[0])
            };
            if self.concluded && self.matched == self.open.len() {
                // A second private message immediately after an intervention
                // would restart the loop. Ask for the answer directly.
                self.pending = self.answer.clone().into_iter();
                self.matched = 0;
            }
            return;
        }
        if token == self.close[0] {
            self.tokens.clear();
            self.matched = 0;
            return;
        }
        self.tokens.push(token);
        if self.tokens.len().is_multiple_of(CHECK) {
            if self.tokens.len() > HISTORY {
                self.tokens.drain(..CHECK);
            }
            if repeats(&self.tokens) {
                tracing::info!("closing repeated private reasoning");
                self.pending = self.close.clone().into_iter();
                self.concluded = true;
                self.matched = 0;
                self.tokens.clear();
            }
        }
    }
}

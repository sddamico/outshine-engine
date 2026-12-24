//! Close a looping private Glimmer message, keeping the next recipient
//! open so the model can still select a tool. The measure of a loop and its
//! thresholds are Strata's, as Infernix has them, on tokens instead of words.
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

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::{collection::vec, prelude::*};

    /// Whether the recent tokens inside passages that occur three times are a quarter.
    fn mostly_repeated(tokens: &[u32]) -> bool {
        let recent = tokens.len() - WINDOW;
        let copies = |passage: &[u32]| tokens.windows(PASSAGE).filter(|w| *w == passage).count();
        let mut repeated = vec![false; tokens.len()];
        for start in recent..=tokens.len() - PASSAGE {
            let passage = start..start + PASSAGE;
            if copies(&tokens[passage.clone()]) >= 3 {
                repeated[passage].fill(true);
            }
        }
        repeated.iter().filter(|&&r| r).count() >= WINDOW / 4
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(24))]

        /// Passages of different lengths, each repeated a few times among new tokens.
        #[test]
        fn a_loop_is_a_quarter_of_repeated_passages(
            parts in vec((1..200usize, 1..5usize, 0..300usize), 6..12),
        ) {
            let mut new = 0..;
            let mut tokens = Vec::new();
            for (length, copies, others) in parts {
                let passage: Vec<u32> = new.by_ref().take(length).collect();
                (0..copies).for_each(|_| tokens.extend(&passage));
                tokens.extend(new.by_ref().take(others));
            }
            let expected = tokens.len() >= WINDOW && mostly_repeated(&tokens);
            prop_assert_eq!(repeats(&tokens), expected);
        }
    }
}

//! The place of one conversation on the GPU.

use crate::{
    draft::{self, Draft},
    gpu::{Gpu, PagePool},
    model::{Model, Sequence},
    prompt::Transcript,
};
use anyhow::Result;

pub struct Slot {
    pub sequence: Sequence,
    /// Present with a drafter, whether or not it saw the conversation.
    pub context: Option<draft::Context>,
    /// The conversation. The sequence may not have come to its end yet.
    pub live: Transcript,
}
impl Slot {
    pub fn new(model: &Model, draft: Option<&Draft>, pool: &PagePool) -> Result<Self> {
        Ok(Self {
            sequence: model.sequence(pool)?,
            context: draft.map(Draft::context).transpose()?,
            live: Transcript::default(),
        })
    }
    /// The tokens of `prompt` that need not be computed again. Its last one is not
    /// among them, as the logits after it are not kept.
    pub fn resident(&self, prompt: &Transcript) -> usize {
        let common = self.live.common(prompt).min(self.sequence.position);
        let tokens = common.min(prompt.ids.len() - 1);
        if self.sequence.can_resume(tokens) {
            tokens
        } else {
            0
        }
    }
    /// Goes back to the first `tokens` tokens. Without any the slot can start over.
    pub fn rewind(&mut self, tokens: usize) {
        self.sequence.position = tokens;
        if let Some(context) = &mut self.context {
            context.rewind(tokens);
        }
    }
    /// Takes over the first `tokens` tokens of `other`, which are resident there.
    pub fn copy_from(&mut self, gpu: &Gpu, other: &Self, tokens: usize) -> Result<()> {
        // Copies to the host may still read what this overwrites.
        gpu.wait_aside()?;
        self.sequence.copy_from(gpu, &other.sequence, tokens)?;
        if let (Some(to), Some(from)) = (&mut self.context, &other.context) {
            to.copy_from(gpu, from, tokens)?;
        }
        Ok(())
    }
    /// Cuts the conversation to what both the sequence and the transcript hold.
    pub fn settle(&mut self) {
        self.live.truncate(self.sequence.position);
        self.sequence.position = self.live.ids.len();
    }
    /// Forgets the conversation and gives back its pages, which copies to the host
    /// may still read.
    pub fn clear(&mut self, gpu: &Gpu) -> Result<()> {
        gpu.wait_aside()?;
        self.live = Transcript::default();
        self.rewind(0);
        self.sequence.release(0);
        Ok(())
    }
}

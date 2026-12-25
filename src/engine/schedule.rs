//! Which prompt is read next, and how much of it while others wait.
//!
//! A pass over 1,536 tokens takes 60 ms at the beginning of a conversation and twelve times
//! as long after a million tokens. Nothing else runs meanwhile.

use std::time::Duration;

/// How long a chunk of a prompt can hold up the replies and prompts of others.
pub(super) const CHUNK_SHARE: Duration = Duration::from_millis(100);
/// Chunks that shorter prompts get before the oldest one has its next.
const OVERTAKING: usize = 3;
/// Shorter chunks are a multiple of the 128 positions whose codes are computed together.
const STEP: usize = 128;

/// How fast the GPU reads prompts, by the last chunk that it was timed for.
pub(super) struct Pace {
    /// Seconds for a token without history.
    token: f64,
}
impl Default for Pace {
    fn default() -> Self {
        Self { token: 40e-6 }
    }
}
impl Pace {
    /// Seconds that a pass takes for any number of tokens.
    const PASS: f64 = 10e-3;
    /// Tokens of history that take as long as all else that a token needs.
    const HISTORY: f64 = 100e3;

    fn slowdown(history: usize) -> f64 {
        1. + history as f64 / Self::HISTORY
    }
    /// Takes note of a chunk of `tokens` tokens after `history` others. A short one says
    /// little about longer ones.
    pub fn learn(&mut self, tokens: usize, history: usize, took: Duration) {
        if tokens >= STEP {
            let spent = (took.as_secs_f64() - Self::PASS).max(0.);
            self.token = spent / tokens as f64 / Self::slowdown(history);
        }
    }
    /// The most tokens after `history` others that a pass reads within `CHUNK_SHARE`, but
    /// at least a few and at most `most`.
    pub fn tokens(&self, history: usize, most: usize) -> usize {
        let time = CHUNK_SHARE.as_secs_f64() - Self::PASS;
        let step = self.token * Self::slowdown(history) * STEP as f64;
        let steps = (1..=most / STEP).take_while(|&steps| steps as f64 * step <= time);
        // The longest chunk need not be a multiple.
        match steps.count() {
            steps if steps == most / STEP => most,
            steps => steps.max(1) * STEP,
        }
    }
}

/// A prompt that is not read to its end.
#[derive(Clone, Copy)]
pub(super) struct Unread {
    pub seat: usize,
    pub tokens: usize,
    /// Grows from one request to the next.
    pub started: u64,
}
/// Has the prompt with the least left read first, so that a short one does not wait minutes
/// for a long one. The oldest still gets every fourth chunk.
#[derive(Default)]
pub(super) struct Readers {
    /// Chunks of others since the oldest prompt had its last.
    overtaken: usize,
}
impl Readers {
    /// The seat whose prompt has its next chunk read.
    pub fn next(&mut self, prompts: impl Iterator<Item = Unread> + Clone) -> Option<usize> {
        let oldest = prompts.clone().min_by_key(|prompt| prompt.started)?;
        let shortest = prompts.min_by_key(|prompt| (prompt.tokens, prompt.started))?;
        let overtakes = shortest.seat != oldest.seat && self.overtaken < OVERTAKING;
        self.overtaken = if overtakes { self.overtaken + 1 } else { 0 };
        Some(if overtakes { shortest } else { oldest }.seat)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::{collection::vec, prelude::*};

    /// Milliseconds of passes on an RTX 5090, by tokens and history.
    const TIMES: [(usize, usize, f64); 6] = [
        (400, 131_072, 46.6),
        (1024, 131_072, 107.6),
        (400, 524_288, 105.4),
        (1024, 524_288, 264.2),
        (400, 1_040_000, 190.9),
        (1024, 1_040_000, 491.6),
    ];
    fn milliseconds(ms: f64) -> Duration {
        Duration::from_secs_f64(ms / 1e3)
    }

    #[test]
    fn chunks_beside_others_keep_to_their_share_whatever_was_timed_last() {
        for (tokens, history, ms) in TIMES {
            let mut pace = Pace::default();
            pace.learn(tokens, history, milliseconds(ms));
            for (tokens, history, ms) in TIMES {
                let chunk = pace.tokens(history, 1536);
                let took = ms * chunk as f64 / tokens as f64;
                assert!(
                    (40. ..150.).contains(&took),
                    "{chunk} tokens take {took} ms"
                );
            }
        }
    }
    #[test]
    fn a_chunk_of_a_short_conversation_keeps_its_size() {
        assert_eq!(Pace::default().tokens(30_000, 1536), 1536);
        assert_eq!(Pace::default().tokens(30_000, 400), 400);
    }

    proptest! {
        #[test]
        fn a_chunk_has_tokens_but_not_too_many(
            tokens in 1..5000usize, history in 0..1usize << 20, ms in 0.0..1e4,
            next in 0..1usize << 20, most in 1..3000usize,
        ) {
            let mut pace = Pace::default();
            pace.learn(tokens, history, milliseconds(ms));
            let chunk = pace.tokens(next, most);
            prop_assert!(chunk > 0 && chunk <= most);
            prop_assert!(chunk == most || chunk.is_multiple_of(STEP));
        }

        #[test]
        fn short_prompts_wait_little_and_a_long_one_goes_on(
            short in vec(1..20usize, 1..50),
        ) {
            const LONG: usize = 1000;
            let mut readers = Readers::default();
            let mut long = Unread { seat: 0, tokens: LONG, started: 0 };
            // The next one comes as soon as the last one is read.
            for (&tokens, started) in short.iter().zip(1..) {
                let mut short = Unread { seat: 1, tokens, started };
                let mut chunks = 0;
                while short.tokens > 0 {
                    let read = readers.next([long, short].into_iter()).unwrap();
                    [&mut long, &mut short][read].tokens -= 1;
                    chunks += 1;
                }
                prop_assert!(chunks <= tokens + tokens.div_ceil(OVERTAKING));
            }
            let chunks = short.iter().sum::<usize>();
            prop_assert_eq!(LONG - long.tokens, (chunks - 1) / OVERTAKING);
        }
    }
}

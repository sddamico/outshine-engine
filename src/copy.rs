//! A request repeats its own text: the wrapping of a tool call, a path, the
//! lines an edit quotes. Where the last tokens occurred before, the tokens
//! that followed them are drafts for what follows now.

use crate::prompt::shared;
use std::num::NonZeroU32;

/// Tokens two places share before one counts as an occurrence of the other.
const MATCH: usize = 8;
/// Latest occurrences compared for the one that shares most.
const OCCURRENCES: usize = 8;
/// Tokens compared between occurrences.
const SHARED: usize = 64;
/// The drafts a copy adds to a round. With a whole block they fill the 32 rows
/// of every other pass, and fewer than half are accepted.
const EXTENSION: usize = 16;
/// The drafts it adds once `SHARED` tokens agree, as in a file written anew:
/// most are accepted, and 64 rows take 2 ms more than 32.
pub const LONG_EXTENSION: usize = 48;

/// An odd number whose bits have no pattern, by which hashes of runs are multiplied.
const MIXER: u64 = 0x9e37_79b9_7f4a_7c15;

/// The number of tokens up to the end of an occurrence.
type End = NonZeroU32;

/// The tokens of a request, prompt and reply, and where every run of `MATCH`
/// of them occurs.
#[derive(Debug, Default)]
pub struct Text {
    tokens: Vec<u32>,
    latest: Runs,
    /// For the run ending at each token, its occurrence before that one.
    earlier: Vec<Option<End>>,
}

/// The latest occurrence of every run in a text. It is where the hash of the run says or in
/// the next free place after that. Runs leave in the reverse order in which they came, so no
/// other one ever has to move up.
///
/// A `HashMap` takes eight times as long for the million tokens of a long conversation.
#[derive(Debug, Default)]
struct Runs(
    /// With some more bits of the hash, as finding out in the text whether it is the same
    /// run takes longer.
    Vec<Option<(u32, End)>>,
);
impl Runs {
    /// Empty places for the runs of `tokens` tokens. Half as many again still fit.
    fn for_tokens(tokens: usize) -> Self {
        Self(vec![None; (2 * tokens).next_power_of_two()])
    }
    const fn is_crowded(&self, tokens: usize) -> bool {
        4 * tokens > 3 * self.0.len()
    }
    /// Where `run` is or belongs, and the bits to keep with it.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "each half of the hash has its own use"
    )]
    fn place(&self, tokens: &[u32], run: &[u32; MATCH]) -> (usize, u32) {
        let pairs = run.as_chunks::<2>().0.iter();
        let hash = pairs.fold(0, |hash: u64, &[a, b]| {
            let mixed = (hash ^ u64::from(a) ^ u64::from(b) << 32).wrapping_mul(MIXER);
            mixed ^ mixed >> 32
        });
        let bits = (hash >> 32) as u32;
        // Their number is a power of two.
        let last = self.0.len() - 1;
        let mut place = hash as usize & last;
        while let Some((other, end)) = self.0[place]
            && (other != bits || tokens[..end.get() as usize].last_chunk() != Some(run))
        {
            place = (place + 1) & last;
        }
        (place, bits)
    }
    fn get(&self, tokens: &[u32], run: &[u32; MATCH]) -> Option<End> {
        if self.0.is_empty() {
            return None;
        }
        self.0[self.place(tokens, run).0].map(|(_, end)| end)
    }
    /// Makes `end` the latest occurrence of `run`, or forgets the run. Returns the one that
    /// was the latest.
    fn set(&mut self, tokens: &[u32], run: &[u32; MATCH], end: Option<End>) -> Option<End> {
        let (place, bits) = self.place(tokens, run);
        let latest = end.map(|end| (bits, end));
        std::mem::replace(&mut self.0[place], latest).map(|(_, end)| end)
    }
}

impl Text {
    /// Makes `ids` the text, keeping what is known of the tokens it shares
    /// with the last one unless forgetting the others takes longer than
    /// reading the shared ones again.
    pub fn resume(&mut self, ids: &[u32]) {
        let mut shared = shared(&self.tokens, ids);
        if shared < self.tokens.len() - shared {
            *self = Self::default();
            shared = 0;
        }
        while self.tokens.len() > shared {
            self.pop();
        }
        if self.latest.is_crowded(ids.len()) {
            self.make_places(ids.len());
        }
        ids[shared..].iter().for_each(|&token| self.push(token));
    }
    fn make_places(&mut self, tokens: usize) {
        self.latest = Runs::for_tokens(tokens);
        for end in MATCH..=self.tokens.len() {
            self.note(end);
        }
    }
    /// Makes the run up to `end` the latest of its kind and returns the one before it.
    fn note(&mut self, end: usize) -> Option<End> {
        let run = self.tokens[..end].last_chunk()?;
        let end = u32::try_from(end).ok().and_then(End::new)?;
        self.latest.set(&self.tokens, run, Some(end))
    }

    pub fn push(&mut self, token: u32) {
        if self.latest.is_crowded(self.tokens.len() + 1) {
            self.make_places(self.tokens.len() + 1);
        }
        self.tokens.push(token);
        let earlier = self.note(self.tokens.len());
        self.earlier.push(earlier);
    }

    fn pop(&mut self) {
        if let Some(run) = self.tokens.last_chunk() {
            let earlier = self.earlier[self.tokens.len() - 1];
            self.latest.set(&self.tokens, run, earlier);
        }
        self.tokens.pop();
        self.earlier.pop();
    }

    /// The tokens that followed the text and `drafts` where their end occurred
    /// before, at most `EXTENSION`, or `LONG_EXTENSION` in a long copy: of the
    /// latest occurrences, the one that shares most tokens with them. Empty
    /// without an occurrence.
    pub fn after(&self, drafts: &[u32]) -> &[u32] {
        let text = self.tokens.len().min(SHARED.saturating_sub(drafts.len()));
        let end: Vec<u32> = self.tokens[self.tokens.len() - text..]
            .iter()
            .chain(&drafts[drafts.len().saturating_sub(SHARED)..])
            .copied()
            .collect();
        let Some(run) = end.last_chunk() else {
            return &[];
        };
        let shared = |occurrence: usize| {
            self.tokens[..occurrence]
                .iter()
                .rev()
                .zip(end.iter().rev())
                .take_while(|(a, b)| a == b)
                .count()
        };
        std::iter::successors(self.latest.get(&self.tokens, run), |end| {
            self.earlier[end.get() as usize - 1]
        })
        .map(|end| end.get() as usize)
        .filter(|&end| end < self.tokens.len())
        .take(OCCURRENCES)
        .map(|end| (shared(end), end))
        .max()
        .map_or(&[], |(shared, end)| {
            let most = if shared == SHARED {
                LONG_EXTENSION
            } else {
                EXTENSION
            };
            &self.tokens[end..self.tokens.len().min(end + most)]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::{
        collection::{SizeRange, vec},
        prelude::*,
    };

    fn text(ids: &[u32]) -> Text {
        let mut text = Text::default();
        text.resume(ids);
        text
    }

    #[test]
    fn a_copy_follows_the_occurrence_that_shares_most() {
        let run: Vec<u32> = (10..18).collect();
        let ids = [
            &[1, 2][..],
            &run,
            &[30, 31],
            &[3, 4],
            &run,
            &[40, 41],
            &[1, 2],
            &run,
        ]
        .concat();
        // Both earlier occurrences end in the run; the first also shares 1, 2.
        assert_eq!(
            text(&ids).after(&[]),
            [30, 31, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17, 40, 41, 1, 2]
        );
        // Among equals the latest is read.
        let ids = [
            &[5, 2][..],
            &run,
            &[30],
            &[6, 2],
            &run,
            &[40],
            &[7, 2],
            &run,
        ]
        .concat();
        assert_eq!(text(&ids).after(&[])[0], 40);
    }

    #[test]
    fn a_long_copy_reads_further() {
        let file: Vec<u32> = (100..300).collect();
        let after = |shared: usize| {
            let ids = [&file[..], &[1], &file[60 - shared..60]].concat();
            text(&ids).after(&file[60..64]).to_vec()
        };
        assert_eq!(after(59), file[64..80]);
        assert_eq!(after(60), file[64..112]);
    }

    #[test]
    fn drafts_count_as_text_but_are_never_copied() {
        let run: Vec<u32> = (10..18).collect();
        let ids = [&run[..], &[30, 31, 32], &run[..5]].concat();
        let text = text(&ids);
        assert_eq!(text.after(&[]), [0u32; 0]);
        assert_eq!(text.after(&run[5..]), [30, 31, 32, 10, 11, 12, 13, 14]);
        // The run the drafts complete occurs nowhere else.
        assert_eq!(text.after(&[15, 16, 99]), [0u32; 0]);
    }

    /// Texts over few tokens, so that runs recur.
    fn tokens(length: impl Into<SizeRange>) -> impl Strategy<Value = Vec<u32>> {
        vec(0..2u32, length)
    }

    proptest! {
        #[test]
        fn a_text_resumed_from_any_other_is_the_text_read_at_once(
            shared in tokens(0..200), a in tokens(0..200), b in tokens(0..200),
        ) {
            let next = [&shared[..], &b].concat();
            let before = [&shared[..], &a].concat();
            let mut resumed = text(&before);
            resumed.resume(&next);
            let read = text(&next);
            prop_assert_eq!(&resumed.tokens, &read.tokens);
            prop_assert_eq!(&resumed.earlier, &read.earlier);
            // Of runs that are in the text no more, too.
            for run in next.windows(MATCH).chain(before.windows(MATCH)) {
                let latest = |text: &Text| text.latest.get(&text.tokens, run.try_into().unwrap());
                prop_assert_eq!(latest(&resumed), latest(&read));
            }
        }

        #[test]
        fn a_copy_comes_from_the_best_of_the_latest_occurrences(
            // The second half can repeat the first.
            half in tokens(0..150), other in tokens(0..20), drafts in tokens(0..16),
        ) {
            let ids = [&half[..], &other, &half].concat();
            let whole = [&ids[..], &drafts].concat();
            let shared = |end: usize| {
                let pairs = ids[..end].iter().rev().zip(whole.iter().rev().take(SHARED));
                pairs.take_while(|(a, b)| a == b).count()
            };
            let occurrences = (0..ids.len()).rev().filter(|&end| shared(end) >= MATCH);
            let best = occurrences.take(OCCURRENCES).max_by_key(|&end| (shared(end), end));
            let expected = best.map_or(&[][..], |end| {
                let most = if shared(end) == SHARED { LONG_EXTENSION } else { EXTENSION };
                &ids[end..ids.len().min(end + most)]
            });
            let text = text(&ids);
            prop_assert_eq!(text.after(&drafts), expected);
        }
    }
}

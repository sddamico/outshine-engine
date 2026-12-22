//! DFlash2 keeps proposed tokens only while they match the target's own
//! draws. The first differing draw (or the bonus draw) becomes the next anchor.

use crate::sampling::Sampler;
use anyhow::{Result, ensure};
use std::time::Instant;

pub trait Target {
    fn verify(&mut self, tokens: &[u32], sampler: &mut Sampler) -> Result<Vec<u32>>;
    fn rollback(&mut self, accepted: usize) -> Result<()>;
}

pub trait Drafter<T> {
    fn propose(&mut self, target: &T, token: u32) -> Result<Vec<u32>>;
    fn observe(&mut self, target: &T, rows: usize) -> Result<()>;
}

impl Target for crate::model::Model {
    fn verify(&mut self, tokens: &[u32], sampler: &mut Sampler) -> Result<Vec<u32>> {
        self.verify_sampled(tokens, sampler)
    }
    fn rollback(&mut self, accepted: usize) -> Result<()> {
        crate::model::Model::rollback(self, accepted)
    }
}

impl Drafter<crate::model::Model> for crate::draft::Draft {
    fn propose(&mut self, target: &crate::model::Model, token: u32) -> Result<Vec<u32>> {
        crate::draft::Draft::propose(self, target, token)
    }
    fn observe(&mut self, target: &crate::model::Model, rows: usize) -> Result<()> {
        crate::draft::Draft::observe(self, target, rows)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Stats {
    pub verifies: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub draft_seconds: f64,
    pub verify_seconds: f64,
}
impl Stats {
    pub fn acceptance_rate(&self) -> f64 {
        self.accepted as f64 / self.drafted.max(1) as f64
    }
    /// Tokens emitted per target pass: accepted drafts plus the bonus token.
    pub fn tokens_per_verify(&self) -> f64 {
        (self.accepted + self.verifies) as f64 / self.verifies.max(1) as f64
    }
    pub fn add(&mut self, other: &Stats) {
        self.verifies += other.verifies;
        self.drafted += other.drafted;
        self.accepted += other.accepted;
        self.draft_seconds += other.draft_seconds;
        self.verify_seconds += other.verify_seconds;
    }
}

/// Drafts accepted: the leading run where each draft equals the target's
/// prediction for the row before it. `predicted[i]` is the target's
/// next token after input row `i`, whose row 0 is the anchor.
pub fn accepted(drafts: &[u32], predicted: &[u32]) -> usize {
    drafts
        .iter()
        .zip(predicted)
        .take_while(|(d, p)| d == p)
        .count()
}

pub struct Decoded {
    pub stats: Stats,
    pub tokens: usize,
    pub done: bool,
}

/// Emits `first` and every following target token through `feed` until it
/// reports the turn is done or `max_tokens` have been emitted. The target and
/// drafter must already hold the prompt, with the drafter observed up to the
/// target's position.
pub fn decode<T: Target, D: Drafter<T>>(
    target: &mut T,
    drafter: &mut D,
    first: u32,
    max_tokens: usize,
    sampler: &mut Sampler,
    cancelled: impl Fn() -> bool,
    mut feed: impl FnMut(u32) -> Result<bool>,
) -> Result<Decoded> {
    let mut stats = Stats::default();
    let mut anchor = first;
    let mut tokens = 0;
    loop {
        ensure!(!cancelled(), "client disconnected");
        tokens += 1;
        if feed(anchor)? {
            return Ok(Decoded {
                stats,
                tokens,
                done: true,
            });
        }
        if tokens == max_tokens {
            return Ok(Decoded {
                stats,
                tokens,
                done: false,
            });
        }
        let started = Instant::now();
        let mut drafts = drafter.propose(target, anchor)?;
        // The bonus token makes a fully accepted block emit one more than it drafted.
        drafts.truncate(max_tokens - tokens - 1);
        stats.draft_seconds += started.elapsed().as_secs_f64();

        let started = Instant::now();
        let rows = [&[anchor][..], &drafts].concat();
        let predicted = target.verify(&rows, sampler)?;
        let n = accepted(&drafts, &predicted);
        ensure!(
            n < predicted.len() && predicted.len() <= rows.len(),
            "missing or extra verification predictions"
        );
        target.rollback(n + 1)?;
        stats.verify_seconds += started.elapsed().as_secs_f64();
        drafter.observe(target, n + 1)?;
        stats.verifies += 1;
        stats.drafted += drafts.len();
        stats.accepted += n;

        for &token in &drafts[..n] {
            tokens += 1;
            if feed(token)? {
                return Ok(Decoded {
                    stats,
                    tokens,
                    done: true,
                });
            }
        }
        anchor = predicted[n];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GARBAGE: u32 = u32::MAX;
    const PROMPT: usize = 7;

    /// Greedy target whose continuation is `truth`: the token after the one at
    /// position `PROMPT + j` is `truth[j + 1]`, provided every token it has
    /// seen so far is on that path.
    struct FakeTarget {
        truth: Vec<u32>,
        kv: Vec<u32>,
        verify_start: usize,
        max_kv: usize,
    }
    impl FakeTarget {
        fn new(truth: Vec<u32>) -> Self {
            Self {
                truth,
                kv: vec![0; PROMPT],
                verify_start: PROMPT,
                max_kv: PROMPT,
            }
        }
        fn position(&self) -> usize {
            self.kv.len()
        }
        fn on_path(&self) -> bool {
            self.kv[PROMPT..]
                .iter()
                .zip(&self.truth)
                .all(|(a, b)| a == b)
        }
    }
    impl Target for FakeTarget {
        fn verify(&mut self, tokens: &[u32], _: &mut Sampler) -> Result<Vec<u32>> {
            self.verify_start = self.kv.len();
            let mut out = Vec::new();
            for &t in tokens {
                self.kv.push(t);
                let next = self.truth.get(self.kv.len() - PROMPT).copied();
                out.push(match next {
                    Some(n) if self.on_path() => n,
                    _ => GARBAGE,
                });
            }
            self.max_kv = self.max_kv.max(self.kv.len());
            Ok(out)
        }
        fn rollback(&mut self, accepted: usize) -> Result<()> {
            ensure!(accepted >= 1 && self.verify_start + accepted <= self.kv.len());
            self.kv.truncate(self.verify_start + accepted);
            Ok(())
        }
    }

    /// Proposes the true continuation, corrupted after `correct[call]` tokens.
    struct FakeDraft {
        correct: Vec<usize>,
        calls: usize,
        observed: Vec<(usize, usize)>,
        anchors: Vec<usize>,
    }
    impl FakeDraft {
        fn new(correct: Vec<usize>) -> Self {
            Self {
                correct,
                calls: 0,
                observed: vec![(0, PROMPT)],
                anchors: Vec::new(),
            }
        }
    }
    impl Drafter<FakeTarget> for FakeDraft {
        fn propose(&mut self, target: &FakeTarget, _token: u32) -> Result<Vec<u32>> {
            let j = target.position() - PROMPT;
            self.anchors.push(target.position());
            let good = self.correct.get(self.calls).copied().unwrap_or(15);
            self.calls += 1;
            Ok((0..15)
                .map(|i| match target.truth.get(j + 1 + i) {
                    Some(&t) if i < good => t,
                    _ => GARBAGE - 1,
                })
                .collect())
        }
        fn observe(&mut self, target: &FakeTarget, rows: usize) -> Result<()> {
            self.observed.push((target.position() - rows, rows));
            Ok(())
        }
    }

    fn run(
        truth: &[u32],
        correct: Vec<usize>,
        max_tokens: usize,
        stop_at: Option<u32>,
    ) -> (Vec<u32>, Decoded, Stats, FakeTarget, FakeDraft) {
        let mut target = FakeTarget::new(truth.to_vec());
        let mut draft = FakeDraft::new(correct);
        let mut emitted = Vec::new();
        let decoded = decode(
            &mut target,
            &mut draft,
            truth[0],
            max_tokens,
            &mut Sampler::new(0., 1., 1, 1),
            || false,
            |t| {
                emitted.push(t);
                Ok(Some(t) == stop_at)
            },
        )
        .unwrap();
        let stats = decoded.stats;
        (emitted, decoded, stats, target, draft)
    }

    fn truth() -> Vec<u32> {
        (100..200).collect()
    }

    #[test]
    fn accepted_counts_only_the_matching_prefix() {
        assert_eq!(accepted(&[5, 6, 7], &[5, 6, 7, 8]), 3);
        assert_eq!(accepted(&[5, 9, 7], &[5, 6, 7, 8]), 1);
        assert_eq!(accepted(&[9, 6, 7], &[5, 6, 7, 8]), 0);
        assert_eq!(accepted(&[], &[5]), 0);
    }

    #[test]
    fn output_matches_greedy_whatever_the_draft_gets_right() {
        let truth = truth();
        for correct in [vec![15; 10], vec![0; 60], vec![3, 0, 15, 7, 1, 0, 2, 15]] {
            let (emitted, decoded, _, _, _) = run(&truth, correct, 60, None);
            assert_eq!(emitted, truth[..60]);
            assert_eq!(decoded.tokens, 60);
            assert!(!decoded.done);
        }
    }

    #[test]
    fn stats_count_drafted_and_accepted_tokens() {
        let truth = truth();
        let (emitted, _, stats, _, _) = run(&truth, vec![15, 4, 0], 40, None);
        // Blocks accept 15, 4, 0, then 15; the fifth verify has no budget left
        // for drafts and only yields the final token.
        assert_eq!(emitted.len(), 40);
        assert_eq!(stats.verifies, 5);
        assert_eq!(stats.drafted, 60);
        assert_eq!(stats.accepted, 34);
        assert_eq!(stats.accepted + stats.verifies + 1, 40);
    }

    #[test]
    fn budget_caps_drafts_and_never_feeds_past_max_tokens() {
        let truth = truth();
        for max_tokens in [1, 2, 3, 16, 17, 18, 33] {
            let (emitted, decoded, stats, target, _) = run(&truth, vec![15; 10], max_tokens, None);
            assert_eq!(emitted, truth[..max_tokens]);
            assert_eq!(decoded.tokens, max_tokens);
            // Like plain decode, the last emitted token is never fed to the target.
            assert_eq!(target.max_kv, PROMPT + max_tokens - 1);
            assert_eq!(stats.accepted, stats.drafted);
        }
    }

    #[test]
    fn stop_inside_an_accepted_block_ends_the_turn_there() {
        let truth = truth();
        let (emitted, decoded, _, _, _) = run(&truth, vec![15; 10], 60, Some(truth[9]));
        assert_eq!(emitted, truth[..10]);
        assert!(decoded.done);
        assert_eq!(decoded.tokens, 10);
    }

    #[test]
    fn draft_observes_every_kept_row_once_in_order() {
        let truth = truth();
        let (_, _, _, target, draft) = run(&truth, vec![2, 15, 0, 5], 50, None);
        let mut next = 0;
        for &(start, rows) in &draft.observed {
            assert_eq!(start, next);
            next += rows;
        }
        assert_eq!(next, target.position());
        // Each proposal is anchored at the first position not yet in the KV cache.
        for (anchor, &(start, rows)) in draft.anchors.iter().zip(&draft.observed[..]) {
            assert_eq!(*anchor, start + rows);
        }
    }

    #[test]
    fn cancellation_stops_before_the_next_token() {
        let mut target = FakeTarget::new(truth());
        let mut draft = FakeDraft::new(vec![15]);
        let mut fed = 0;
        let result = decode(
            &mut target,
            &mut draft,
            100,
            50,
            &mut Sampler::new(0., 1., 1, 1),
            || true,
            |_| {
                fed += 1;
                Ok(false)
            },
        );
        assert!(result.is_err());
        assert_eq!(fed, 0);
    }
}

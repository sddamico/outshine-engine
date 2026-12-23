//! DFlash2 keeps drafted tokens only while they match the target's own
//! draws. The drafter proposes a tree of continuations of the anchor; the
//! target scores every row in one pass and its draws pick the path. The first
//! draw the tree did not draft becomes the next anchor.
//!
//! Where the likeliest drafts are one chain as long as the drafter's block, and
//! the text and that chain repeat earlier text of the request, the tokens that
//! followed there are drafted after it in place of the other drafts.

use crate::{copy::Text, sampling::Sampler};
use anyhow::{Result, ensure};
use std::time::Instant;

/// Rows the drafter fills in at a time, the anchor's included. No draft is deeper.
pub const BLOCK: usize = 16;

/// Drafted continuations of an anchor, in verification order: row 0 is the
/// anchor and every later row follows its parent, which precedes it.
#[derive(Clone, Debug, PartialEq)]
pub struct Tree {
    tokens: Vec<u32>,
    parents: Vec<usize>,
}

/// The rows the target's draws passed through, anchor first, and the draw
/// that left the tree.
#[derive(Debug, PartialEq)]
pub struct Walk {
    pub path: Vec<usize>,
    pub next: u32,
}

impl Tree {
    pub fn new(anchor: u32) -> Self {
        Self {
            tokens: vec![anchor],
            parents: vec![0],
        }
    }
    pub fn chain(anchor: u32, drafts: &[u32]) -> Self {
        let mut tree = Self::new(anchor);
        tree.extend(drafts);
        tree
    }
    /// Adds a draft after row `parent` and returns its row.
    pub fn push(&mut self, parent: usize, token: u32) -> usize {
        assert!(parent < self.rows(), "a draft follows an earlier row");
        self.tokens.push(token);
        self.parents.push(parent);
        self.rows() - 1
    }
    pub fn rows(&self) -> usize {
        self.tokens.len()
    }
    pub fn drafts(&self) -> usize {
        self.rows() - 1
    }
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    /// Parent of each row; the anchor is its own.
    pub fn parents(&self) -> &[usize] {
        &self.parents
    }
    pub fn is_chain(&self) -> bool {
        self.parents.iter().skip(1).zip(0..).all(|(&p, i)| p == i)
    }
    /// Whether the first `BLOCK` rows are one chain.
    fn starts_with_a_block(&self) -> bool {
        self.rows() >= BLOCK && (1..BLOCK).all(|row| self.parents[row] == row - 1)
    }
    fn truncate(&mut self, rows: usize) {
        self.tokens.truncate(rows);
        self.parents.truncate(rows);
    }
    /// Adds `drafts` as a chain after the last row.
    pub fn extend(&mut self, drafts: &[u32]) {
        for &token in drafts {
            self.push(self.rows() - 1, token);
        }
    }
    /// Drafts between the anchor and each row, the row included.
    pub fn depths(&self) -> Vec<usize> {
        let mut depths = vec![0; self.rows()];
        for row in 1..self.rows() {
            depths[row] = depths[self.parents[row]] + 1;
        }
        depths
    }
    /// Drops drafts more than `depth` tokens after the anchor.
    pub fn limit_depth(&mut self, depth: usize) {
        let depths = self.depths();
        if depths.iter().all(|&d| d <= depth) {
            return;
        }
        let mut rows = vec![0; self.rows()];
        let mut kept = Self::new(self.tokens[0]);
        for row in 1..self.rows() {
            if depths[row] <= depth {
                rows[row] = kept.push(rows[self.parents[row]], self.tokens[row]);
            }
        }
        *self = kept;
    }
    /// Follows `next`, the target's token after a row, from the anchor through
    /// the drafts that match it.
    pub fn walk(&self, mut next: impl FnMut(usize) -> Result<u32>) -> Result<Walk> {
        let mut path = vec![0];
        loop {
            let row = *path.last().unwrap();
            let token = next(row)?;
            let child =
                (row + 1..self.rows()).find(|&r| self.parents[r] == row && self.tokens[r] == token);
            match child {
                Some(child) => path.push(child),
                None => return Ok(Walk { path, next: token }),
            }
        }
    }
}

pub trait Target {
    /// Scores every row of the tree in one pass and walks it by the target's
    /// own draws.
    fn verify(&mut self, tree: &Tree, sampler: &mut Sampler) -> Result<Walk>;
    /// Keeps the walked rows of the last verify, in order, as the sequence.
    fn keep(&mut self, path: &[usize]) -> Result<()>;
}

pub trait Drafter<T> {
    /// Drafts continuations of `token` for the draws that `sampler` makes next,
    /// the likeliest first.
    fn propose(&mut self, target: &T, token: u32, sampler: &Sampler) -> Result<Tree>;
    fn observe(&mut self, target: &T, rows: usize) -> Result<()>;
}

impl Target for crate::model::Model {
    fn verify(&mut self, tree: &Tree, sampler: &mut Sampler) -> Result<Walk> {
        self.verify_sampled(tree, sampler)
    }
    fn keep(&mut self, path: &[usize]) -> Result<()> {
        crate::model::Model::keep(self, path)
    }
}

impl Drafter<crate::model::Model> for crate::draft::Draft {
    fn propose(
        &mut self,
        target: &crate::model::Model,
        token: u32,
        sampler: &Sampler,
    ) -> Result<Tree> {
        crate::draft::Draft::propose(self, target, token, sampler)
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
    /// Drafts copied from the text, among `drafted`, and those of them accepted.
    pub copied: usize,
    pub copies_accepted: usize,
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
        self.copied += other.copied;
        self.copies_accepted += other.copies_accepted;
        self.draft_seconds += other.draft_seconds;
        self.verify_seconds += other.verify_seconds;
    }
}

pub struct Decoded {
    pub stats: Stats,
    pub tokens: usize,
    pub done: bool,
}

/// Emits `first` and every following target token through `feed` until it
/// reports the turn is done or `max_tokens` have been emitted. The target and
/// drafter must already hold the prompt, with the drafter observed up to the
/// target's position, and `text` its tokens; the emitted ones join it. The
/// target's context must have room for `max_tokens`, as a copy fits only them.
#[allow(clippy::too_many_arguments)]
pub fn decode<T: Target, D: Drafter<T>>(
    target: &mut T,
    drafter: &mut D,
    text: &mut Text,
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
        text.push(anchor);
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
        let mut tree = drafter.propose(target, anchor, sampler)?;
        let mut drafted = tree.drafts();
        if tree.starts_with_a_block() {
            let copy = text.after(&tree.tokens()[1..BLOCK]);
            if !copy.is_empty() {
                drafted = BLOCK - 1;
                tree.truncate(BLOCK);
                tree.extend(copy);
            }
        }
        // The draw after the last kept draft is emitted too.
        tree.limit_depth(max_tokens - tokens - 1);
        stats.draft_seconds += started.elapsed().as_secs_f64();

        let started = Instant::now();
        let walk = target.verify(&tree, sampler)?;
        target.keep(&walk.path)?;
        stats.verify_seconds += started.elapsed().as_secs_f64();
        drafter.observe(target, walk.path.len())?;
        stats.verifies += 1;
        stats.drafted += tree.drafts();
        stats.accepted += walk.path.len() - 1;
        stats.copied += tree.drafts().saturating_sub(drafted);
        stats.copies_accepted += (walk.path.len() - 1).saturating_sub(drafted);

        for &row in &walk.path[1..] {
            tokens += 1;
            text.push(tree.tokens()[row]);
            if feed(tree.tokens()[row])? {
                return Ok(Decoded {
                    stats,
                    tokens,
                    done: true,
                });
            }
        }
        anchor = walk.next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GARBAGE: u32 = u32::MAX;
    const PROMPT: usize = 7;

    /// Greedy target whose continuation is `truth`: after a sequence that is
    /// a prefix of `truth` it predicts the token that follows.
    struct FakeTarget {
        truth: Vec<u32>,
        kv: Vec<u32>,
        /// Tokens from the anchor to each row of the last verify.
        verified: Vec<Vec<u32>>,
        deepest: usize,
    }
    impl FakeTarget {
        fn new(truth: Vec<u32>) -> Self {
            Self {
                truth,
                kv: vec![0; PROMPT],
                verified: Vec::new(),
                deepest: PROMPT,
            }
        }
        fn position(&self) -> usize {
            self.kv.len()
        }
    }
    impl Target for FakeTarget {
        fn verify(&mut self, tree: &Tree, _: &mut Sampler) -> Result<Walk> {
            self.verified.clear();
            for row in 0..tree.rows() {
                let mut tokens = match row {
                    0 => Vec::new(),
                    _ => self.verified[tree.parents()[row]].clone(),
                };
                tokens.push(tree.tokens()[row]);
                self.deepest = self.deepest.max(self.kv.len() + tokens.len());
                self.verified.push(tokens);
            }
            tree.walk(|row| {
                let seen = [&self.kv[PROMPT..], &self.verified[row][..]].concat();
                Ok(match self.truth.get(seen.len()) {
                    Some(&next) if self.truth.starts_with(&seen) => next,
                    _ => GARBAGE,
                })
            })
        }
        fn keep(&mut self, path: &[usize]) -> Result<()> {
            let last = *path.last().unwrap();
            ensure!(self.verified[last].len() == path.len(), "not a path");
            self.kv.extend(&self.verified[last]);
            Ok(())
        }
    }

    /// Proposes the true continuation, corrupted after `correct[call]` tokens.
    /// With `decoys`, a wrong draft precedes every true one. `spare` wrong drafts
    /// follow the chain of the others.
    struct FakeDraft {
        correct: Vec<usize>,
        decoys: bool,
        spare: usize,
        calls: usize,
        observed: Vec<(usize, usize)>,
        anchors: Vec<usize>,
    }
    impl FakeDraft {
        fn new(correct: Vec<usize>, decoys: bool) -> Self {
            Self {
                correct,
                decoys,
                spare: 0,
                calls: 0,
                observed: vec![(0, PROMPT)],
                anchors: Vec::new(),
            }
        }
    }
    impl Drafter<FakeTarget> for FakeDraft {
        fn propose(&mut self, target: &FakeTarget, token: u32, _: &Sampler) -> Result<Tree> {
            let j = target.position() - PROMPT;
            self.anchors.push(target.position());
            let good = self.correct.get(self.calls).copied().unwrap_or(15);
            self.calls += 1;
            let mut tree = Tree::new(token);
            let mut row = 0;
            for i in 0..if self.decoys { 7 } else { 15 } {
                if self.decoys {
                    tree.push(row, GARBAGE - 2);
                }
                row = tree.push(
                    row,
                    match target.truth.get(j + 1 + i) {
                        Some(&t) if i < good => t,
                        _ => GARBAGE - 1,
                    },
                );
            }
            for _ in 0..self.spare {
                tree.push(0, GARBAGE - 2);
            }
            Ok(tree)
        }
        fn observe(&mut self, target: &FakeTarget, rows: usize) -> Result<()> {
            self.observed.push((target.position() - rows, rows));
            Ok(())
        }
    }

    fn run(
        truth: &[u32],
        draft: FakeDraft,
        max_tokens: usize,
        stop_at: Option<u32>,
    ) -> (Vec<u32>, Decoded, FakeTarget, FakeDraft) {
        run_after(&[], truth, draft, max_tokens, stop_at)
    }

    /// Decodes `truth` as the reply to a request whose text is `prompt`.
    fn run_after(
        prompt: &[u32],
        truth: &[u32],
        draft: FakeDraft,
        max_tokens: usize,
        stop_at: Option<u32>,
    ) -> (Vec<u32>, Decoded, FakeTarget, FakeDraft) {
        let mut target = FakeTarget::new(truth.to_vec());
        let mut draft = draft;
        let mut text = Text::default();
        text.resume(prompt);
        let mut emitted = Vec::new();
        let decoded = decode(
            &mut target,
            &mut draft,
            &mut text,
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
        (emitted, decoded, target, draft)
    }

    fn truth() -> Vec<u32> {
        (100..200).collect()
    }

    #[test]
    fn walk_takes_the_drafted_branch_the_target_draws() {
        let mut tree = Tree::new(1);
        let a = tree.push(0, 10);
        let b = tree.push(0, 20);
        tree.push(a, 11);
        let c = tree.push(b, 21);
        let next = [20, 0, 21, 0, 22];
        let walk = tree.walk(|row| Ok(next[row])).unwrap();
        assert_eq!(walk.path, [0, b, c]);
        assert_eq!(walk.next, 22);
        // A draw matching a draft under another parent leaves the tree.
        let walk = tree.walk(|_| Ok(21)).unwrap();
        assert_eq!((walk.path, walk.next), (vec![0], 21));
    }

    #[test]
    fn limit_depth_drops_deeper_drafts_and_keeps_their_siblings() {
        let mut tree = Tree::new(1);
        let a = tree.push(0, 10);
        let deep = tree.push(a, 11);
        tree.push(deep, 12);
        tree.push(0, 20);
        tree.limit_depth(2);
        assert_eq!(tree.tokens(), [1, 10, 11, 20]);
        assert_eq!(tree.parents(), [0, 0, 1, 0]);
    }

    #[test]
    fn output_matches_the_target_whatever_the_draft_gets_right() {
        let truth = truth();
        for decoys in [false, true] {
            for correct in [vec![15; 10], vec![0; 60], vec![3, 0, 15, 7, 1, 0, 2, 15]] {
                let draft = FakeDraft::new(correct, decoys);
                let (emitted, decoded, _, _) = run(&truth, draft, 60, None);
                assert_eq!(emitted, truth[..60]);
                assert_eq!(decoded.tokens, 60);
                assert!(!decoded.done);
            }
        }
    }

    #[test]
    fn a_copy_goes_on_from_a_chain_and_only_from_a_chain() {
        let truth = truth();
        let chains = || FakeDraft::new(vec![15; 10], false);
        // The reply repeats the prompt's first 40 tokens: the first round
        // drafts 15 and copies 16, and no later chain ends in the prompt.
        let (emitted, decoded, _, _) = run_after(&truth[..40], &truth, chains(), 60, None);
        assert_eq!(emitted, truth[..60]);
        let stats = decoded.stats;
        assert_eq!(
            (stats.verifies, stats.copied, stats.copies_accepted),
            (3, 16, 16)
        );
        // A copy that leaves the reply after 8 tokens keeps those.
        let prompt = [&truth[..24], &[7; 30]].concat();
        let (emitted, decoded, _, _) = run_after(&prompt, &truth, chains(), 60, None);
        assert_eq!(emitted, truth[..60]);
        assert_eq!(
            (decoded.stats.copied, decoded.stats.copies_accepted),
            (16, 8)
        );
        let trees = FakeDraft::new(vec![15; 10], true);
        let (_, decoded, _, _) = run_after(&truth, &truth, trees, 60, None);
        assert_eq!(decoded.stats.copied, 0);
        // The copy takes the place of drafts beside the chain, which stay
        // without one.
        for (prompt, drafted, copied) in [(&truth[..], 31, 16), (&[], 46, 0)] {
            let mut spare = chains();
            spare.spare = 8;
            let (_, decoded, _, _) = run_after(prompt, &truth, spare, 33, None);
            assert_eq!(
                (decoded.stats.drafted, decoded.stats.copied),
                (drafted, copied)
            );
        }
    }

    #[test]
    fn stats_count_drafted_and_accepted_tokens() {
        let truth = truth();
        let draft = FakeDraft::new(vec![15, 4, 0], false);
        let (emitted, decoded, _, _) = run(&truth, draft, 40, None);
        let stats = decoded.stats;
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
        // After a prompt that holds the reply, every chain goes on with a copy.
        for (decoys, prompt) in [(false, &[][..]), (true, &[]), (false, &truth)] {
            for max_tokens in [1, 2, 3, 16, 17, 18, 24, 32, 33, 34] {
                let draft = FakeDraft::new(vec![15; 10], decoys);
                let (emitted, decoded, target, _) =
                    run_after(prompt, &truth, draft, max_tokens, None);
                assert_eq!(emitted, truth[..max_tokens]);
                assert_eq!(decoded.tokens, max_tokens);
                // Like plain decode, the last emitted token is never fed to the target.
                assert_eq!(target.deepest, PROMPT + max_tokens - 1);
            }
        }
    }

    #[test]
    fn stop_inside_an_accepted_block_ends_the_turn_there() {
        let truth = truth();
        // The 10th token is drafted, the 25th copied from the prompt.
        for (prompt, stop) in [(&[][..], 9), (&truth, 24)] {
            let draft = FakeDraft::new(vec![15; 10], false);
            let (emitted, decoded, _, _) = run_after(prompt, &truth, draft, 60, Some(truth[stop]));
            assert_eq!(emitted, truth[..=stop]);
            assert!(decoded.done);
            assert_eq!(decoded.tokens, stop + 1);
        }
    }

    #[test]
    fn draft_observes_every_kept_row_once_in_order() {
        let truth = truth();
        let trees = FakeDraft::new(vec![2, 15, 0, 5], true);
        let (_, _, target, draft) = run(&truth, trees, 50, None);
        observes_in_order(&target, &draft);
        // Chains whose copies the target follows for 16 tokens and for 8.
        let prompt = [&truth[..32], &[7; 30], &truth[32..56]].concat();
        let chains = FakeDraft::new(vec![15; 10], false);
        let (_, _, target, draft) = run_after(&prompt, &truth, chains, 80, None);
        assert_eq!(draft.observed[1..3], [(PROMPT, 32), (PROMPT + 32, 24)]);
        observes_in_order(&target, &draft);
    }

    fn observes_in_order(target: &FakeTarget, draft: &FakeDraft) {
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
        let mut draft = FakeDraft::new(vec![15], false);
        let mut fed = 0;
        let result = decode(
            &mut target,
            &mut draft,
            &mut Text::default(),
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

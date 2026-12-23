//! `DFlash2` keeps drafted tokens only while they match the target's own
//! draws. The drafter proposes a tree of continuations of the anchor; the
//! target scores every row in one pass and its draws pick the path. The first
//! draw the tree did not draft becomes the next anchor.
//!
//! Where the likeliest drafts are one chain as long as the drafter's block, and
//! the text and that chain repeat earlier text of the request, the tokens that
//! followed there are drafted after it in place of the other drafts.

use crate::{
    copy::{LONG_EXTENSION, Text},
    draft::{self, Anchor, Draft},
    model::{Draws, Model, Sequence, VERIFY_ROWS},
    sampling::Sampler,
};
use anyhow::Result;
use std::time::Instant;

/// Rows the drafter fills in at a time, the anchor's included. No draft is deeper.
pub const BLOCK: usize = 16;
/// Rows of a block with the longest copy.
const LONGEST: usize = BLOCK + LONG_EXTENSION;

/// Drafted continuations of an anchor, in verification order: row 0 is the
/// anchor and every later row follows its parent, which precedes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tree {
    tokens: Vec<u32>,
    parents: Vec<usize>,
}

/// The rows the target's draws passed through, anchor first, and the draw
/// that left the tree.
#[derive(Debug, PartialEq, Eq)]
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
    pub const fn rows(&self) -> usize {
        self.tokens.len()
    }
    pub const fn drafts(&self) -> usize {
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
        let mut row = 0;
        loop {
            let token = next(row)?;
            let child =
                (row + 1..self.rows()).find(|&r| self.parents[r] == row && self.tokens[r] == token);
            match child {
                Some(child) => {
                    path.push(child);
                    row = child;
                }
                None => return Ok(Walk { path, next: token }),
            }
        }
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
    pub fn add(&mut self, other: &Self) {
        self.verifies += other.verifies;
        self.drafted += other.drafted;
        self.accepted += other.accepted;
        self.copied += other.copied;
        self.copies_accepted += other.copies_accepted;
        self.draft_seconds += other.draft_seconds;
        self.verify_seconds += other.verify_seconds;
    }
}

/// Why a reply takes no more tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    Done,
    Budget,
}

/// The tokens of a reply in the making.
pub struct Reply {
    /// The request with the tokens emitted so far.
    text: Text,
    anchor: u32,
    pub tokens: usize,
    max_tokens: usize,
    pub stats: Stats,
}
impl Reply {
    /// Starts after the prompt that `text` holds. `emit` takes the first token.
    pub fn new(text: Text, max_tokens: usize) -> Self {
        Self {
            text,
            anchor: 0,
            tokens: 0,
            max_tokens,
            stats: Stats::default(),
        }
    }
    pub const fn anchor(&self) -> u32 {
        self.anchor
    }
    pub fn into_text(self) -> Text {
        self.text
    }
    pub const fn remaining(&self) -> usize {
        self.max_tokens - self.tokens
    }
    /// Passes `token` on to `feed`, which reports whether the turn is done. It
    /// becomes the anchor.
    pub fn emit(
        &mut self,
        token: u32,
        feed: &mut impl FnMut(u32) -> Result<bool>,
    ) -> Result<Option<End>> {
        self.tokens += 1;
        self.text.push(token);
        self.anchor = token;
        Ok(if feed(token)? {
            Some(End::Done)
        } else if self.remaining() == 0 {
            Some(End::Budget)
        } else {
            None
        })
    }
    /// Makes the drafter's tree the one to verify in at most `rows` rows.
    pub fn complete(&self, mut tree: Tree, rows: usize) -> Round {
        let mut drafted = tree.drafts();
        if tree.starts_with_a_block() {
            let copy = self.text.after(&tree.tokens()[1..BLOCK]);
            let copy = &copy[..copy.len().min(rows.saturating_sub(BLOCK))];
            if !copy.is_empty() {
                drafted = BLOCK - 1;
                tree.truncate(BLOCK);
                tree.extend(copy);
            }
        }
        // The draw after the last kept draft is emitted too.
        tree.limit_depth(self.remaining() - 1);
        Round { tree, drafted }
    }
    /// Emits what the target drew in `round`.
    pub fn advance(
        &mut self,
        round: &Round,
        walk: &Walk,
        mut feed: impl FnMut(u32) -> Result<bool>,
    ) -> Result<Option<End>> {
        let (drafts, accepted) = (round.tree.drafts(), walk.path.len() - 1);
        self.stats.verifies += 1;
        self.stats.drafted += drafts;
        self.stats.accepted += accepted;
        self.stats.copied += drafts.saturating_sub(round.drafted);
        self.stats.copies_accepted += accepted.saturating_sub(round.drafted);
        let drafted = walk.path[1..].iter().map(|&row| round.tree.tokens()[row]);
        for token in drafted.chain([walk.next]) {
            let end = self.emit(token, &mut feed)?;
            if end.is_some() {
                return Ok(end);
            }
        }
        Ok(None)
    }
}

/// The drafts of a reply that one pass verifies.
pub struct Round {
    pub tree: Tree,
    /// Those of the drafter. A copy follows them.
    drafted: usize,
}

/// A conversation whose reply is being decoded.
pub struct Lane<'a> {
    pub sequence: &'a mut Sequence,
    pub context: &'a mut draft::Context,
    pub reply: &'a mut Reply,
    pub sampler: &'a mut Sampler,
}

/// Drafts for every lane and has the target verify all in one pass. The sequences
/// and the drafter's contexts then hold the walked rows, which `Reply::advance`
/// has yet to emit. The context limit must leave room for every reply's budget, as
/// drafts are only cut to that.
pub fn round(
    model: &mut Model,
    drafter: &Draft,
    lanes: &mut [Lane<'_>],
) -> Result<Vec<(Round, Walk)>> {
    let started = Instant::now();
    let rows = LONGEST.min(VERIFY_ROWS / lanes.len());
    let anchors: Vec<_> = lanes
        .iter()
        .map(|l| Anchor {
            context: l.context,
            position: l.sequence.position,
            token: l.reply.anchor,
            sampler: l.sampler,
        })
        .collect();
    let trees = drafter.propose(model, &anchors)?;
    let completed = lanes.iter().zip(trees);
    let rounds: Vec<_> = completed.map(|(l, t)| l.reply.complete(t, rows)).collect();
    let drafted = Instant::now();
    let mut parts: Vec<_> = lanes
        .iter_mut()
        .zip(&rounds)
        .map(|(l, round)| Draws {
            sequence: l.sequence,
            tree: &round.tree,
            sampler: l.sampler,
        })
        .collect();
    let walks = model.verify_sampled(&mut parts)?;
    for (part, (l, walk)) in lanes.iter_mut().zip(&walks).enumerate() {
        let first_row = model.keep(l.sequence, part, &walk.path)?;
        let (position, kept) = (l.sequence.position, walk.path.len());
        drafter.observe(l.context, model, position, first_row, kept)?;
        l.reply.stats.draft_seconds += (drafted - started).as_secs_f64();
        l.reply.stats.verify_seconds += drafted.elapsed().as_secs_f64();
    }
    Ok(rounds.into_iter().zip(walks).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::ensure;
    use proptest::{collection::vec, option, prelude::*, sample::Index};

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
    impl FakeTarget {
        fn verify(&mut self, tree: &Tree) -> Result<Walk> {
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
    impl FakeDraft {
        fn propose(&mut self, target: &FakeTarget, token: u32) -> Tree {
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
            tree
        }
    }

    fn run(
        truth: &[u32],
        draft: FakeDraft,
        max_tokens: usize,
        stop_at: Option<u32>,
    ) -> (Vec<u32>, (Reply, End), FakeTarget, FakeDraft) {
        run_after(&[], truth, draft, max_tokens, stop_at)
    }

    /// Decodes `truth` as the reply to a request whose text is `prompt`.
    fn run_after(
        prompt: &[u32],
        truth: &[u32],
        draft: FakeDraft,
        max_tokens: usize,
        stop_at: Option<u32>,
    ) -> (Vec<u32>, (Reply, End), FakeTarget, FakeDraft) {
        let mut target = FakeTarget::new(truth.to_vec());
        let mut draft = draft;
        let mut text = Text::default();
        text.resume(prompt);
        let mut emitted = Vec::new();
        let mut feed = |t| {
            emitted.push(t);
            Ok(Some(t) == stop_at)
        };
        let mut reply = Reply::new(text, max_tokens);
        let mut end = reply.emit(truth[0], &mut feed).unwrap();
        while end.is_none() {
            let tree = draft.propose(&target, reply.anchor);
            let round = reply.complete(tree, LONGEST);
            let walk = target.verify(&round.tree).unwrap();
            target.keep(&walk.path).unwrap();
            let kept = walk.path.len();
            draft.observed.push((target.position() - kept, kept));
            end = reply.advance(&round, &walk, &mut feed).unwrap();
        }
        let decoded = (reply, end.unwrap());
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

    proptest! {
        /// Few tokens, so that the text repeats and copies go on into other places.
        #[test]
        fn a_reply_is_what_the_target_alone_would_write(
            prompt in vec(0..3u32, 0..80),
            truth in vec(0..3u32, 150),
            correct in vec(0..=15usize, 0..40),
            decoys in any::<bool>(),
            spare in 0..3usize,
            max_tokens in 1..100usize,
            stop in option::of(0..4u32),
        ) {
            let mut draft = FakeDraft::new(correct, decoys);
            draft.spare = spare;
            let (emitted, (reply, end), target, draft) =
                run_after(&prompt, &truth, draft, max_tokens, stop);
            let stopped = truth[..max_tokens].iter().position(|&t| Some(t) == stop);
            let length = stopped.map_or(max_tokens, |at| at + 1);
            prop_assert_eq!(&emitted, &truth[..length]);
            prop_assert_eq!(reply.tokens, length);
            prop_assert_eq!(end, if stopped.is_some() { End::Done } else { End::Budget });
            // Like plain decode, never feeds the target the last token of the budget.
            prop_assert!(target.deepest < PROMPT + max_tokens);
            let stats = reply.stats;
            prop_assert!(stats.accepted <= stats.drafted && stats.copies_accepted <= stats.copied);
            observes_in_order(&target, &draft);
        }

        #[test]
        fn a_tree_cut_to_a_depth_keeps_the_paths_up_to_there(
            parents in vec(any::<Index>(), 0..40), depth in 0..8usize,
        ) {
            let mut tree = Tree::new(0);
            for (token, parent) in (1..).zip(parents) {
                tree.push(parent.index(tree.rows()), token);
            }
            // Each token occurs once and so names its row.
            let parent_tokens = |tree: &Tree| -> Vec<(u32, u32)> {
                let parents = tree.parents().iter().map(|&p| tree.tokens()[p]);
                tree.tokens().iter().copied().zip(parents).collect()
            };
            let depths = tree.depths();
            let mut expected = parent_tokens(&tree);
            expected.retain(|&(token, _)| depths[token as usize] <= depth);
            tree.limit_depth(depth);
            prop_assert_eq!(parent_tokens(&tree), expected);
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
        let stats = decoded.0.stats;
        assert_eq!(
            (stats.verifies, stats.copied, stats.copies_accepted),
            (3, 16, 16)
        );
        // A copy that leaves the reply after 8 tokens keeps those.
        let prompt = [&truth[..24], &[7; 30]].concat();
        let (emitted, decoded, _, _) = run_after(&prompt, &truth, chains(), 60, None);
        assert_eq!(emitted, truth[..60]);
        assert_eq!(
            (decoded.0.stats.copied, decoded.0.stats.copies_accepted),
            (16, 8)
        );
        let trees = FakeDraft::new(vec![15; 10], true);
        let (_, decoded, _, _) = run_after(&truth, &truth, trees, 60, None);
        assert_eq!(decoded.0.stats.copied, 0);
        // The copy takes the place of drafts beside the chain, which stay
        // without one.
        for (prompt, drafted, copied) in [(&truth[..], 31, 16), (&[], 46, 0)] {
            let mut spare = chains();
            spare.spare = 8;
            let (_, decoded, _, _) = run_after(prompt, &truth, spare, 33, None);
            assert_eq!(
                (decoded.0.stats.drafted, decoded.0.stats.copied),
                (drafted, copied)
            );
        }
    }

    #[test]
    fn stats_count_drafted_and_accepted_tokens() {
        let truth = truth();
        let draft = FakeDraft::new(vec![15, 4, 0], false);
        let (emitted, decoded, _, _) = run(&truth, draft, 40, None);
        let stats = decoded.0.stats;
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
                assert_eq!(decoded.0.tokens, max_tokens);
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
            assert_eq!((decoded.0.tokens, decoded.1), (stop + 1, End::Done));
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
}

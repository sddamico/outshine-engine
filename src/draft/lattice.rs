//! The draft tree grown over a `DFlash2` block's candidate lattice.

use crate::speculative::Tree;
use std::{cell::OnceCell, cmp::Ordering, collections::BinaryHeap};

/// How sharply lattice scores are read as the probabilities of a step's
/// candidates, and how much of the noise of the target's draw for that step
/// counts with them. Fitted to the drafts accepted in recorded coding sessions.
const SHARPNESS: f32 = 0.7;
const COUPLING: f32 = 0.5;

/// One drafted block. Step `s` proposes `top_k` candidates for the token `s`
/// places after the anchor's successor. A candidate's logit is its head score
/// and what the selector adds after the candidate before it,
/// `transitions[s][previous][candidate]`. Before step 0 there is only the anchor,
/// as candidate 0.
pub struct Lattice<'a> {
    pub candidates: &'a [u32],
    pub unary: &'a [f32],
    pub transitions: &'a [f32],
    pub top_k: usize,
}

/// A draft that may still join the tree, ordered by the probability of its
/// path and then by when it was offered.
struct Offer {
    probability: f32,
    order: usize,
    parent: usize,
    step: usize,
    candidate: usize,
}
impl Ord for Offer {
    fn cmp(&self, other: &Self) -> Ordering {
        self.probability
            .total_cmp(&other.probability)
            .then(other.order.cmp(&self.order))
    }
}
impl PartialOrd for Offer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl PartialEq for Offer {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}
impl Eq for Offer {}

impl Lattice<'_> {
    const fn steps(&self) -> usize {
        self.candidates.len() / self.top_k
    }

    /// What the logits of `step`'s candidates share after any predecessor, scaled
    /// for `follow`; `noise` is what the target's draw for it adds to a token's logit.
    fn own(&self, step: usize, noise: impl Fn(usize, u32) -> f32) -> Vec<f32> {
        let range = step * self.top_k..(step + 1) * self.top_k;
        self.candidates[range.clone()]
            .iter()
            .zip(&self.unary[range])
            .map(|(&token, unary)| SHARPNESS * unary + COUPLING * noise(step, token))
            .collect()
    }

    /// Probabilities that the target's draw for `step` takes each of its
    /// candidates after candidate `previous` of the step before.
    fn follow(&self, own: &[f32], step: usize, previous: usize) -> Vec<f32> {
        let transitions = &self.transitions[(step * self.top_k + previous) * self.top_k..];
        let scores: Vec<f32> = own
            .iter()
            .zip(transitions)
            .map(|(own, transition)| own + SHARPNESS * transition)
            .collect();
        let top = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
        let sum: f32 = weights.iter().sum();
        weights.iter().map(|w| w / sum).collect()
    }

    /// The tree of at most `rows` rows whose drafts have the likeliest paths
    /// from `anchor`. A draft's path is likelier than those of its
    /// descendants, so the likeliest draft still open always joins next.
    /// `noise(step, token)` is what the target's draw for `step` adds to the
    /// logit of `token`.
    pub fn grow(&self, anchor: u32, rows: usize, noise: impl Fn(usize, u32) -> f32) -> Tree {
        let mut tree = Tree::new(anchor);
        let mut open = BinaryHeap::new();
        let mut order = 0;
        let own: Vec<OnceCell<Vec<f32>>> = (0..self.steps()).map(|_| OnceCell::new()).collect();
        let mut offer = |open: &mut BinaryHeap<Offer>, parent, step: usize, previous, path: f32| {
            if step == self.steps() {
                return;
            }
            let own = own[step].get_or_init(|| self.own(step, &noise));
            for (candidate, probability) in self.follow(own, step, previous).into_iter().enumerate()
            {
                open.push(Offer {
                    probability: path * probability,
                    order,
                    parent,
                    step,
                    candidate,
                });
                order += 1;
            }
        };
        offer(&mut open, 0, 0, 0, 1.);
        while tree.rows() < rows
            && let Some(draft) = open.pop()
        {
            let token = self.candidates[draft.step * self.top_k + draft.candidate];
            let row = tree.push(draft.parent, token);
            offer(
                &mut open,
                row,
                draft.step + 1,
                draft.candidate,
                draft.probability,
            );
        }
        tree
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::{collection::vec, prelude::*};

    const QUIET: fn(usize, u32) -> f32 = |_, _| 0.;

    /// Every path through the lattice with its probability.
    fn paths(
        l: &Lattice<'_>,
        step: usize,
        previous: usize,
        path: &[u32],
        p: f32,
    ) -> Vec<(Vec<u32>, f32)> {
        if step == l.steps() {
            return Vec::new();
        }
        let mut all = Vec::new();
        for (c, q) in l
            .follow(&l.own(step, QUIET), step, previous)
            .into_iter()
            .enumerate()
        {
            let token = l.candidates[step * l.top_k + c];
            let path = [path, &[token]].concat();
            all.extend(paths(l, step + 1, c, &path, p * q));
            all.push((path, p * q));
        }
        all
    }

    /// The tokens from the anchor to each draft.
    fn drafted(tree: &Tree) -> Vec<Vec<u32>> {
        let mut paths = vec![Vec::new()];
        for row in 1..tree.rows() {
            let parent: &Vec<u32> = &paths[tree.parents()[row]];
            paths.push([&parent[..], &[tree.tokens()[row]]].concat());
        }
        paths.split_off(1)
    }

    const TOP_K: usize = 3;
    const STEPS: usize = 3;
    fn scores(count: usize) -> impl Strategy<Value = Vec<f32>> {
        vec(-3f32..3., count)
    }

    proptest! {
        #[test]
        fn the_tree_holds_the_likeliest_paths_whatever_their_shape(
            unary in scores(STEPS * TOP_K),
            transitions in scores(STEPS * TOP_K * TOP_K),
            rows in 1..50usize,
        ) {
            let lattice = Lattice {
                candidates: &[1, 2, 3, 3, 4, 5, 0, 1, 2],
                unary: &unary,
                transitions: &transitions,
                top_k: TOP_K,
            };
            let mut ranked = paths(&lattice, 0, 0, &[], 1.);
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            let drafts = (rows - 1).min(ranked.len());
            // Which of two equal paths gets the last row is open.
            prop_assume!(drafts == ranked.len() || drafts == 0 || ranked[drafts - 1].1 > ranked[drafts].1);
            let mut grown = drafted(&lattice.grow(0, rows, QUIET));
            let mut expected: Vec<_> = ranked[..drafts].iter().map(|(p, _)| p.clone()).collect();
            grown.sort();
            expected.sort();
            prop_assert_eq!(grown, expected);
        }
    }

    #[test]
    fn the_noise_of_the_draw_favors_its_token() {
        let lattice = Lattice {
            candidates: &[1, 2, 3],
            unary: &[1., 0.8, -1.],
            transitions: &[0.; 9],
            top_k: 3,
        };
        assert_eq!(lattice.grow(0, 2, QUIET).tokens(), [0, 1]);
        let favored = |step, token| if (step, token) == (0, 3) { 9. } else { 0. };
        assert_eq!(lattice.grow(0, 2, favored).tokens(), [0, 3]);
    }
}

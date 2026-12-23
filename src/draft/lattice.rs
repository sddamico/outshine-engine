//! The draft tree grown over a DFlash2 block's candidate lattice.

use crate::gpu::{bf16, f32_bf16};
use crate::speculative::Tree;
use std::{cell::OnceCell, cmp::Ordering, collections::BinaryHeap};

/// How sharply lattice scores are read as the probabilities of a step's
/// candidates, and how much of the noise of the target's draw for that step
/// counts with them. Fitted to the drafts accepted in recorded coding sessions.
const SHARPNESS: f32 = 0.7;
const COUPLING: f32 = 0.5;

/// Host copy of a selector codebook: `rank` BF16 values per token.
pub struct Codebook {
    bytes: Vec<u8>,
    rank: usize,
}
impl Codebook {
    pub fn new(bytes: Vec<u8>, rank: usize) -> Self {
        Self { bytes, rank }
    }
    /// Tokens past the codebook share its last row.
    fn row(&self, token: u32) -> impl Iterator<Item = f32> + '_ {
        let rows = self.bytes.len() / (2 * self.rank);
        let start = (token as usize).min(rows - 1) * 2 * self.rank;
        self.bytes[start..start + 2 * self.rank]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32_bf16(u16::from_le_bytes(*b)))
    }
}

/// One drafted block. Step `s` proposes `top_k` candidates for the token `s`
/// places after the anchor's successor, each with its head score, and holds
/// the selector's `rank` hidden values.
pub struct Lattice<'a> {
    pub candidates: &'a [u32],
    pub unary: &'a [f32],
    pub hidden: &'a [f32],
    pub top_k: usize,
    pub predecessor: &'a Codebook,
    pub successor: &'a Codebook,
}

/// A draft that may still join the tree, ordered by the probability of its
/// path and then by when it was offered.
struct Offer {
    probability: f32,
    order: usize,
    parent: usize,
    step: usize,
    token: u32,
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

/// The candidates of a step before their predecessor is known.
struct Step {
    scores: Vec<f32>,
    /// `rank` values of each.
    successors: Vec<f32>,
}

/// Sums in lanes, which the compiler turns into vector instructions.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 16;
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    let mut sums = [0.; LANES];
    for (a, b) in a.iter().zip(b) {
        for (sum, (a, b)) in sums.iter_mut().zip(a.iter().zip(b)) {
            *sum += a * b;
        }
    }
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(a, b)| a * b).sum();
    sums.iter().sum::<f32>() + rest
}

impl Lattice<'_> {
    fn steps(&self) -> usize {
        self.candidates.len() / self.top_k
    }

    /// What `step` adds to its candidates' scores whatever token comes before;
    /// `noise` is what the target's draw for it adds to a token's logit.
    fn step(&self, step: usize, noise: impl Fn(usize, u32) -> f32) -> Step {
        let range = step * self.top_k..(step + 1) * self.top_k;
        let candidates = &self.candidates[range.clone()];
        let scores = candidates
            .iter()
            .zip(&self.unary[range])
            .map(|(&token, unary)| SHARPNESS * unary + COUPLING * noise(step, token));
        let mut successors = Vec::with_capacity(self.top_k * self.successor.rank);
        for &token in candidates {
            successors.extend(self.successor.row(token));
        }
        Step {
            scores: scores.collect(),
            successors,
        }
    }

    /// Probabilities that the target's draw for step `at` takes each of its
    /// candidates after token `previous`. Candidate `c` scores
    /// `unary[c] + sum_r P[previous][r] h[r] S[c][r]`, with `P h` a BF16
    /// product as in the reference selector.
    fn follow(&self, step: &Step, at: usize, previous: u32) -> Vec<f32> {
        let rank = self.predecessor.rank;
        let hidden = &self.hidden[at * rank..][..rank];
        let gate: Vec<f32> = self
            .predecessor
            .row(previous)
            .zip(hidden)
            .map(|(p, h)| f32_bf16(bf16(p * h)))
            .collect();
        let successors = step.successors.chunks_exact(rank);
        let scores: Vec<f32> = successors
            .zip(&step.scores)
            .map(|(successor, own)| own + SHARPNESS * dot(successor, &gate))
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
        let steps: Vec<OnceCell<Step>> = (0..self.steps()).map(|_| OnceCell::new()).collect();
        let mut offer = |open: &mut BinaryHeap<Offer>, parent, step: usize, previous, path: f32| {
            if step == self.steps() {
                return;
            }
            let candidates = &self.candidates[step * self.top_k..];
            let known = steps[step].get_or_init(|| self.step(step, &noise));
            for (&token, probability) in candidates.iter().zip(self.follow(known, step, previous)) {
                open.push(Offer {
                    probability: path * probability,
                    order,
                    parent,
                    step,
                    token,
                });
                order += 1;
            }
        };
        offer(&mut open, 0, 0, anchor, 1.);
        while tree.rows() < rows
            && let Some(draft) = open.pop()
        {
            let row = tree.push(draft.parent, draft.token);
            offer(
                &mut open,
                row,
                draft.step + 1,
                draft.token,
                draft.probability,
            );
        }
        tree
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn codebook(rows: &[[f32; 2]]) -> Codebook {
        let bytes = rows
            .iter()
            .flatten()
            .flat_map(|&x| bf16(x).to_le_bytes())
            .collect();
        Codebook::new(bytes, 2)
    }

    const QUIET: fn(usize, u32) -> f32 = |_, _| 0.;

    /// Every path through the lattice with its probability.
    fn paths(
        l: &Lattice,
        step: usize,
        previous: u32,
        path: Vec<u32>,
        p: f32,
    ) -> Vec<(Vec<u32>, f32)> {
        if step == l.steps() {
            return Vec::new();
        }
        let mut all = Vec::new();
        for (c, q) in l
            .follow(&l.step(step, QUIET), step, previous)
            .into_iter()
            .enumerate()
        {
            let token = l.candidates[step * l.top_k + c];
            let path = [&path[..], &[token]].concat();
            all.push((path.clone(), p * q));
            all.extend(paths(l, step + 1, token, path, p * q));
        }
        all
    }

    #[test]
    fn the_tree_holds_the_likeliest_paths_whatever_their_shape() {
        // Tokens 0..6; the transition term makes each step depend on the last token.
        let predecessor = codebook(&[
            [1., 0.],
            [0., 1.],
            [1., 1.],
            [-1., 1.],
            [0.5, -1.],
            [2., 0.],
        ]);
        let successor = codebook(&[
            [0.5, 1.],
            [1., -1.],
            [-1., 0.5],
            [0., 2.],
            [1., 1.],
            [-0.5, 0.],
        ]);
        let lattice = Lattice {
            candidates: &[1, 2, 3, 3, 4, 5, 0, 1, 2],
            unary: &[1., 0.8, -1., 0.2, 0., 0.1, 0.3, 0.3, -0.2],
            hidden: &[1., 0.5, -1., 1., 0.5, 2.],
            top_k: 3,
            predecessor: &predecessor,
            successor: &successor,
        };
        let mut ranked = paths(&lattice, 0, 0, Vec::new(), 1.);
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        for rows in [1, 2, 5, 9, 40] {
            let tree = lattice.grow(0, rows, QUIET);
            let drafts = (rows - 1).min(ranked.len());
            assert_eq!(tree.drafts(), drafts);
            let mut grown: Vec<Vec<u32>> = (1..tree.rows())
                .map(|mut row| {
                    let mut path = Vec::new();
                    while row != 0 {
                        path.push(tree.tokens()[row]);
                        row = tree.parents()[row];
                    }
                    path.reverse();
                    path
                })
                .collect();
            let mut expected: Vec<_> = ranked[..drafts].iter().map(|(p, _)| p.clone()).collect();
            grown.sort();
            expected.sort();
            assert_eq!(grown, expected, "{rows} rows");
        }
        // Token 3 is the least likely first draft until the draw's noise favors it.
        assert_eq!(ranked[0].0, [1]);
        let favored = |step, token| if (step, token) == (0, 3) { 9. } else { 0. };
        assert_eq!(lattice.grow(0, 2, favored).tokens(), [0, 3]);
    }
}

//! Target sampling shared by ordinary decode and `DFlash2` verification.
use crate::reasoning::ReasoningGuard;
use crate::speculative::{Tree, Walk};
use anyhow::{Context, Result, ensure};

pub const VERIFY_TOP_K: usize = 64;

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Candidate {
    pub logit: f32,
    pub id: u32,
}

/// The likeliest next tokens after a row of the target, best first. Those whose
/// logit exceeds `limit` are the best of the vocabulary; no other token's does.
#[derive(Clone, Copy, Debug)]
pub struct Ranked {
    pub top: [Candidate; VERIFY_TOP_K],
    pub limit: f32,
}
impl From<[Candidate; VERIFY_TOP_K]> for Ranked {
    fn from(top: [Candidate; VERIFY_TOP_K]) -> Self {
        Self {
            top,
            limit: f32::NEG_INFINITY,
        }
    }
}

/// Draws by the Gumbel-max rule: the token of the nucleus whose logit plus
/// noise is largest, which takes each token with its probability. The noise
/// depends only on the seed, the number of the draw and the token, so a
/// drafter can read it before the target has any logits.
pub struct Sampler {
    pub guard: Option<ReasoningGuard>,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    seed: u64,
    drawn: u64,
}

/// `SplitMix64` hash of the three keys of a token's noise.
fn noise_bits(seed: u64, draw: u64, token: u32) -> u64 {
    let mix = |z: u64| {
        let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    mix(mix(seed.wrapping_add(draw.wrapping_mul(0x9e37_79b9_7f4a_7c15))) ^ u64::from(token))
}

/// Standard Gumbel noise.
#[expect(
    clippy::cast_possible_truncation,
    reason = "noise needs no more digits"
)]
fn gumbel(seed: u64, draw: u64, token: u32) -> f32 {
    let uniform = ((noise_bits(seed, draw, token) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    -(-uniform.ln()).ln() as f32
}

/// The token with the largest logit, and of several the one with the largest id.
pub fn likeliest(logits: &[f32]) -> Result<u32> {
    let best = (0..).zip(logits).max_by(|a, b| a.1.total_cmp(b.1));
    best.map(|(id, _)| id).context("no logits")
}

impl Sampler {
    pub const fn new(temperature: f32, top_p: f32, top_k: usize, seed: u64) -> Self {
        Self {
            guard: None,
            temperature,
            top_p,
            top_k,
            seed,
            drawn: 0,
        }
    }

    /// What the draw `ahead` draws from now adds to the logit of `token`
    /// before it takes the largest of the nucleus. Zero when greedy.
    pub fn noise(&self, ahead: usize, token: u32) -> f32 {
        self.temperature * gumbel(self.seed, self.drawn + ahead as u64, token)
    }

    pub fn greedy(&self) -> bool {
        self.temperature == 0.
    }

    pub fn can_verify(&self) -> bool {
        self.greedy() || self.top_k <= VERIFY_TOP_K
    }

    pub fn sample(&mut self, logits: &[f32]) -> Result<u32> {
        ensure!(
            !logits.is_empty() && logits.iter().all(|x| x.is_finite()),
            "invalid logits"
        );
        if self.greedy() {
            return likeliest(logits);
        }
        ensure!(
            self.top_k > 0 && self.temperature > 0. && self.top_p > 0. && self.top_p <= 1.,
            "invalid sampling settings"
        );
        // Match the stable order of the CUDA top-k when BF16 logits tie.
        let order =
            |a: &Candidate, b: &Candidate| b.logit.total_cmp(&a.logit).then(a.id.cmp(&b.id));
        let mut ranked: Vec<_> = (0..)
            .zip(logits)
            .map(|(id, &logit)| Candidate { logit, id })
            .collect();
        let k = self.top_k.min(ranked.len());
        ranked.select_nth_unstable_by(k - 1, order);
        ranked.truncate(k);
        ranked.sort_unstable_by(order);
        self.draw(|s| {
            s.settle(&ranked, f32::NEG_INFINITY)
                .context("empty sampling distribution")
        })
    }

    /// Takes the token that `settle` finds. A control token of the guard takes
    /// a draw too, so that draw `n` always decides token `n`.
    fn draw(&mut self, settle: impl FnOnce(&Self) -> Result<u32>) -> Result<u32> {
        let control = self.guard.as_mut().and_then(ReasoningGuard::next_control);
        let token = if let Some(token) = control {
            token
        } else {
            let token = settle(self)?;
            if let Some(guard) = &mut self.guard {
                guard.observe(token);
            }
            token
        };
        self.drawn += 1;
        Ok(token)
    }

    /// The token that the next draw takes from candidates ranked by falling
    /// logit: the one of the nucleus with the largest noisy logit, or the
    /// likeliest when greedy. `None` if it depends on the logits of tokens at
    /// or below `limit`, in whose place others may belong.
    fn settle(&self, ranked: &[Candidate], limit: f32) -> Option<u32> {
        let top = ranked.first()?.logit;
        let known = ranked.iter().take_while(|c| c.logit > limit).count();
        let (sure, unsure) = ranked.split_at(known);
        if self.greedy() {
            // Ties go to the largest id, as in `sample`.
            let tied = sure.iter().take_while(|c| c.logit.total_cmp(&top).is_eq());
            return tied.last().map(|c| c.id);
        }
        let weight = |logit: f32| ((logit - top) / self.temperature).exp();
        let least: f32 = sure.iter().map(|c| weight(c.logit)).sum();
        let most = least + unsure.len() as f32 * weight(limit);
        // The nucleus ends with the candidate that reaches top-p.
        let nucleus = |sum: f32| {
            let mut before = 0.;
            let inside = |c: &&Candidate| {
                let inside = before / sum < self.top_p;
                before += weight(c.logit);
                inside
            };
            sure.iter().take_while(inside).count()
        };
        let largest = |nucleus: usize| {
            let noisy = sure[..nucleus]
                .iter()
                .map(|c| (c.logit + self.noise(0, c.id), c.id));
            noisy.max_by(|a, b| a.0.total_cmp(&b.0)).map(|c| c.1)
        };
        let (shortest, longest) = (nucleus(least), nucleus(most));
        if !unsure.is_empty() && longest == known {
            return None;
        }
        largest(shortest).filter(|_| shortest == longest || largest(shortest) == largest(longest))
    }

    /// Walks the tree by this sampler's draws from the target's rows. Each
    /// walked row is drawn once, in output order; other rows consume no draws.
    /// `ranked` ranks tokens after a row, `exact` the whole vocabulary where
    /// that leaves the draw open.
    pub fn walk(
        &mut self,
        tree: &Tree,
        ranked: impl Fn(usize) -> Result<Ranked>,
        exact: impl Fn(usize) -> Result<Ranked>,
    ) -> Result<Walk> {
        ensure!(self.can_verify(), "invalid verification settings");
        let top = if self.greedy() {
            VERIFY_TOP_K
        } else {
            self.top_k
        };
        let settle = |s: &Self, row: usize| {
            let settled = |r: Ranked| s.settle(&r.top[..top], r.limit);
            match settled(ranked(row)?) {
                Some(token) => Ok(token),
                None => settled(exact(row)?).context("empty sampling distribution"),
            }
        };
        if self.greedy() {
            return tree.walk(|row| settle(self, row));
        }
        tree.walk(|row| self.draw(|s| settle(s, row)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::bail;

    #[test]
    fn a_walk_draws_once_per_emitted_token_whatever_was_drafted() -> Result<()> {
        let logits: Vec<f32> = (0..257).map(|id| -((id * 23 % 73) as f32) / 16.).collect();
        let mut order: Vec<_> = (0..).zip(&logits).collect();
        order.sort_by(|a, b| b.1.total_cmp(a.1));
        let row = std::array::from_fn(|i| {
            let (id, &logit) = order[i];
            Candidate { logit, id }
        });
        for (t, p, k) in [(1., 0.95, 64), (0.7, 0.8, 17), (0.9, 1., 1)] {
            let new = || Sampler::new(t, p, k, 0x4db1_20cc_6171_abf9);
            let mut sequential = new();
            let truth: Vec<_> = (0..17)
                .map(|_| sequential.sample(&logits).unwrap())
                .collect();
            for n in 0..=7 {
                // The true continuation for n tokens, each after a wrong sibling.
                let mut tree = Tree::new(0);
                let mut path = vec![0];
                for &token in &truth[..n] {
                    let parent = *path.last().unwrap();
                    tree.push(parent, u32::MAX);
                    path.push(tree.push(parent, token));
                }
                tree.push(*path.last().unwrap(), u32::MAX);
                let mut sampler = new();
                let walk = sampler.walk(
                    &tree,
                    |_| Ok(row.into()),
                    |_| bail!("the row settles every draw"),
                )?;
                assert_eq!((walk.path, walk.next), (path, truth[n]));
                assert_eq!(sampler.sample(&logits)?, truth[n + 1]);
            }
        }
        assert!(!Sampler::new(1., 0.95, 65, 1).can_verify());
        Ok(())
    }

    #[test]
    fn a_draw_settled_without_all_logits_is_the_draw_from_all() {
        const VOCAB: u32 = 300;
        let random = |i: u32, salt: u64| noise_bits(salt, 0, i) as f32 / u64::MAX as f32;
        for (temperature, top_p, top_k) in [(1., 0.95, 64), (0.8, 0.7, 20), (0., 1., 1)] {
            let mut settled = [0; 2];
            for case in 0..4000 {
                // Steep rows and flat ones, in steps coarse enough to tie.
                let spread = 4. + 40. * random(0, case);
                let logits: Vec<f32> = (0..VOCAB)
                    .map(|i| ((spread * random(i, case + 5000)).powi(2) / 40. * 4.).round() / 4.)
                    .collect();
                let mut order: Vec<_> = (0..)
                    .zip(&logits)
                    .map(|(id, &logit)| Candidate { logit, id })
                    .collect();
                order.sort_by(|a, b| b.logit.total_cmp(&a.logit));
                // Of the tokens up to the limit only some are listed.
                let limit = order[(noise_bits(case, 0, 1) % 60) as usize].logit;
                let listed = order
                    .iter()
                    .filter(|c| c.logit > limit || random(c.id, case + 9000) < 0.5);
                let ranked: Vec<_> = listed
                    .take(if temperature == 0. {
                        VERIFY_TOP_K
                    } else {
                        top_k
                    })
                    .copied()
                    .collect();
                let mut sampler = Sampler::new(temperature, top_p, top_k, case);
                let settle = sampler.settle(&ranked, limit);
                settled[usize::from(settle.is_some())] += 1;
                if let Some(token) = settle {
                    assert_eq!(token, sampler.sample(&logits).unwrap(), "case {case}");
                }
            }
            assert!(settled.iter().all(|&count| count > 200), "{settled:?}");
        }
    }

    #[test]
    fn draws_follow_the_probabilities_of_the_nucleus_into_its_tail() -> Result<()> {
        const DRAWS: usize = 1_000_000;
        // At temperature 0.8 each token has e^-0.25 of the weight of the one
        // before it, down to 2e-6 of the mass for the last.
        let logits: Vec<f32> = (0..48).map(|i| -0.2 * i as f32).collect();
        let weights: Vec<f64> = (0..48).map(|i| (-0.25 * f64::from(i)).exp()).collect();
        let total: f64 = weights.iter().sum();
        let near = |count: usize, p: f64, what: &str| {
            let (expected, count) = (DRAWS as f64 * p, count as f64);
            let deviation = (expected * (1. - p)).sqrt();
            assert!(
                (count - expected).abs() <= 4.5 * deviation,
                "{what}: {count} draws for {expected}"
            );
        };
        for top_p in [1., 0.9] {
            // The nucleus ends with the first token that reaches top-p.
            let mut mass = 0.;
            let nucleus = weights
                .iter()
                .take_while(|&&w| {
                    let inside = mass / total < f64::from(top_p);
                    mass += w;
                    inside
                })
                .count();
            let mass: f64 = weights[..nucleus].iter().sum();
            let mut sampler = Sampler::new(0.8, top_p, 64, 0x4db1_20cc_6171_abf9);
            let mut counts = [0; 48];
            for _ in 0..DRAWS {
                counts[sampler.sample(&logits)? as usize] += 1;
            }
            assert_eq!(counts[nucleus..].iter().sum::<usize>(), 0, "top-p {top_p}");
            // Tokens too rare to count one by one are counted together.
            let rare = (0..nucleus)
                .find(|&i| DRAWS as f64 * weights[i] / mass < 30.)
                .unwrap_or(nucleus);
            for token in 0..rare {
                near(
                    counts[token],
                    weights[token] / mass,
                    &format!("token {token}"),
                );
            }
            if rare < nucleus {
                let p = weights[rare..nucleus].iter().sum::<f64>() / mass;
                near(counts[rare..nucleus].iter().sum(), p, "rare tokens");
            }
        }
        Ok(())
    }

    #[test]
    fn no_two_draws_share_noise_within_or_across_requests() {
        // A configured seed gives consecutive requests consecutive seeds.
        let mut seen = std::collections::HashSet::new();
        for seed in 0x8ebb_c34a_8823_1d65..0x8ebb_c34a_8823_1d65 + 3u64 {
            for draw in 0..2000 {
                for token in 0..64 {
                    assert!(seen.insert(noise_bits(seed, draw, token)));
                }
            }
        }
    }

    #[test]
    fn the_noise_tells_what_the_next_draws_take() -> Result<()> {
        let logits: Vec<f32> = (0..40).map(|id| -((id * 23 % 73) as f32) / 16.).collect();
        let mut sampler = Sampler::new(0.7, 1., 64, 0x8ebb_c34a_8823_1d65);
        for _ in 0..50 {
            let foretold: Vec<u32> = (0..4)
                .map(|ahead| {
                    let noisy = |&id: &u32| logits[id as usize] + sampler.noise(ahead, id);
                    (0..40)
                        .max_by(|a, b| noisy(a).total_cmp(&noisy(b)))
                        .unwrap()
                })
                .collect();
            for token in foretold {
                assert_eq!(sampler.sample(&logits)?, token);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "needs GPU"]
    fn gpu_top64_matches_a_full_stable_sort() -> Result<()> {
        use crate::gpu::{Buffer, Gpu};
        const VOCAB: usize = 202_048;
        let gpu = Gpu::new()?;
        let mut logits = vec![-3.; 16 * VOCAB];
        for (i, row) in logits
            .as_chunks_mut::<VOCAB>()
            .0
            .iter_mut()
            .enumerate()
            .skip(1)
        {
            for (j, v) in row.iter_mut().enumerate() {
                *v = (((j * i * 7919) % 213) as f32 - 112.) * 0.125;
            }
            row[VOCAB - i] = 31.;
        }
        let buf = Buffer::floats(&logits)?;
        for rows in [1, 5, 16] {
            let winners = gpu.top64(&buf, VOCAB, rows)?;
            for (actual, row) in winners.iter().zip(logits.as_chunks::<VOCAB>().0) {
                let mut ids: Vec<_> = (0..VOCAB).collect();
                ids.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                for (got, id) in actual.iter().zip(ids) {
                    assert_eq!(got.id as usize, id);
                    assert_eq!(got.logit, row[id]);
                }
            }
        }
        buf.write(&crate::gpu::bf16(f32::NEG_INFINITY).to_le_bytes())?;
        assert!(gpu.top64(&buf, VOCAB, 1).is_err());
        Ok(())
    }
}

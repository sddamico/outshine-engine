//! Target sampling shared by ordinary decode and DFlash2 verification.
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

/// Standard Gumbel noise from a SplitMix64 hash of its three keys.
fn gumbel(seed: u64, draw: u64, token: u32) -> f32 {
    let mix = |z: u64| {
        let z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    };
    let bits = mix(mix(seed.wrapping_add(draw.wrapping_mul(0x9e3779b97f4a7c15))) ^ token as u64);
    let uniform = ((bits >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    -(-uniform.ln()).ln() as f32
}

impl Sampler {
    pub fn new(temperature: f32, top_p: f32, top_k: usize, seed: u64) -> Self {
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
            return Ok(logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32);
        }
        ensure!(
            self.top_k > 0 && self.temperature > 0. && self.top_p > 0. && self.top_p <= 1.,
            "invalid sampling settings"
        );
        // Match the stable order of the CUDA top-k when BF16 logits tie.
        let order =
            |a: &Candidate, b: &Candidate| b.logit.total_cmp(&a.logit).then(a.id.cmp(&b.id));
        let mut ranked: Vec<_> = logits
            .iter()
            .enumerate()
            .map(|(id, &logit)| Candidate {
                logit,
                id: id as u32,
            })
            .collect();
        let k = self.top_k.min(ranked.len());
        ranked.select_nth_unstable_by(k - 1, order);
        ranked.truncate(k);
        ranked.sort_unstable_by(order);
        self.draw(&ranked)
    }

    /// Draws from candidates ranked by falling logit. A control token of the
    /// guard takes a draw too, so that draw `n` always decides token `n`.
    fn draw(&mut self, ranked: &[Candidate]) -> Result<u32> {
        let control = self.guard.as_mut().and_then(ReasoningGuard::next_control);
        let token = match control {
            Some(token) => token,
            None => {
                let token = self.largest(ranked)?;
                if let Some(guard) = &mut self.guard {
                    guard.observe(token);
                }
                token
            }
        };
        self.drawn += 1;
        Ok(token)
    }

    /// The token of the nucleus with the largest noisy logit.
    fn largest(&self, ranked: &[Candidate]) -> Result<u32> {
        let top = ranked.first().context("empty sampling distribution")?.logit;
        let weight = |c: &Candidate| ((c.logit - top) / self.temperature).exp();
        let sum: f32 = ranked.iter().map(weight).sum();
        // The nucleus ends with the candidate that reaches top-p.
        let mut before = 0.;
        let nucleus = ranked.iter().take_while(|c| {
            let inside = before / sum < self.top_p;
            before += weight(c);
            inside
        });
        Ok(nucleus
            .map(|c| (c.logit + self.noise(0, c.id), c.id))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .context("empty sampling distribution")?
            .1)
    }

    /// Walks the tree by this sampler's draws from the target's rows. Each
    /// walked row is drawn once, in output order; other rows consume no draws.
    pub fn walk(&mut self, rows: &[[Candidate; VERIFY_TOP_K]], tree: &Tree) -> Result<Walk> {
        ensure!(
            !self.greedy() && self.can_verify() && self.top_k > 0 && rows.len() == tree.rows(),
            "invalid verification settings"
        );
        tree.walk(|row| self.draw(&rows[row][..self.top_k]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_walk_draws_once_per_emitted_token_whatever_was_drafted() -> Result<()> {
        let logits: Vec<f32> = (0..257).map(|id| -((id * 23 % 73) as f32) / 16.).collect();
        let mut order = (0..logits.len()).collect::<Vec<_>>();
        order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
        let row = std::array::from_fn(|i| Candidate {
            logit: logits[order[i]],
            id: order[i] as u32,
        });
        for (t, p, k) in [(1., 0.95, 64), (0.7, 0.8, 17), (0.9, 1., 1)] {
            let new = || Sampler::new(t, p, k, 0x4db120cc6171abf9);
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
                let walk = sampler.walk(&vec![row; tree.rows()], &tree)?;
                assert_eq!((walk.path, walk.next), (path, truth[n]));
                assert_eq!(sampler.sample(&logits)?, truth[n + 1]);
            }
        }
        assert!(!Sampler::new(1., 0.95, 65, 1).can_verify());
        Ok(())
    }

    #[test]
    fn draws_follow_the_probabilities_of_the_nucleus() -> Result<()> {
        // At temperature 0.8 the first two tokens hold 0.80 of the mass and
        // the first three 0.94, so top-p 0.9 keeps three.
        let logits = [2., 1.5, 1., 0., -1., -3.];
        let weights = logits.map(|l: f32| (l / 0.8).exp());
        let mass: f32 = weights[..3].iter().sum();
        let mut sampler = Sampler::new(0.8, 0.9, 64, 0x4db120cc6171abf9);
        const DRAWS: usize = 400_000;
        let mut counts = [0; 6];
        for _ in 0..DRAWS {
            counts[sampler.sample(&logits)? as usize] += 1;
        }
        for (token, &count) in counts.iter().enumerate() {
            let expected = if token < 3 { weights[token] / mass } else { 0. };
            let deviation = (expected * (1. - expected) / DRAWS as f32).sqrt();
            let share = count as f32 / DRAWS as f32;
            assert!(
                (share - expected).abs() <= 4. * deviation,
                "token {token}: {share} for {expected}"
            );
        }
        Ok(())
    }

    #[test]
    fn the_noise_tells_what_the_next_draws_take() -> Result<()> {
        let logits: Vec<f32> = (0..40).map(|id| -((id * 23 % 73) as f32) / 16.).collect();
        let mut sampler = Sampler::new(0.7, 1., 64, 0x8ebbc34a88231d65);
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
        let gpu = Gpu::new()?;
        const VOCAB: usize = 202048;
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

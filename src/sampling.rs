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

pub struct Sampler {
    pub guard: Option<ReasoningGuard>,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    state: u64,
}

impl Sampler {
    pub fn new(temperature: f32, top_p: f32, top_k: usize, state: u64) -> Self {
        Self {
            guard: None,
            temperature,
            top_p,
            top_k,
            state,
        }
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
        self.draw(&mut ranked)
    }

    fn draw(&mut self, ranked: &mut [Candidate]) -> Result<u32> {
        if let Some(token) = self.guard.as_mut().and_then(ReasoningGuard::next_control) {
            return Ok(token);
        }
        let max = ranked[0].logit;
        let mut sum = 0.;
        for c in ranked.iter_mut() {
            c.logit = ((c.logit - max) / self.temperature).exp();
            sum += c.logit;
        }
        let mut cutoff = 0.;
        let mut len = 0;
        for c in ranked.iter() {
            cutoff += c.logit;
            len += 1;
            if cutoff / sum >= self.top_p {
                break;
            }
        }
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        let mut draw = (self.state as f64 / u64::MAX as f64) as f32 * cutoff;
        let token = ranked[..len]
            .iter()
            .find(|c| {
                draw -= c.logit;
                draw <= 0.
            })
            .or_else(|| ranked.get(len - 1))
            .context("empty sampling distribution")?
            .id;
        if let Some(guard) = &mut self.guard {
            guard.observe(token);
        }
        Ok(token)
    }

    /// Walks the tree by this sampler's draws from the target's rows. Each
    /// walked row is drawn once, in output order; other rows consume no draws.
    pub fn walk(&mut self, rows: &mut [[Candidate; VERIFY_TOP_K]], tree: &Tree) -> Result<Walk> {
        ensure!(
            !self.greedy() && self.can_verify() && self.top_k > 0 && rows.len() == tree.rows(),
            "invalid verification settings"
        );
        tree.walk(|row| self.draw(&mut rows[row][..self.top_k]))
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
                let walk = sampler.walk(&mut vec![row; tree.rows()], &tree)?;
                assert_eq!((walk.path, walk.next), (path, truth[n]));
                assert_eq!(sampler.sample(&logits)?, truth[n + 1]);
            }
        }
        assert!(!Sampler::new(1., 0.95, 65, 1).can_verify());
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

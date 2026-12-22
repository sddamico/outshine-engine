//! Target side of DFlash speculative decoding: tap capture for the draft and
//! batched verification with KV rollback.

use super::{Model, TextConfig};
use crate::gpu::{Buffer, Gpu, VerifyHead};
use crate::sampling::Sampler;
use anyhow::{Context, Result, ensure};

/// Decoder layers whose post-residual output feeds the DFlash2 draft, from the
/// assistant checkpoint's `dflash_config.target_layer_ids`.
pub(crate) const TAPS: [usize; 5] = [1, 13, 25, 37, 49];
/// Draft block size: the anchor token plus 15 drafted tokens.
const VERIFY_ROWS: usize = 16;

pub(super) struct Target {
    /// `[chunk rows, TAPS, hidden]` from the last batched forward pass.
    features: Buffer,
    /// Rows of the last batched forward pass.
    pub(super) rows: usize,
    /// Per ring layer, its sliding-window slots overwritten by the pending
    /// verify pass, `[2, VERIFY_ROWS, kv width]`.
    backups: Vec<Option<Buffer>>,
    pub(super) cached_head: Option<VerifyHead>,
    logits: Buffer,
    ids: Buffer,
    pending: Option<Pending>,
}
struct Pending {
    start: usize,
    rows: usize,
}

impl Target {
    pub(super) fn capture(
        &self,
        gpu: &Gpu,
        layer: usize,
        x: &Buffer,
        n: usize,
        hidden: usize,
    ) -> Result<()> {
        let Some(tap) = TAPS.iter().position(|&l| l == layer) else {
            return Ok(());
        };
        gpu.copy_strided(
            x,
            0,
            hidden,
            &self.features,
            tap * hidden,
            TAPS.len() * hidden,
            hidden,
            n,
        )
    }
}

/// Ring layers are those whose cache holds fewer slots than the context, so a
/// verify pass can evict keys that are still inside the window.
fn is_ring(capacity: usize, max_context: usize) -> bool {
    capacity < max_context
}

fn check_layers(c: &TextConfig) -> Result<()> {
    ensure!(
        TAPS.iter().all(|&l| l < c.num_hidden_layers),
        "DFlash tap layer outside target"
    );
    Ok(())
}

impl Model {
    pub(crate) fn ring_buffers(&self) -> impl Iterator<Item = &Buffer> {
        self.layers
            .iter()
            .filter(|l| is_ring(l.capacity, self.max_context))
            .flat_map(|l| [&l.kc, &l.vc])
    }

    pub(crate) fn prefix_boundary(&self, tokens: usize) -> usize {
        let rows = self.chunk.as_ref().unwrap().rows;
        tokens.saturating_sub(1) / rows * rows
    }

    pub fn cache_verify_head(&mut self) -> Result<()> {
        let d = self.dflash.as_mut().context("DFlash not enabled")?;
        let head = &self.head;
        let bytes = VerifyHead::bytes(head.rows);
        if head.cols == VerifyHead::K
            && self.gpu.free_bytes()? >= bytes + super::DECODE_CACHE_HEADROOM
        {
            d.cached_head = Some(VerifyHead::pack(
                &head.weight,
                head.scales
                    .as_ref()
                    .context("missing verification head scales")?,
                head.rows,
            )?);
            tracing::info!(bytes, "cached DFlash2 verification head");
        }
        Ok(())
    }

    pub fn enable_dflash(&mut self) -> Result<()> {
        if self.dflash.is_some() {
            return Ok(());
        }
        check_layers(&self.config)?;
        let rows = self
            .chunk
            .as_ref()
            .map(|c| c.rows)
            .context("DFlash requires batched prefill")?;
        ensure!(
            rows >= VERIFY_ROWS,
            "DFlash requires a prefill chunk of at least {VERIFY_ROWS} rows"
        );
        ensure!(
            self.head.format == super::Format::Nvfp4 && self.head.input_scale.is_none(),
            "DFlash verification requires a W4A16 output head"
        );
        let c = &self.config;
        let kv = c.num_key_value_heads * c.head_dim;
        let backups = self
            .layers
            .iter()
            .map(|l| {
                is_ring(l.capacity, self.max_context)
                    .then(|| Buffer::zeros(2 * VERIFY_ROWS * kv))
                    .transpose()
            })
            .collect::<Result<_>>()?;
        self.dflash = Some(Target {
            features: Buffer::zeros(rows * TAPS.len() * c.hidden_size)?,
            rows: 0,
            backups,
            cached_head: None,
            logits: Buffer::zeros(VERIFY_ROWS * c.vocab_size)?,
            ids: Buffer::new(VERIFY_ROWS * 4)?,
            pending: None,
        });
        Ok(())
    }

    /// Target hidden taps `[rows, TAPS, hidden]` from the last batched forward
    /// pass, with the number of rows that pass processed.
    pub fn draft_features(&self) -> (&Buffer, usize) {
        let d = self.dflash.as_ref().expect("DFlash not enabled");
        (&d.features, d.rows)
    }

    /// Project all target rows in one pass. Rollback subsequently keeps only the accepted prefix.
    fn verify_logits(&mut self, tokens: &[u32]) -> Result<()> {
        let n = tokens.len();
        ensure!(
            (1..=VERIFY_ROWS).contains(&n),
            "verify takes 1 to {VERIFY_ROWS} tokens"
        );
        ensure!(
            self.position + n <= self.max_context,
            "context limit reached"
        );
        let start = self.position;
        let c = &self.config;
        let kv = c.num_key_value_heads * c.head_dim;
        let d = self.dflash.as_mut().context("DFlash not enabled")?;
        for (l, backup) in self.layers.iter().zip(&d.backups) {
            if let Some(backup) = backup {
                self.gpu
                    .ring_backup(&l.kc, &l.vc, backup, start, 0, n, l.capacity, kv, false)?;
            }
        }
        d.pending = None;
        self.forward_chunk(tokens, &vec![None; n])?;
        let c = &self.config;
        let chunk = self.chunk.as_ref().unwrap();
        let d = self.dflash.as_mut().unwrap();
        d.pending = Some(Pending { start, rows: n });
        self.gpu.norm(
            &chunk.x,
            Some(&self.final_norm),
            None,
            &chunk.normalized,
            n,
            c.hidden_size,
            c.rms_norm_eps,
            0,
        )?;
        self.gpu.greedy_rows(
            d.cached_head.as_ref(),
            &self.head.weight,
            self.head.scales.as_ref().unwrap(),
            self.head.global,
            &chunk.normalized,
            &d.logits,
            &d.ids,
            c.vocab_size,
            c.hidden_size,
            n,
        )?;
        Ok(())
    }

    pub fn verify_sampled(&mut self, tokens: &[u32], sampler: &mut Sampler) -> Result<Vec<u32>> {
        if sampler.greedy() {
            return self.verify(tokens);
        }
        self.verify_logits(tokens)?;
        let logits = &self.dflash.as_ref().unwrap().logits;
        let mut rows = self
            .gpu
            .top64(logits, self.config.vocab_size, tokens.len())?;
        for candidate in rows.iter_mut().flatten() {
            candidate.logit = self.config.softcap(candidate.logit);
        }
        sampler.verify(&mut rows, &tokens[1..])
    }

    pub fn verify(&mut self, tokens: &[u32]) -> Result<Vec<u32>> {
        self.verify_logits(tokens)?;
        let d = self.dflash.as_ref().unwrap();
        let c = &self.config;
        let ids = d.ids.read(tokens.len() * 4)?;
        let ids: Vec<u32> = ids
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        ensure!(
            ids.iter().all(|&id| (id as usize) < c.vocab_size),
            "non-finite verify logits"
        );
        Ok(ids)
    }

    /// Keeps the first `accepted` rows of the last `verify`, restoring the
    /// sliding-window slots the rest overwrote.
    pub fn rollback(&mut self, accepted: usize) -> Result<()> {
        let c = &self.config;
        let kv = c.num_key_value_heads * c.head_dim;
        let d = self.dflash.as_mut().context("DFlash not enabled")?;
        let p = d.pending.take().context("rollback without verify")?;
        ensure!(accepted <= p.rows, "accepted more rows than verified");
        for (l, backup) in self.layers.iter().zip(&d.backups) {
            if let Some(backup) = backup {
                self.gpu.ring_backup(
                    &l.kc, &l.vc, backup, p.start, accepted, p.rows, l.capacity, kv, true,
                )?;
            }
        }
        self.position = p.start + accepted;
        Ok(())
    }
}

/// GPU tests: `cargo test --release dflash -- --ignored`, with `GLIMMER_MODEL`
/// pointing at the target checkpoint.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::MemoryMode;
    use crate::sampling::Sampler;

    fn model() -> Model {
        model_in(MemoryMode::Device)
    }

    fn model_in(storage: MemoryMode) -> Model {
        let root = std::env::var("GLIMMER_MODEL")
            .unwrap_or_else(|_| "../Muse-Glimmer-1.5-30B-NVFP4".into());
        let mut m =
            Model::load_with_storage(std::path::Path::new(&root), 4096, 512, storage).unwrap();
        m.enable_dflash().unwrap();
        m
    }

    #[test]
    #[ignore = "needs exclusive GPU access and the target checkpoint"]
    fn cached_verification_preserves_every_logit() -> Result<()> {
        let mut m = model();
        let tokens = prompt();
        let replay = |m: &mut Model, n: usize| -> Result<(Vec<u32>, Vec<u8>)> {
            let ids = m.verify(&tokens[..n])?;
            let logits = m
                .dflash
                .as_ref()
                .unwrap()
                .logits
                .read(n * m.config.vocab_size * 2)?;
            m.rollback(0)?;
            Ok((ids, logits))
        };
        let mut reference = Vec::new();
        for n in 12..=VERIFY_ROWS {
            reference.push(replay(&mut m, n)?);
        }
        m.cache_verify_head()?;
        assert!(m.dflash.as_ref().unwrap().cached_head.is_some());
        for (n, expected) in (12..=VERIFY_ROWS).zip(&reference) {
            let actual = replay(&mut m, n)?;
            assert_eq!(actual.0, expected.0);
            assert!(actual.1 == expected.1, "cached logits differ at {n} rows");
        }
        m.release_decode_caches();
        assert!(m.dflash.as_ref().unwrap().cached_head.is_none());
        assert!(replay(&mut m, VERIFY_ROWS)? == *reference.last().unwrap());
        Ok(())
    }

    #[test]
    #[ignore = "needs exclusive GPU access and the target checkpoint"]
    fn sampled_verify_matches_full_vocabulary_draws() -> Result<()> {
        let mut m = model();
        m.cache_verify_head()?;
        let ids = prompt();
        let new = || Sampler::new(1., 0.95, 64, 0x8ebbc34a88231d65);
        let width = m.config.vocab_size;
        for n in [1, 7, 12, 16] {
            let tokens = &ids[..n];
            let predicted = m.verify_sampled(tokens, &mut new())?;
            let mut reference = new();
            let buf = &m.dflash.as_ref().unwrap().logits;
            let rows = buf.to_floats(n * width)?;
            let mut winners = m.gpu.top64(buf, width, n)?;
            for c in winners.iter_mut().flatten() {
                c.logit = m.config.softcap(c.logit);
            }
            let mut draws = Vec::new();
            for row in rows.chunks_exact(width) {
                let logits: Vec<_> = row.iter().map(|&x| m.config.softcap(x)).collect();
                draws.push(reference.sample(&logits)?);
            }
            let accepted = crate::speculative::accepted(&tokens[1..], &draws);
            assert_eq!(predicted, draws[..=accepted]);
            assert_eq!(new().verify(&mut winners, &draws[..n - 1])?, draws);
            m.rollback(accepted + 1)?;
        }
        Ok(())
    }

    #[test]
    #[ignore = "needs GPU and target and assistant checkpoints"]
    fn draft_prefix_restores_both_rings_for_a_changed_suffix() {
        let reference = changed_suffix(MemoryMode::Device);
        for mode in [MemoryMode::MappedEmbeddings, MemoryMode::LowVram] {
            let mapped = changed_suffix(mode);
            assert_eq!(reference.1, mapped.1);
            assert_eq!(reference.0.len(), mapped.0.len());
            for (i, (a, b)) in reference.0.iter().zip(mapped.0).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{mode:?} logit {i}");
            }
        }
    }

    fn changed_suffix(storage: MemoryMode) -> (Vec<f32>, Vec<u32>) {
        use crate::draft::{Draft, DraftPrefix};
        let mut m = model_in(storage);
        let root = std::env::var("GLIMMER_DFLASH_DIR")
            .unwrap_or_else(|_| "../Muse-Glimmer-1.5-30B-NVFP4-assistant".into());
        let mut draft = Draft::load(std::path::Path::new(&root), &m).unwrap();
        let mut cache = DraftPrefix::default();
        let mut ids = prompt();
        ids.extend(1..450);
        cache
            .prefill(&mut m, &mut draft, &ids, &vec![None; ids.len()], || false)
            .unwrap();
        ids[0] += 1;
        assert_eq!(cache.restore(&m, &mut draft, &ids).unwrap(), 0);
        ids[0] -= 1;
        ids.truncate(2048);
        assert_eq!(cache.restore(&m, &mut draft, &ids).unwrap(), 0);
        ids.extend(670..1260);
        let reused = cache.restore(&m, &mut draft, &ids).unwrap();
        assert_eq!(reused, 2048);
        m.position = reused;
        let restored = cache
            .prefill(
                &mut m,
                &mut draft,
                &ids,
                &vec![None; ids.len() - reused],
                || false,
            )
            .unwrap();
        let proposal = draft.propose(&m, 42).unwrap();
        m.position = 0;
        let fresh = m
            .prefill_observed(
                &ids,
                &vec![None; ids.len()],
                || false,
                |model, rows| draft.observe(model, rows),
            )
            .unwrap();
        assert_eq!(restored.len(), fresh.len());
        assert!(
            restored
                .iter()
                .zip(fresh)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert_eq!(proposal, draft.propose(&m, 42).unwrap());
        cache.invalidate();
        assert_eq!(cache.restore(&m, &mut draft, &ids).unwrap(), 0);
        (restored, proposal)
    }

    /// Long enough that verify rows wrap the 2,048-slot sliding ring.
    fn prompt() -> Vec<u32> {
        (0..2100u32).map(|i| 1000 + i * 7919 % 50000).collect()
    }
    fn features(m: &Model) -> Vec<f32> {
        let (buffer, rows) = m.draft_features();
        buffer
            .to_floats(rows * TAPS.len() * m.config.hidden_size)
            .unwrap()
    }

    #[test]
    #[ignore = "needs GPU and checkpoint"]
    fn observed_prefill_reports_each_chunk_with_its_taps() {
        let mut m = model();
        let ids = prompt();
        let mut seen = Vec::new();
        m.prefill_observed(
            &ids,
            &vec![None; ids.len()],
            || false,
            |m, rows| {
                assert_eq!(m.draft_features().1, rows);
                let f = features(m);
                let hidden = m.config.hidden_size;
                assert!(f.iter().all(|v| v.is_finite()));
                // Each tap is a distinct layer's output, not one copy repeated.
                assert_ne!(
                    f[..hidden],
                    f[(TAPS.len() - 1) * hidden..TAPS.len() * hidden]
                );
                seen.push((m.position, rows));
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(
            seen,
            [
                (512, 512),
                (1024, 512),
                (1536, 512),
                (2048, 512),
                (2100, 52)
            ]
        );
    }

    #[test]
    #[ignore = "needs GPU and checkpoint"]
    fn verify_head_matches_decode_head() {
        let mut m = model();
        let ids = prompt();
        let logits = m.prefill(&ids, &vec![None; ids.len()], || false).unwrap();
        let first = Sampler::new(0., 1., 1, 1).sample(&logits).unwrap();
        let tokens: Vec<u32> = std::iter::once(first).chain(2000..2015).collect();
        let greedy = m.verify(&tokens).unwrap();
        assert_eq!(m.position, ids.len() + tokens.len());
        let hidden = m.config.hidden_size;
        for (row, &id) in greedy.iter().enumerate() {
            let chunk = m.chunk.as_ref().unwrap();
            m.gpu
                .copy(&chunk.x, row * hidden, &m.a.x, 0, hidden)
                .unwrap();
            let expected = Sampler::new(0., 1., 1, 1)
                .sample(&m.logits().unwrap())
                .unwrap();
            assert_eq!(id, expected, "row {row}");
        }
    }

    #[test]
    #[ignore = "needs GPU and checkpoint"]
    fn rollback_restores_sliding_ring() {
        let mut m = model();
        let ids = prompt();
        m.prefill(&ids, &vec![None; ids.len()], || false).unwrap();
        let tokens: Vec<u32> = (3000..3016).collect();
        let greedy = m.verify(&tokens).unwrap();
        let taps = features(&m);
        m.rollback(0).unwrap();
        assert_eq!(m.position, ids.len());
        // Bitwise equal only if every evicted window key came back.
        assert_eq!(m.verify(&tokens).unwrap(), greedy);
        assert_eq!(features(&m), taps);
        m.rollback(5).unwrap();
        assert_eq!(m.position, ids.len() + 5);
        assert!(m.rollback(0).is_err());
    }
}

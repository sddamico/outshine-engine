//! Target side of DFlash speculative decoding: tap capture for the draft and
//! batched verification of a draft tree, keeping the rows on the walked path.

use super::{Model, Terms, TextConfig};
use crate::gpu::{Access, Buffer, Gpu, TreeRows};
use crate::sampling::{Candidate, Sampler, VERIFY_TOP_K};
use crate::speculative::{Tree, Walk};
use anyhow::{Context, Result, ensure};

/// Decoder layers whose post-residual output feeds the DFlash2 draft, from the
/// assistant checkpoint's `dflash_config.target_layer_ids`.
pub(crate) const TAPS: [usize; 5] = [1, 13, 25, 37, 49];
/// Most rows of a verify pass, the anchor token's included. A pass that branches
/// takes at most `TreeRows::ROWS`.
const VERIFY_ROWS: usize = 64;

pub(super) struct Target {
    /// `[chunk rows, TAPS, hidden]` from the last batched forward pass.
    features: Buffer,
    /// Rows of the last batched forward pass.
    pub(super) rows: usize,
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

pub(crate) struct Idle<'a> {
    pub hidden: &'a Buffer,
    pub k: &'a Buffer,
    pub v: &'a Buffer,
    pub terms: Terms<'a>,
}

fn check_layers(c: &TextConfig) -> Result<()> {
    ensure!(
        TAPS.iter().all(|&l| l < c.num_hidden_layers),
        "DFlash tap layer outside target"
    );
    Ok(())
}

impl Model {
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
        self.dflash = Some(Target {
            features: Buffer::zeros(rows * TAPS.len() * c.hidden_size)?,
            rows: 0,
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

    /// Buffers of the batched pass that nothing reads once it is done, for the
    /// drafter's projections of a whole chunk of features.
    pub(crate) fn idle(&self) -> Idle<'_> {
        let a = self.chunk.as_ref().expect("DFlash not enabled");
        Idle {
            hidden: &a.projected,
            k: &a.q,
            v: &a.gate,
            terms: Terms {
                packed: &a.up,
                scales: &a.mlp_gate,
                inverse: &a.inverse,
            },
        }
    }

    /// Projects every row of the tree in one pass. `keep` then leaves only the
    /// walked path in the KV cache.
    fn verify_logits(&mut self, tree: &Tree) -> Result<()> {
        let n = tree.rows();
        ensure!(
            n <= VERIFY_ROWS,
            "verify takes at most {VERIFY_ROWS} tokens"
        );
        ensure!(
            self.position + n <= self.max_context,
            "context limit reached"
        );
        let start = self.position;
        let d = self.dflash.as_mut().context("DFlash not enabled")?;
        d.pending = None;
        // A chain is an ordinary chunk of consecutive tokens.
        let rows = (!tree.is_chain())
            .then(|| TreeRows::new(tree.parents()))
            .transpose()?;
        self.forward_chunk(tree.tokens(), &vec![None; n], rows.as_ref())?;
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

    pub fn verify_sampled(&mut self, tree: &Tree, sampler: &mut Sampler) -> Result<Walk> {
        if sampler.greedy() {
            let ids = self.verify(tree)?;
            return tree.walk(|row| Ok(ids[row]));
        }
        sampler.walk(&self.candidates(tree)?, tree)
    }

    /// The 64 likeliest next tokens after each row of the tree, with their
    /// capped logits.
    fn candidates(&mut self, tree: &Tree) -> Result<Vec<[Candidate; VERIFY_TOP_K]>> {
        self.verify_logits(tree)?;
        let logits = &self.dflash.as_ref().unwrap().logits;
        let mut rows = self
            .gpu
            .top64(logits, self.config.vocab_size, tree.rows())?;
        for candidate in rows.iter_mut().flatten() {
            candidate.logit = self.config.softcap(candidate.logit);
        }
        Ok(rows)
    }

    /// The target's greedy next token after each row of the tree.
    pub fn verify(&mut self, tree: &Tree) -> Result<Vec<u32>> {
        self.verify_logits(tree)?;
        let d = self.dflash.as_ref().unwrap();
        let c = &self.config;
        let ids = d.ids.read(tree.rows() * 4)?;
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

    /// Scores `ids` as `Model::score` does, in verification passes of `rows`.
    pub fn score_verified(&mut self, ids: &[u32], rows: usize) -> Result<Vec<(f64, usize)>> {
        let mut scores = Vec::new();
        for first in (0..ids.len() - 1).step_by(rows) {
            let next = &ids[first + 1..(first + 1 + rows).min(ids.len())];
            let n = next.len();
            self.verify_logits(&Tree::chain(ids[first], &next[..n - 1]))?;
            let c = &self.config;
            let logits = self
                .dflash
                .as_ref()
                .unwrap()
                .logits
                .to_floats(n * c.vocab_size)?;
            scores.extend(super::score_rows(c, &logits, c.vocab_size, next)?);
            self.keep(&(0..n).collect::<Vec<_>>())?;
        }
        Ok(scores)
    }

    /// Keeps rows `path` of the last `verify`, in order, as the sequence: their
    /// keys, values and taps move to the front of the chunk. The other rows
    /// only overwrote keys that had already left the window.
    pub fn keep(&mut self, path: &[usize]) -> Result<()> {
        let d = self.dflash.as_mut().context("DFlash not enabled")?;
        let p = d.pending.take().context("keep without verify")?;
        ensure!(
            path.last().is_none_or(|&row| row < p.rows),
            "kept more rows than verified"
        );
        if path.iter().zip(0..).any(|(&row, i)| row != i) {
            let c = &self.config;
            let caches: Vec<_> = self
                .layers
                .iter()
                .flat_map(|l| {
                    let buffers = l.kv.buffers(Access::WriteFrom(p.start));
                    buffers.map(|b| (b, l.kv.ring().slots))
                })
                .collect();
            let width = c.num_key_value_heads * c.head_dim;
            self.gpu.keep_rows(&caches, p.start, width, path)?;
            let chunk = self.chunk.as_ref().unwrap().rows;
            let taps = TAPS.len() * c.hidden_size;
            self.gpu.keep_rows(&[(&d.features, chunk)], 0, taps, path)?;
        }
        self.position = p.start + path.len();
        Ok(())
    }
}

/// GPU tests: `cargo test --release dflash -- --ignored`, with `OUTSHINE_MODEL`
/// pointing at the target checkpoint.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::MemoryMode;
    use crate::sampling::Sampler;
    use crate::speculative::BLOCK;

    /// Rows of a chain tree with the longest copy.
    const COPIED: usize = BLOCK + crate::copy::LONG_EXTENSION;

    fn model() -> Model {
        model_of(4096)
    }

    fn model_of(context: usize) -> Model {
        let root = std::env::var("OUTSHINE_MODEL")
            .unwrap_or_else(|_| "models/Muse-Glimmer-1.5-30B-NVFP4".into());
        let mut m = Model::load_with_storage(
            std::path::Path::new(&root),
            context,
            512,
            MemoryMode::Device,
        )
        .unwrap();
        m.enable_dflash().unwrap();
        m
    }

    fn chain(tokens: &[u32]) -> Tree {
        Tree::chain(tokens[0], &tokens[1..])
    }
    fn first(rows: usize) -> Vec<usize> {
        (0..rows).collect()
    }

    #[test]
    #[ignore = "needs exclusive GPU access and the target checkpoint"]
    fn sampled_verify_matches_full_vocabulary_draws() -> Result<()> {
        let mut m = model();
        let ids = prompt();
        let new = || Sampler::new(1., 0.95, 64, 0x8ebbc34a88231d65);
        let width = m.config.vocab_size;
        for n in [1, 7, 12, 16, 17, 32, COPIED] {
            let tokens = &ids[..n];
            let greedy = m.verify(&chain(tokens))?;
            m.keep(&[])?;
            let walk = m.verify_sampled(&chain(tokens), &mut new())?;
            let mut reference = new();
            let buf = &m.dflash.as_ref().unwrap().logits;
            let rows = buf.to_floats(n * width)?;
            let mut winners = m.gpu.top64(buf, width, n)?;
            for c in winners.iter_mut().flatten() {
                c.logit = m.config.softcap(c.logit);
            }
            for (&id, row) in greedy.iter().zip(rows.chunks_exact(width)) {
                assert!(row.iter().all(|&logit| logit <= row[id as usize]));
            }
            let mut draws = Vec::new();
            for row in rows.chunks_exact(width) {
                let logits: Vec<_> = row.iter().map(|&x| m.config.softcap(x)).collect();
                draws.push(reference.sample(&logits)?);
            }
            let accepted = tokens[1..]
                .iter()
                .zip(&draws)
                .take_while(|(drafted, drawn)| drafted == drawn)
                .count();
            assert_eq!(
                (walk.path, walk.next),
                (first(accepted + 1), draws[accepted])
            );
            let drawn = Tree::chain(tokens[0], &draws[..n - 1]);
            let walk = new().walk(&winners, &drawn)?;
            assert_eq!((walk.path, walk.next), (first(n), draws[n - 1]));
            m.keep(&first(accepted + 1))?;
        }
        Ok(())
    }

    /// Longer than the sliding window.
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
        let greedy = m.verify(&chain(&tokens)).unwrap();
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
    fn rejected_rows_leave_the_window_intact() {
        let mut m = model();
        let ids = prompt();
        m.prefill(&ids, &vec![None; ids.len()], || false).unwrap();
        let tokens: Vec<u32> = (3000..3016).collect();
        let greedy = m.verify(&chain(&tokens)).unwrap();
        let taps = features(&m);
        m.keep(&[]).unwrap();
        assert_eq!(m.position, ids.len());
        assert_eq!(m.verify(&chain(&tokens)).unwrap(), greedy);
        assert_eq!(features(&m), taps);
        m.keep(&first(5)).unwrap();
        assert_eq!(m.position, ids.len() + 5);
        assert!(m.keep(&[]).is_err());
    }

    /// What a sampler at temperature 1 draws from after a row.
    fn distribution(row: &[Candidate]) -> Vec<(u32, f32)> {
        let sum: f32 = row.iter().map(|c| (c.logit - row[0].logit).exp()).sum();
        row.iter()
            .map(|c| (c.id, (c.logit - row[0].logit).exp() / sum))
            .collect()
    }
    /// Total variation distance between the draws after two rows.
    fn apart(a: &[Candidate], b: &[Candidate]) -> f32 {
        let (a, b) = (distribution(a), distribution(b));
        let of = |d: &[(u32, f32)], id| d.iter().find(|x| x.0 == id).map_or(0., |x| x.1);
        let shared: f32 = a.iter().map(|&(id, p)| p.min(of(&b, id))).sum();
        1. - shared
    }
    fn mean(x: &[f32]) -> f32 {
        x.iter().sum::<f32>() / x.len() as f32
    }
    fn relative(a: &[f32], b: &[f32]) -> f32 {
        let norm = |x: &mut dyn Iterator<Item = f32>| x.map(|v| v * v).sum::<f32>().sqrt();
        norm(&mut a.iter().zip(b).map(|(x, y)| x - y)) / norm(&mut b.iter().copied())
    }
    fn root() -> String {
        std::env::var("OUTSHINE_MODEL")
            .unwrap_or_else(|_| "models/Muse-Glimmer-1.5-30B-NVFP4".into())
    }
    /// This repository's own source as tokens.
    fn source() -> Vec<u32> {
        let prompt = crate::prompt::Prompt::load(std::path::Path::new(&root())).unwrap();
        prompt
            .encode(include_str!("../../kernels/engine.cu"))
            .unwrap()
    }
    /// Three branches of different depth under the anchor, 16 rows in all,
    /// over consecutive tokens of `text`.
    fn bushy(text: &[u32]) -> Tree {
        let mut tree = Tree::new(text[0]);
        let parents = [0, 1, 0, 2, 3, 0, 4, 6, 5, 7, 9, 8, 11, 10, 13];
        for (&parent, &token) in parents.iter().zip(&text[1..]) {
            tree.push(parent, token);
        }
        tree
    }
    fn path(tree: &Tree, mut row: usize) -> Vec<usize> {
        let mut path = vec![row];
        while row != 0 {
            row = tree.parents()[row];
            path.push(row);
        }
        path.reverse();
        path
    }
    /// The tokens on `path`, then the tree's other tokens: a chain pass of the
    /// tree's size whose first rows are the path.
    fn laid_out(tree: &Tree, path: &[usize]) -> Vec<u32> {
        let rest = (0..tree.rows()).filter(|row| !path.contains(row));
        let rows = path.iter().copied().chain(rest);
        rows.map(|row| tree.tokens()[row]).collect()
    }

    /// A tree row must score as the last row of the chain of its path: it
    /// reads its ancestors and nothing else of the pass. With the same tokens
    /// in the same slots it scores to the bit alike, in a short pass too. Other
    /// slots change the order in which attention adds up the keys, which must
    /// matter less than leaving out a token.
    #[test]
    #[ignore = "needs exclusive GPU access and the target checkpoint"]
    fn tree_rows_score_as_the_chains_of_their_paths() -> Result<()> {
        let mut m = model_of(8192);
        let ids = source();
        let width = TAPS.len() * m.config.hidden_size;
        let mut sound = true;
        // Before 4,096 tokens every layer multiplies in BF16; after, global
        // attention reads its history as bytes.
        for end in [2100, 4600] {
            let start = m.position;
            m.prefill(&ids[start..end], &vec![None; end - start], || false)?;
            let tree = bushy(&ids[end..]);
            let scored = m.candidates(&tree)?;
            let taps = features(&m);
            m.keep(&[])?;
            // Another token in one row reaches that row and its descendants only.
            let mut misread = 0;
            for changed in 0..tree.rows() {
                let mut text = ids[end..].to_vec();
                text[changed] += 1;
                let other = m.candidates(&bushy(&text))?;
                m.keep(&[])?;
                misread += (0..tree.rows())
                    .filter(|&row| {
                        path(&tree, row).contains(&changed) == (other[row] == scored[row])
                    })
                    .count();
            }
            let (mut branch, mut changed, mut hidden) = (vec![], vec![], vec![]);
            let (mut in_place, mut moved, mut short) = (0, 0, 0);
            for row in 1..tree.rows() {
                let path = path(&tree, row);
                let last = path.len() - 1;
                let tokens = laid_out(&tree, &path);
                let full = m.candidates(&chain(&tokens))?;
                branch.push(apart(&scored[row], &full[last]));
                hidden.push(relative(
                    &taps[row * width..][..width],
                    &features(&m)[last * width..][..width],
                ));
                m.keep(&[])?;
                let alone = m.candidates(&chain(&tokens[..=last]))?;
                short += usize::from(alone[last] != full[last]);
                m.keep(&[])?;
                if path.iter().copied().eq(0..=last) {
                    in_place += 1;
                    moved += usize::from(scored[row] != full[last]);
                }
                if last > 1 {
                    let fewer = [&tokens[..1], &tokens[2..]].concat();
                    let other = m.candidates(&chain(&fewer))?;
                    changed.push(apart(&other[last - 1], &full[last]));
                    m.keep(&[])?;
                }
            }
            println!(
                "{end} tokens: tree row against chain row {} (most {}), taps {}, \
                 one token fewer {}; {moved} of {in_place} rows in the slots of their chain \
                 and {short} rows of short passes differ; {misread} rows read a wrong row",
                mean(&branch),
                branch.iter().copied().fold(0., f32::max),
                mean(&hidden),
                mean(&changed),
            );
            sound &= in_place > 0 && moved + short + misread == 0;
            sound &= mean(&branch) * 2. < mean(&changed);
        }
        assert!(sound);
        Ok(())
    }

    /// The rows a copy adds to a chain must score as they do in passes of a
    /// tree's rows, within what two ways of cutting a sequence into such
    /// passes differ by.
    #[test]
    #[ignore = "needs exclusive GPU access and the target checkpoint"]
    fn rows_past_a_tree_score_as_in_shorter_passes() -> Result<()> {
        let mut m = model_of(8192);
        let ids = source();
        let start = 2100;
        m.prefill(&ids[..start], &vec![None; start], || false)?;
        let tokens = &ids[start..start + COPIED];
        let long = m.candidates(&chain(tokens))?;
        m.keep(&[])?;
        let mut passes = |rows: usize| -> Result<Vec<[Candidate; VERIFY_TOP_K]>> {
            let mut scored = Vec::new();
            for pass in tokens.chunks(rows) {
                scored.extend(m.candidates(&chain(pass))?);
                m.keep(&first(pass.len()))?;
            }
            m.position = start;
            Ok(scored)
        };
        let (whole, short) = (passes(TreeRows::ROWS)?, passes(5)?);
        let apart = |rows: &[[Candidate; VERIFY_TOP_K]]| -> Vec<f32> {
            let pairs = rows.iter().zip(&whole).skip(TreeRows::ROWS);
            pairs.map(|(a, b)| apart(a, b)).collect()
        };
        let (long, short) = (mean(&apart(&long)), mean(&apart(&short)));
        println!("rows past 32 of a chain against passes of 32: {long}, passes of 5: {short}");
        assert!(long < 3. * short);
        Ok(())
    }

    /// A sequence decoded through draft trees must score as the same tokens
    /// fed in chain passes: every token was drawn after exactly the tokens
    /// before it, by the draw of its number. Passes round differently, so
    /// the bound is what two ways of cutting the sequence into chain passes
    /// differ by, in distance and in what the request's draws take. Runs as
    /// the coding server does.
    #[test]
    #[ignore = "needs exclusive GPU access and both checkpoints"]
    fn a_sequence_decoded_through_trees_scores_as_its_chain() -> Result<()> {
        use crate::draft::Draft;
        use crate::prompt::{Effort, Prompt};
        use std::path::Path;
        let root = root();
        let prompt = Prompt::load(Path::new(&root))?;
        let question = format!(
            "{}\n\nExplain step by step what this code does and how you would test it.",
            &include_str!("../../kernels/engine.cu")[..40000]
        );
        let ids = prompt.encode(&prompt.render(
            &serde_json::json!([{"role": "user", "content": question}]),
            &serde_json::Value::Null,
            Effort::High,
        )?)?;
        let media = vec![None; ids.len()];
        let mut m = model_of(196608);
        let mut draft = Draft::load(Path::new(&format!("{root}-assistant")), &m)?;
        let logits = m.prefill_observed(
            &ids,
            &media,
            || false,
            |m, rows| draft.observe_prompt(m, rows, ids.len()),
        )?;
        let new = || Sampler::new(1., 0.95, 64, 0x9e3779b97f4a7c15);
        let mut sampler = new();
        let mut tokens = vec![sampler.sample(&logits)?];
        // What the token after each one was drawn from.
        let mut drawn = Vec::new();
        let mut branched = 0;
        for _ in 0..200 {
            let tree = draft.propose(&m, *tokens.last().unwrap(), &sampler)?;
            let rows = m.candidates(&tree)?;
            let walk = sampler.walk(&rows, &tree)?;
            m.keep(&walk.path)?;
            draft.observe(&m, walk.path.len())?;
            drawn.extend(walk.path.iter().map(|&row| rows[row]));
            tokens.extend(walk.path[1..].iter().map(|&row| tree.tokens()[row]));
            tokens.push(walk.next);
            branched += usize::from(walk.path.iter().zip(0..).any(|(&row, i)| row != i));
        }
        let mut chained = |rows: usize| -> Result<Vec<[Candidate; VERIFY_TOP_K]>> {
            m.position = 0;
            m.prefill(&ids, &media, || false)?;
            let mut scored = Vec::new();
            for pass in tokens[..drawn.len()].chunks(rows) {
                scored.extend(m.candidates(&chain(pass))?);
                m.keep(&first(pass.len()))?;
            }
            Ok(scored)
        };
        let (whole, short) = (chained(16)?, chained(5)?);
        // The request's draws again, each from the row given for it.
        let redraw = |rows: &[[Candidate; VERIFY_TOP_K]]| -> Result<Vec<u32>> {
            let mut sampler = new();
            sampler.sample(&logits)?;
            rows.iter()
                .map(|row| Ok(sampler.walk(&[*row], &Tree::new(0))?.next))
                .collect()
        };
        assert_eq!(redraw(&drawn)?, tokens[1..]);
        let reference = redraw(&whole)?;
        let compare = |rows: &[[Candidate; VERIFY_TOP_K]]| -> Result<_> {
            let apart: Vec<f32> = rows.iter().zip(&whole).map(|(a, b)| apart(a, b)).collect();
            let draws = redraw(rows)?;
            let differ = draws.iter().zip(&reference).filter(|(a, b)| a != b);
            Ok((mean(&apart), differ.count()))
        };
        let (trees, tree_draws) = compare(&drawn)?;
        let (passes, pass_draws) = compare(&short)?;
        println!(
            "{} tokens in 200 passes, {branched} on a branch: trees against chain passes \
             {trees} ({tree_draws} draws differ), chain passes of 5 against 16 {passes} \
             ({pass_draws} draws differ)",
            drawn.len(),
        );
        assert!(trees < 3. * passes && tree_draws <= 3 * pass_draws + 3);
        Ok(())
    }
}

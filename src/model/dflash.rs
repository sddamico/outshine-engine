//! Target side of `DFlash` speculative decoding: tap capture for the draft and
//! batched verification of a draft tree, keeping the rows on the walked path.

use super::{Model, Next, Part, Sequence, Terms, TextConfig};
use crate::gpu::{Access, Buffer, Gpu, TreeRows, check, int};
use crate::lowbit::{HeadCopy, ScreenedHead};
use crate::sampling::{Candidate, Ranked, Sampler, VERIFY_TOP_K};
use crate::speculative::{Tree, Walk};
use anyhow::{Context, Result, ensure};
use std::ffi::c_void;

// `safe` are those that only compute a size.
unsafe extern "C" {
    safe fn gl_screen_workspace(columns: i32) -> usize;
    fn gl_screen_top64(
        head: *const ScreenedHead<'_>,
        x: *const c_void,
        columns: i32,
        error: f32,
        scores: *mut c_void,
        workspace: *mut c_void,
        host: *mut c_void,
    ) -> i32;
}

/// Decoder layers whose post-residual output feeds the `DFlash2` draft, from the
/// assistant checkpoint's `dflash_config.target_layer_ids`.
pub const TAPS: [usize; 5] = [1, 13, 25, 37, 49];
/// Most rows of a verify pass, the anchor tokens included. A tree that branches
/// takes at most `TreeRows::ROWS` of them.
pub const VERIFY_ROWS: usize = 128;
/// Code width of the copy that ranks the target's tokens, and the most by which
/// its scores miss a logit, as a share of the length of the hidden state. The
/// largest miss in 5.4 billion scores of recorded replies is 0.075.
const HEAD_BITS: i32 = 3;
const HEAD_ERROR: f32 = 0.08;

/// The 64 logits of each row, their tokens and then the limit of each row, as
/// the GPU leaves them.
struct Screened(Vec<u32>);
impl Screened {
    /// Row `row` with its logits capped.
    fn get(&self, row: usize, c: &TextConfig) -> Result<Ranked> {
        let rows = self.0.len() / (2 * VERIFY_TOP_K + 1);
        let (logits, rest) = self.0.split_at(rows * VERIFY_TOP_K);
        let (ids, limits) = rest.split_at(rows * VERIFY_TOP_K);
        let of_row = row * VERIFY_TOP_K..(row + 1) * VERIFY_TOP_K;
        let logit = |bits: u32| {
            let logit = f32::from_bits(bits);
            ensure!(logit.is_finite(), "invalid verification logits");
            Ok(c.softcap(logit))
        };
        let mut top = [Candidate::default(); VERIFY_TOP_K];
        let given = logits[of_row.clone()].iter().zip(&ids[of_row]);
        for (candidate, (&bits, &id)) in top.iter_mut().zip(given) {
            *candidate = Candidate {
                logit: logit(bits)?,
                id,
            };
        }
        Ok(Ranked {
            top,
            limit: logit(limits[row])?,
        })
    }
}

pub(super) struct Target {
    /// `[chunk rows, TAPS, hidden]` from the last batched forward pass.
    features: Buffer,
    /// Rows of the last batched forward pass.
    pub(super) rows: usize,
    logits: Buffer,
    screen: Option<Screen>,
    /// The parts of the last verify pass until `keep` settles them.
    pending: Vec<Option<Pending>>,
}
/// What `verify_sampled` scores for one conversation.
pub struct Draws<'a> {
    pub sequence: &'a mut Sequence,
    pub tree: &'a Tree,
    pub sampler: &'a mut Sampler,
}
/// Ranks tokens by a copy of the head.
struct Screen {
    copy: HeadCopy,
    workspace: Buffer,
}
#[derive(Clone, Copy)]
struct Pending {
    /// Position of the first row in its conversation, and its place in the pass.
    start: usize,
    first_row: usize,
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

pub struct Idle<'a> {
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
        let rows = self.chunk()?.rows;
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
            screen: None,
            pending: Vec::new(),
        });
        Ok(())
    }

    /// Target hidden taps `[rows, TAPS, hidden]` from the last batched forward
    /// pass, with the number of rows that pass processed.
    pub fn draft_features(&self) -> Result<(&Buffer, usize)> {
        let d = self.dflash()?;
        Ok((&d.features, d.rows))
    }
    fn dflash(&self) -> Result<&Target> {
        self.dflash.as_ref().context("DFlash not enabled")
    }

    /// Buffers of the batched pass that nothing reads once it is done, for the
    /// drafter's projections of a whole chunk of features.
    pub(crate) fn idle(&self) -> Result<Idle<'_>> {
        let a = self.chunk()?;
        Ok(Idle {
            hidden: &a.projected,
            k: &a.q,
            v: &a.gate,
            terms: Terms {
                packed: &a.up,
                scales: &a.mlp_gate,
                inverse: &a.inverse,
            },
        })
    }

    /// Fits the low-bit copy of the head that `verify_sampled` ranks tokens
    /// with, if media keep their room. Everything else that stays on the GPU
    /// must be loaded by now. Returns whether there is a copy.
    pub fn screen_head(&mut self) -> Result<bool> {
        let d = self.dflash.as_mut().context("DFlash not enabled")?;
        if d.screen.is_none()
            && let Some(copy) = HeadCopy::fit(&self.gpu, &self.head, HEAD_BITS)?
        {
            let rows = int(VERIFY_ROWS)?;
            let workspace = Buffer::new(gl_screen_workspace(rows))?;
            d.screen = Some(Screen { copy, workspace });
        }
        Ok(d.screen.is_some())
    }

    /// Runs every row of the trees up to the head in one pass and returns how many
    /// there are. `keep` then leaves only the walked path of each in its sequence.
    fn verify_hidden<'a>(
        &mut self,
        trees: impl IntoIterator<Item = (&'a mut Sequence, &'a Tree)>,
    ) -> Result<usize> {
        let (mut parts, mut pending, mut n) = (Vec::new(), Vec::new(), 0);
        for (sequence, tree) in trees {
            let (start, rows) = (sequence.position, tree.rows());
            ensure!(start + rows <= self.max_context, "context limit reached");
            let first_row = n;
            pending.push(Some(Pending {
                start,
                first_row,
                rows,
            }));
            // A chain is an ordinary chunk of consecutive tokens.
            let branches = (!tree.is_chain()).then(|| TreeRows::new(tree.parents()));
            parts.push(Part {
                sequence,
                first_row,
                ids: tree.tokens(),
                media: &[],
                tree: branches.transpose()?,
            });
            n += rows;
        }
        ensure!(
            n <= VERIFY_ROWS,
            "verify takes at most {VERIFY_ROWS} tokens"
        );
        let d = self.dflash.as_mut().context("DFlash not enabled")?;
        d.pending.clear();
        self.forward(&mut parts, Next::Logits)?;
        let d = self.dflash.as_mut().context("DFlash not enabled")?;
        d.pending = pending;
        let c = &self.config;
        let chunk = self.chunk()?;
        self.gpu.norm(
            chunk.hidden()?,
            Some(&self.final_norm),
            None,
            &chunk.normalized,
            n,
            c.hidden_size,
            c.rms_norm_eps,
            0,
        )?;
        Ok(n)
    }
    /// Logits of `n` rows of the last pass from row `first` on.
    fn verify_logits(&self, first: usize, n: usize) -> Result<()> {
        let c = &self.config;
        let d = self.dflash()?;
        self.gpu.head_rows(
            &self.head.weight,
            self.head.scales()?,
            self.head.global,
            &self.chunk()?.normalized,
            &d.logits,
            [c.vocab_size, c.hidden_size],
            first,
            n,
        )
    }

    /// Scores every row of all trees in one pass and walks each by the target's own
    /// draws.
    pub fn verify_sampled(&mut self, parts: &mut [Draws<'_>]) -> Result<Vec<Walk>> {
        let trees = parts.iter_mut().map(|p| (&mut *p.sequence, p.tree));
        let n = self.verify_hidden(trees)?;
        let screen = self.dflash()?.screen.as_ref();
        let screened = screen.map(|s| self.screened(s, n)).transpose()?;
        let ranked = match screened {
            Some(_) => Vec::new(),
            None => self.ranked(0, n)?,
        };
        let mut first = 0;
        let walk = |p: &mut Draws<'_>| {
            let row = |row| match &screened {
                Some(rows) => rows.get(first + row, &self.config),
                None => Ok(ranked[first + row]),
            };
            let exact = |row| Ok(self.ranked(first + row, 1)?[0]);
            let walk = p.sampler.walk(p.tree, row, exact);
            first += p.tree.rows();
            walk
        };
        parts.iter_mut().map(walk).collect()
    }

    /// The likeliest next tokens after `n` rows of the last pass from row
    /// `first` on, with their capped logits.
    fn ranked(&self, first: usize, n: usize) -> Result<Vec<Ranked>> {
        self.verify_logits(first, n)?;
        let logits = &self.dflash()?.logits;
        let rows = self.gpu.top64(logits, self.config.vocab_size, n)?;
        let capped = |c: Candidate| Candidate {
            logit: self.config.softcap(c.logit),
            ..c
        };
        Ok(rows.iter().map(|row| row.map(capped).into()).collect())
    }

    /// Ranks tokens after the first `n` rows of the last pass by the head's copy.
    fn screened(&self, screen: &Screen, n: usize) -> Result<Screened> {
        let d = self.dflash()?;
        ensure!(n <= VERIFY_ROWS, "more rows than a verify pass has");
        let head = ScreenedHead::new(&self.head, Some(&screen.copy), self.config.vocab_size)?;
        let normalized = self.chunk()?.normalized.at(0, n * self.head.cols)?;
        // Floats for the 32 rows that the kernel takes at a time.
        let scores = d.logits.at(0, 2 * 32 * self.head.rows)?;
        let (columns, workspace) = (int(n)?, screen.workspace.p());
        let mut rows = Screened(vec![0; n * (2 * VERIFY_TOP_K + 1)]);
        let host = rows.0.as_mut_ptr().cast();
        // SAFETY: `at` checked the rows and the scores. The workspace was made for
        // `VERIFY_ROWS` rows, and the host gets 64 logits, 64 ids and a limit for each.
        check(unsafe {
            gl_screen_top64(
                &raw const head,
                normalized,
                columns,
                HEAD_ERROR,
                scores,
                workspace,
                host,
            )
        })?;
        Ok(rows)
    }

    /// The target's greedy next token after each row of the tree.
    #[cfg(test)]
    pub fn verify(&mut self, s: &mut Sequence, tree: &Tree) -> Result<Vec<u32>> {
        self.verify_hidden([(s, tree)])?;
        let greedy = |row| {
            let walk = Sampler::new(0., 1., 1, 1).walk(&Tree::new(0), |_| Ok(row), |_| Ok(row))?;
            Ok(walk.next)
        };
        self.ranked(0, tree.rows())?
            .into_iter()
            .map(greedy)
            .collect()
    }

    /// Scores `ids` as `Model::score` does, in verification passes of `rows`.
    pub fn score_verified(
        &mut self,
        s: &mut Sequence,
        ids: &[u32],
        rows: usize,
    ) -> Result<Vec<(f64, usize)>> {
        let mut scores = Vec::new();
        for first in (0..ids.len() - 1).step_by(rows) {
            let next = &ids[first + 1..(first + 1 + rows).min(ids.len())];
            let n = next.len();
            self.verify_hidden([(&mut *s, &Tree::chain(ids[first], &next[..n - 1]))])?;
            self.verify_logits(0, n)?;
            let c = &self.config;
            let logits = self.dflash()?.logits.to_floats(n * c.vocab_size)?;
            scores.extend(super::score_rows(c, &logits, c.vocab_size, next)?);
            self.keep(s, 0, &(0..n).collect::<Vec<_>>())?;
        }
        Ok(scores)
    }

    /// Keeps rows `path` of part `part` of the last verify pass, in order, as its
    /// sequence `s`: their keys, values and taps move to the front of the part,
    /// whose place in the pass this returns. The other rows only overwrote keys that
    /// had already left the window.
    pub fn keep(&mut self, s: &mut Sequence, part: usize, path: &[usize]) -> Result<usize> {
        let chunk = self.chunk()?.rows;
        let d = self.dflash.as_mut().context("DFlash not enabled")?;
        let p = d.pending.get_mut(part).and_then(Option::take);
        let p = p.context("keep without verify")?;
        ensure!(s.position == p.start + p.rows, "not the verified sequence");
        ensure!(
            path.last().is_none_or(|&row| row < p.rows),
            "kept more rows than verified"
        );
        if path.iter().zip(0..).any(|(&row, i)| row != i) {
            let c = &self.config;
            let rings = s.ring_kv(Access::WriteFrom(p.start));
            let rings: Vec<_> = rings.map(|r| (r.buffer, r.slots)).collect();
            let width = c.num_key_value_heads * c.head_dim;
            self.gpu.keep_rows(&rings, p.start, width, path)?;
            let taps = TAPS.len() * c.hidden_size;
            self.gpu
                .keep_rows(&[(&d.features, chunk)], p.first_row, taps, path)?;
        }
        s.position = p.start + path.len();
        Ok(p.first_row)
    }
}

/// GPU tests: `cargo test --release dflash -- --ignored`, with `OUTSHINE_MODEL`
/// pointing at the target checkpoint.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::PagePool;
    use crate::model::MemoryMode;
    use crate::sampling::Sampler;
    use crate::speculative::BLOCK;

    /// Rows of a chain tree with the longest copy.
    const COPIED: usize = BLOCK + crate::copy::LONG_EXTENSION;

    fn model() -> (Model, Sequence) {
        model_of(4096)
    }

    fn model_of(context: usize) -> (Model, Sequence) {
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
        let s = m.sequence(&PagePool::new(context).unwrap()).unwrap();
        (m, s)
    }

    /// The 64 likeliest next tokens after each row of the tree.
    fn candidates(
        m: &mut Model,
        s: &mut Sequence,
        tree: &Tree,
    ) -> Result<Vec<[Candidate; VERIFY_TOP_K]>> {
        m.verify_hidden([(s, tree)])?;
        Ok(m.ranked(0, tree.rows())?.iter().map(|r| r.top).collect())
    }
    fn walk_exact(
        sampler: &mut Sampler,
        tree: &Tree,
        rows: &[[Candidate; VERIFY_TOP_K]],
    ) -> Result<Walk> {
        let ranked = |row: usize| Ok(rows[row].into());
        sampler.walk(tree, ranked, |_| anyhow::bail!("the rows are exact"))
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
        let (mut m, mut s) = model();
        let ids = prompt();
        let new = || Sampler::new(1., 0.95, 64, 0x8ebb_c34a_8823_1d65);
        let width = m.config.vocab_size;
        for n in [1, 7, 12, 16, 17, 32, COPIED] {
            let tokens = &ids[..n];
            let greedy = m.verify(&mut s, &chain(tokens))?;
            m.keep(&mut s, 0, &[])?;
            let tree = chain(tokens);
            let (sequence, sampler) = (&mut s, &mut new());
            let mut parts = [Draws {
                sequence,
                tree: &tree,
                sampler,
            }];
            let walk = m.verify_sampled(&mut parts)?.remove(0);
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
            let walk = walk_exact(&mut new(), &drawn, &winners)?;
            assert_eq!((walk.path, walk.next), (first(n), draws[n - 1]));
            m.keep(&mut s, 0, &first(accepted + 1))?;
        }
        Ok(())
    }

    /// Longer than the sliding window.
    fn prompt() -> Vec<u32> {
        (0..2100u32).map(|i| 1000 + i * 7919 % 50000).collect()
    }
    fn features(m: &Model) -> Vec<f32> {
        let (buffer, rows) = m.draft_features().unwrap();
        buffer
            .to_floats(rows * TAPS.len() * m.config.hidden_size)
            .unwrap()
    }

    #[test]
    #[ignore = "needs GPU and checkpoint"]
    fn observed_prefill_reports_each_chunk_with_its_taps() {
        let (mut m, mut s) = model();
        let ids = prompt();
        let mut seen = Vec::new();
        m.prefill_observed(
            &mut s,
            &ids,
            &vec![None; ids.len()],
            || false,
            |m, s, rows| {
                assert_eq!(m.draft_features()?.1, rows);
                let f = features(m);
                let hidden = m.config.hidden_size;
                assert!(f.iter().all(|v| v.is_finite()));
                // Each tap is a distinct layer's output, not one copy repeated.
                assert_ne!(
                    f[..hidden],
                    f[(TAPS.len() - 1) * hidden..TAPS.len() * hidden]
                );
                seen.push((s.position, rows));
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
    fn a_pass_without_outputs_leaves_what_later_passes_read() -> Result<()> {
        // A few rows take other kernels, and the third pass starts inside a tile.
        const PASSES: [usize; 5] = [512, 9, 512, 300, 200];
        let (mut m, mut s) = model();
        let ids = prompt();
        let drafts: Vec<u32> = (2000..2031).collect();
        let mut after = |next| -> Result<_> {
            s.position = 0;
            let mut left = ids.as_slice();
            for (i, rows) in PASSES.into_iter().enumerate() {
                let (tokens, rest) = left.split_at(rows);
                let last = i + 1 == PASSES.len();
                let next = if last { Next::Logits } else { next };
                m.read(&mut s, tokens, &vec![None; rows], next)?;
                assert_eq!(m.last_logits(rows).is_ok(), next == Next::Logits);
                left = rest;
            }
            let logits = m.last_logits(PASSES[PASSES.len() - 1])?;
            let verified = candidates(&mut m, &mut s, &Tree::chain(1999, &drafts))?;
            m.keep(&mut s, 0, &[])?;
            Ok((logits, verified))
        };
        let expected = after(Next::Logits)?;
        assert!(after(Next::Tokens)? == expected, "the outputs differ");
        Ok(())
    }

    #[test]
    #[ignore = "needs GPU and checkpoint"]
    fn verify_head_matches_decode_head() {
        let (mut m, mut s) = model();
        let ids = prompt();
        let logits = m
            .prefill(&mut s, &ids, &vec![None; ids.len()], || false)
            .unwrap();
        let first = Sampler::new(0., 1., 1, 1).sample(&logits).unwrap();
        let tokens: Vec<u32> = std::iter::once(first).chain(2000..2015).collect();
        let greedy = m.verify(&mut s, &chain(&tokens)).unwrap();
        assert_eq!(s.position, ids.len() + tokens.len());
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
        let (mut m, mut s) = model();
        let ids = prompt();
        m.prefill(&mut s, &ids, &vec![None; ids.len()], || false)
            .unwrap();
        let tokens: Vec<u32> = (3000..3016).collect();
        let greedy = m.verify(&mut s, &chain(&tokens)).unwrap();
        let taps = features(&m);
        m.keep(&mut s, 0, &[]).unwrap();
        assert_eq!(s.position, ids.len());
        assert_eq!(m.verify(&mut s, &chain(&tokens)).unwrap(), greedy);
        assert_eq!(features(&m), taps);
        m.keep(&mut s, 0, &first(5)).unwrap();
        assert_eq!(s.position, ids.len() + 5);
        assert!(m.keep(&mut s, 0, &[]).is_err());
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
        let (mut m, mut s) = model_of(8192);
        let ids = source();
        let width = TAPS.len() * m.config.hidden_size;
        let mut sound = true;
        // Before 4,096 tokens every layer multiplies in BF16; after, global
        // attention reads its history as bytes.
        for end in [2100, 4600] {
            let start = s.position;
            m.prefill(&mut s, &ids[start..end], &vec![None; end - start], || false)?;
            let tree = bushy(&ids[end..]);
            let scored = candidates(&mut m, &mut s, &tree)?;
            let taps = features(&m);
            m.keep(&mut s, 0, &[])?;
            // Another token in one row reaches that row and its descendants only.
            let mut misread = 0;
            for changed in 0..tree.rows() {
                let mut text = ids[end..].to_vec();
                text[changed] += 1;
                let other = candidates(&mut m, &mut s, &bushy(&text))?;
                m.keep(&mut s, 0, &[])?;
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
                let full = candidates(&mut m, &mut s, &chain(&tokens))?;
                branch.push(apart(&scored[row], &full[last]));
                hidden.push(relative(
                    &taps[row * width..][..width],
                    &features(&m)[last * width..][..width],
                ));
                m.keep(&mut s, 0, &[])?;
                let alone = candidates(&mut m, &mut s, &chain(&tokens[..=last]))?;
                short += usize::from(alone[last] != full[last]);
                m.keep(&mut s, 0, &[])?;
                if path.iter().copied().eq(0..=last) {
                    in_place += 1;
                    moved += usize::from(scored[row] != full[last]);
                }
                if last > 1 {
                    let fewer = [&tokens[..1], &tokens[2..]].concat();
                    let other = candidates(&mut m, &mut s, &chain(&fewer))?;
                    changed.push(apart(&other[last - 1], &full[last]));
                    m.keep(&mut s, 0, &[])?;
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

    /// What the rows of a conversation score, and what it keeps of them, must not depend
    /// on the conversations beside it or its place among them, and must be what a pass of
    /// its own gives but for rounding, as that one takes other kernels.
    #[test]
    #[ignore = "needs exclusive GPU access and the target checkpoint"]
    fn conversations_in_one_pass_score_as_alone() -> Result<()> {
        let (mut m, _) = model_of(8192);
        let pool = PagePool::new(4 * 8192)?;
        let ids = source();
        let tree = |start: usize| {
            let mut tree = bushy(&ids[start..]);
            tree.extend(&ids[start + 16..start + 32]);
            (start, tree)
        };
        let trees = [2100, 700, 4600, 90].map(tree);
        let kept: [&[usize]; 4] = [&[0, 3, 7], &[0, 2], &[], &[0, 1, 3]];
        // The likeliest tokens and the taps of two rounds, the second of which reads what
        // the first one kept.
        let mut run = |groups: &[&[usize]]| -> Result<Vec<_>> {
            let mut results = vec![Vec::new(); trees.len()];
            for group in groups {
                let mut sequences = Vec::new();
                for &i in *group {
                    let mut s = m.sequence(&pool)?;
                    let tokens = trees[i].0;
                    m.prefill(&mut s, &ids[..tokens], &vec![None; tokens], || false)?;
                    sequences.push(s);
                }
                for _ in 0..2 {
                    let parts = sequences.iter_mut().zip(*group);
                    let rows = m.verify_hidden(parts.map(|(s, &i)| (s, &trees[i].1)))?;
                    let ranked = m.ranked(0, rows)?;
                    let width = TAPS.len() * m.config.hidden_size;
                    let taps = features(&m);
                    for (part, (s, &i)) in sequences.iter_mut().zip(*group).enumerate() {
                        let first = m.keep(s, part, kept[i])?;
                        let own = first..first + trees[i].1.rows();
                        let top: Vec<_> = ranked[own.clone()].iter().map(|r| r.top).collect();
                        let moved = features(&m)[first * width..][..kept[i].len() * width].to_vec();
                        let taps = taps[own.start * width..own.end * width].to_vec();
                        results[i].push((s.position, top, taps, moved));
                    }
                }
            }
            Ok(results)
        };
        let together = run(&[&[0, 1, 2, 3]])?;
        assert!(run(&[&[2, 0, 3, 1]])? == together, "the order counts");
        let alone = run(&[&[0], &[1], &[2], &[3]])?;
        for (i, (alone, together)) in alone.iter().zip(&together).enumerate() {
            for (alone, together) in alone.iter().zip(together) {
                let rows = alone.1.iter().zip(&together.1);
                let error = mean(&rows.map(|(a, b)| apart(a, b)).collect::<Vec<_>>());
                assert!(alone.0 == together.0 && error < 0.2, "{i} is {error} off");
            }
        }
        Ok(())
    }

    /// Above a row's limit the head's copy must rank the tokens the head ranks,
    /// and few draws may need the head.
    #[test]
    #[ignore = "needs exclusive GPU access and the target checkpoint"]
    fn the_copy_of_the_head_ranks_as_the_head_above_its_limits() -> Result<()> {
        let (mut m, mut s) = model_of(8192);
        m.screen_head()?;
        let ids = source();
        let start = 2100;
        m.prefill(&mut s, &ids[..start], &vec![None; start], || false)?;
        let mut open = [0; 2];
        for pass in ids[start..start + 20 * COPIED].chunks(COPIED) {
            m.verify_hidden([(&mut s, &chain(pass))])?;
            let screen = m.dflash.as_ref().unwrap().screen.as_ref();
            let rows = m.screened(screen.context("no room for the copy")?, COPIED)?;
            let rows = (0..COPIED).map(|row| rows.get(row, &m.config));
            let rows = rows.collect::<Result<Vec<_>>>()?;
            for (row, exact) in rows.iter().zip(m.ranked(0, COPIED)?) {
                // The two sum in different orders, which may round to neighbours.
                let step = |logit: f32| logit.abs() / 128.;
                for c in exact
                    .top
                    .iter()
                    .filter(|c| c.logit > row.limit + step(c.logit))
                {
                    let listed = row.top.iter().find(|l| l.id == c.id);
                    let listed = listed.with_context(|| format!("{c:?} is not listed"))?;
                    assert!((listed.logit - c.logit).abs() <= step(c.logit));
                }
            }
            for (open, temperature) in open.iter_mut().zip([0., 1.]) {
                let mut sampler = Sampler::new(temperature, 0.95, 64, 1);
                let opened = std::cell::Cell::new(0);
                for row in &rows {
                    sampler.walk(
                        &Tree::new(0),
                        |_| Ok(*row),
                        |_| {
                            opened.set(opened.get() + 1);
                            Ok(m.ranked(0, 1)?[0])
                        },
                    )?;
                }
                *open += opened.get();
            }
            m.keep(&mut s, 0, &first(pass.len()))?;
        }
        println!(
            "of {} draws the copy leaves {open:?} open, greedy and sampled",
            20 * COPIED
        );
        assert!(open[0] == 0 && open[1] * 20 < 20 * COPIED);
        Ok(())
    }

    /// The rows a copy adds to a chain must score as they do in passes of a
    /// tree's rows, within what two ways of cutting a sequence into such
    /// passes differ by.
    #[test]
    #[ignore = "needs exclusive GPU access and the target checkpoint"]
    fn rows_past_a_tree_score_as_in_shorter_passes() -> Result<()> {
        let (mut m, mut s) = model_of(8192);
        let ids = source();
        let start = 2100;
        m.prefill(&mut s, &ids[..start], &vec![None; start], || false)?;
        let tokens = &ids[start..start + COPIED];
        let long = candidates(&mut m, &mut s, &chain(tokens))?;
        m.keep(&mut s, 0, &[])?;
        let mut passes = |rows: usize| -> Result<Vec<[Candidate; VERIFY_TOP_K]>> {
            let mut scored = Vec::new();
            for pass in tokens.chunks(rows) {
                scored.extend(candidates(&mut m, &mut s, &chain(pass))?);
                m.keep(&mut s, 0, &first(pass.len()))?;
            }
            s.position = start;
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
        use crate::draft::{Anchor, Draft};
        use crate::prompt::{Effort, Prompt};
        use std::path::Path;
        let root = root();
        let prompt = Prompt::load(Path::new(&root))?;
        let question = format!(
            "{}\n\nExplain step by step what this code does and how you would test it.",
            include_str!("../../kernels/engine.cu").split_at(40_000).0
        );
        let ids = prompt.encode(&prompt.render(
            &serde_json::json!([{"role": "user", "content": question}]),
            &serde_json::Value::Null,
            Effort::High,
        )?)?;
        let media = vec![None; ids.len()];
        let (mut m, mut s) = model_of(196_608);
        let draft = Draft::load(Path::new(&format!("{root}-assistant")), &m)?;
        let mut context = draft.context()?;
        let logits = m.prefill_observed(
            &mut s,
            &ids,
            &media,
            || false,
            |m, s, rows| draft.observe_prompt(&mut context, m, s.position, rows, ids.len()),
        )?;
        let new = || Sampler::new(1., 0.95, 64, 0x9e37_79b9_7f4a_7c15);
        let mut sampler = new();
        let mut tokens = vec![sampler.sample(&logits)?];
        // What the token after each one was drawn from.
        let mut drawn = Vec::new();
        let mut branched = 0;
        for _ in 0..200 {
            let tree = draft
                .propose(
                    &m,
                    &[Anchor {
                        context: &context,
                        position: s.position,
                        token: *tokens.last().unwrap(),
                        sampler: &sampler,
                    }],
                )?
                .remove(0);
            let rows = candidates(&mut m, &mut s, &tree)?;
            let walk = walk_exact(&mut sampler, &tree, &rows)?;
            m.keep(&mut s, 0, &walk.path)?;
            draft.observe(&mut context, &m, s.position, 0, walk.path.len())?;
            drawn.extend(walk.path.iter().map(|&row| rows[row]));
            tokens.extend(walk.path[1..].iter().map(|&row| tree.tokens()[row]));
            tokens.push(walk.next);
            branched += usize::from(walk.path.iter().zip(0..).any(|(&row, i)| row != i));
        }
        let mut chained = |rows: usize| -> Result<Vec<[Candidate; VERIFY_TOP_K]>> {
            s.position = 0;
            m.prefill(&mut s, &ids, &media, || false)?;
            let mut scored = Vec::new();
            for pass in tokens[..drawn.len()].chunks(rows) {
                scored.extend(candidates(&mut m, &mut s, &chain(pass))?);
                m.keep(&mut s, 0, &first(pass.len()))?;
            }
            Ok(scored)
        };
        let (whole, short) = (chained(16)?, chained(5)?);
        // The request's draws again, each from the row given for it.
        let redraw = |rows: &[[Candidate; VERIFY_TOP_K]]| -> Result<Vec<u32>> {
            let mut sampler = new();
            sampler.sample(&logits)?;
            rows.iter()
                .map(|row| Ok(walk_exact(&mut sampler, &Tree::new(0), &[*row])?.next))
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

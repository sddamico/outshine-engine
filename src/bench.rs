//! Offline prefill benchmark on real text. Reports cold prefill at depth,
//! short follow-up prompts on a long history, time per operation, and the
//! negative log-likelihood of the text itself, which catches kernels that are
//! fast because they are wrong.

use crate::{
    copy::Text,
    draft::Draft,
    gpu::PagePool,
    model::{Draws, Model, Sequence},
    prompt::Prompt,
    sampling::Sampler,
    speculative::{self, Lane, Reply, Tree},
};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{path::Path, time::Instant};

const SUFFIXES: [usize; 4] = [16, 64, 400, 1024];
/// Score one row in this many. A row costs a full vocabulary download.
const SCORE_STRIDE: usize = 8;
const PASS_ROWS: [usize; 13] = [1, 4, 8, 12, 16, 20, 24, 28, 32, 48, 64, 96, 128];
/// Rows of the passes that score the text.
const SCORED_ROWS: [usize; 3] = [16, 32, 128];
/// Rows of the branching trees whose passes are timed.
const TREE_ROWS: [usize; 4] = [16, 20, 24, 32];
const PASS_SAMPLES: usize = 12;
const ROUND_TOKENS: usize = 300;
const VERIFIED_TOKENS: usize = 4096;
/// Tokens before the first rounds, which load kernels and are not reported.
const WARM_UP: usize = 1024;

fn milliseconds(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1e3
}

pub struct Options {
    pub depths: Vec<usize>,
    pub score: usize,
    pub profile: bool,
}

pub fn run(root: &Path, text: &Path, chunk: usize, options: &Options) -> Result<()> {
    let prompt = Prompt::load(root)?;
    let ids = prompt.encode(&std::fs::read_to_string(text)?)?;
    let deepest = *options.depths.iter().max().context("no depths")?;
    let margin = SUFFIXES[SUFFIXES.len() - 1];
    ensure!(
        ids.len() >= (deepest + margin).max(options.score + 1),
        "text has {} tokens, too few for depth {deepest}",
        ids.len()
    );
    let mut model = Model::load(root, deepest + 2 * margin, chunk)?;
    let mut s = model.sequence(&PagePool::new(model.max_context)?)?;
    // cuBLAS plans and first touches stay out of the measurement.
    model.prefill(&mut s, &ids[..2 * chunk], &vec![None; 2 * chunk], || false)?;
    let mut depths = options.depths.clone();
    depths.sort_unstable();
    let mut cold = Vec::new();
    let mut warm = Vec::new();
    s.position = 0;
    let mut elapsed = 0.;
    for &depth in &depths {
        let start = s.position;
        let started = Instant::now();
        model.prefill(
            &mut s,
            &ids[start..depth],
            &vec![None; depth - start],
            || false,
        )?;
        elapsed += milliseconds(started);
        cold.push(json!({"tokens": depth, "ms": elapsed}));
        for n in SUFFIXES {
            let mut samples = Vec::new();
            for _ in 0..5 {
                // The rings lose rows the suffix displaced. Timing is
                // unaffected, and each cold segment only needs plausible keys.
                s.position = depth;
                let started = Instant::now();
                model.prefill(&mut s, &ids[depth..depth + n], &vec![None; n], || false)?;
                samples.push(milliseconds(started));
            }
            samples.sort_by(f64::total_cmp);
            warm.push(json!({"depth": depth, "tokens": n, "ms": samples[2]}));
        }
        s.position = depth;
    }
    let mut report = json!({"chunk": chunk, "cold": cold, "warm": warm});
    if options.score > 0 {
        s.position = 0;
        report["score"] = scored(&model.score(&mut s, &ids[..options.score + 1], SCORE_STRIDE)?);
    }
    if options.profile {
        s.position = 0;
        model.prefill(&mut s, &ids[..deepest], &vec![None; deepest], || false)?;
        for n in [chunk, 400, 64] {
            s.position = deepest;
            model.gpu.start_profile()?;
            model.prefill(&mut s, &ids[deepest..deepest + n], &vec![None; n], || false)?;
            report[format!("profile_{n}")] = json!(model.gpu.finish_profile());
        }
    }
    println!("{report}");
    Ok(())
}

fn scored(rows: &[(f64, usize)]) -> serde_json::Value {
    let nll: Vec<f64> = rows.iter().map(|&(nll, _)| nll).collect();
    json!({
        "rows": nll.len(),
        "mean_nll": nll.iter().sum::<f64>() / nll.len() as f64,
        "nll": nll,
        "top1": rows.iter().map(|&(_, id)| id).collect::<Vec<_>>(),
    })
}

fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

/// Times plain decode steps, verify passes by row count and whole speculative
/// rounds after `depths` tokens of the text, and scores the text after the last
/// of them in verify passes of 16 and of 32 rows.
pub fn rounds(
    root: &Path,
    draft_root: &Path,
    text: &Path,
    chunk: usize,
    depths: &[usize],
) -> Result<()> {
    let ids = Prompt::load(root)?.encode(&std::fs::read_to_string(text)?)?;
    let deepest = *depths.iter().max().context("no depths")?;
    ensure!(
        ids.len() > deepest + VERIFIED_TOKENS,
        "text has {} tokens, too few for depth {deepest}",
        ids.len()
    );
    let sampler = || Sampler::new(1., 0.95, 64, 0x8ebb_c34a_8823_1d65);
    let verify = |model: &mut Model, sequence: &mut Sequence, tree: &Tree| {
        model.verify_sampled(&mut [Draws {
            sequence,
            tree,
            sampler: &mut sampler(),
        }])
    };
    let mut model = Model::load(root, deepest + VERIFIED_TOKENS + chunk, chunk)?;
    model.enable_dflash()?;
    let mut draft = Draft::load(draft_root, &model)?;
    let mut s = model.sequence(&PagePool::new(model.max_context)?)?;
    let mut context = draft.context()?;
    draft.screen_head(&model)?;
    model.screen_head()?;
    let mut report = Vec::new();
    for &depth in [WARM_UP].iter().chain(depths) {
        s.position = 0;
        let logits = model.prefill_observed(
            &mut s,
            &ids[..depth],
            &vec![None; depth],
            || false,
            |model, s, rows| draft.observe_prompt(&mut context, model, s.position, rows, depth),
        )?;
        let mut passes = Vec::new();
        for rows in PASS_ROWS {
            let chain = Tree::chain(ids[depth], &ids[depth + 1..depth + rows]);
            let mut samples = Vec::new();
            for _ in 0..PASS_SAMPLES {
                let started = Instant::now();
                verify(&mut model, &mut s, &chain)?;
                samples.push(milliseconds(started));
                model.keep(&mut s, 0, &[])?;
            }
            passes.push(json!({"rows": rows, "ms": median(samples)}));
        }
        let mut trees = Vec::new();
        for rows in TREE_ROWS {
            // Two drafts follow each row, as far as the rows go.
            let mut tree = Tree::new(ids[depth]);
            for row in 1..rows {
                tree.push((row - 1) / 2, ids[depth + row]);
            }
            let mut samples = Vec::new();
            for _ in 0..PASS_SAMPLES {
                let started = Instant::now();
                verify(&mut model, &mut s, &tree)?;
                samples.push(milliseconds(started));
                model.keep(&mut s, 0, &[])?;
            }
            trees.push(json!({"rows": rows, "ms": median(samples)}));
        }
        let mut plain = Vec::new();
        for _ in 0..PASS_SAMPLES {
            let started = Instant::now();
            model.step(&mut s, ids[depth], None, false)?;
            model.gpu.sync()?;
            plain.push(milliseconds(started));
            s.position = depth;
        }
        let mut sampler = sampler();
        let first = sampler.sample(&logits)?;
        let mut text = Text::default();
        text.resume(&ids[..depth]);
        let started = Instant::now();
        let mut reply = Reply::new(text, ROUND_TOKENS);
        let mut end = reply.emit(first, &mut |_| Ok(false))?;
        while end.is_none() {
            let lane = Lane {
                sequence: &mut s,
                context: &mut context,
                reply: &mut reply,
                sampler: &mut sampler,
            };
            let rounds = speculative::round(&mut model, &draft, &mut [lane])?;
            for (round, walk) in &rounds {
                end = reply.advance(round, walk, |_| Ok(false))?;
            }
        }
        let stats = reply.stats;
        let elapsed = milliseconds(started);
        let rounds = stats.verifies as f64;
        report.push(json!({
            "tokens": depth,
            "plain_ms": median(plain),
            "pass_ms": passes,
            "tree_ms": trees,
            "tokens_per_verify": stats.tokens_per_verify(),
            "rounds": stats.verifies,
            "copied": stats.copied,
            "copies_accepted": stats.copies_accepted,
            "round_ms": elapsed / rounds,
            "verify_ms": stats.verify_seconds * 1e3 / rounds,
            "draft_ms": stats.draft_seconds * 1e3 / rounds,
        }));
    }
    report.remove(0);
    let mut scores = Vec::new();
    for rows in SCORED_ROWS {
        s.position = 0;
        model.prefill(&mut s, &ids[..deepest], &vec![None; deepest], || false)?;
        let score =
            model.score_verified(&mut s, &ids[deepest..=deepest + VERIFIED_TOKENS], rows)?;
        scores.push(json!({"rows": rows, "score": scored(&score)}));
    }
    println!("{}", json!({"rounds": report, "scores": scores}));
    Ok(())
}

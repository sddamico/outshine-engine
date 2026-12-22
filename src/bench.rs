//! Offline prefill benchmark on real text. Reports cold prefill at depth,
//! short follow-up prompts on a long history, time per operation, and the
//! negative log-likelihood of the text itself, which catches kernels that are
//! fast because they are wrong.

use crate::{model::Model, prompt::Prompt};
use anyhow::{Context, Result, ensure};
use serde_json::json;
use std::{path::Path, time::Instant};

const SUFFIXES: [usize; 4] = [16, 64, 400, 1024];
/// Score one row in this many. A row costs a full vocabulary download.
const SCORE_STRIDE: usize = 8;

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
    // cuBLAS plans and first touches stay out of the measurement.
    model.prefill(&ids[..2 * chunk], &vec![None; 2 * chunk], || false)?;
    let mut depths = options.depths.clone();
    depths.sort_unstable();
    let mut cold = Vec::new();
    let mut warm = Vec::new();
    model.position = 0;
    let mut elapsed = 0.;
    for &depth in &depths {
        let start = model.position;
        let started = Instant::now();
        model.prefill(&ids[start..depth], &vec![None; depth - start], || false)?;
        elapsed += milliseconds(started);
        cold.push(json!({"tokens": depth, "ms": elapsed}));
        for n in SUFFIXES {
            let mut samples = Vec::new();
            for _ in 0..5 {
                // The rings lose rows the suffix displaced. Timing is
                // unaffected, and each cold segment only needs plausible keys.
                model.position = depth;
                let started = Instant::now();
                model.prefill(&ids[depth..depth + n], &vec![None; n], || false)?;
                samples.push(milliseconds(started));
            }
            samples.sort_by(f64::total_cmp);
            warm.push(json!({"depth": depth, "tokens": n, "ms": samples[2]}));
        }
        model.position = depth;
    }
    let mut report = json!({"chunk": chunk, "cold": cold, "warm": warm});
    if options.score > 0 {
        model.position = 0;
        let score = model.score(&ids[..options.score + 1], SCORE_STRIDE)?;
        let nll: Vec<f64> = score.iter().map(|&(nll, _)| nll).collect();
        report["score"] = json!({
            "rows": nll.len(),
            "mean_nll": nll.iter().sum::<f64>() / nll.len() as f64,
            "nll": nll,
            "top1": score.iter().map(|&(_, id)| id).collect::<Vec<_>>(),
        });
    }
    if options.profile {
        model.position = 0;
        model.prefill(&ids[..deepest], &vec![None; deepest], || false)?;
        for n in [chunk, 400, 64] {
            model.position = deepest;
            model.gpu.start_profile()?;
            model.prefill(&ids[deepest..deepest + n], &vec![None; n], || false)?;
            report[format!("profile_{n}")] = json!(model.gpu.finish_profile());
        }
    }
    println!("{report}");
    Ok(())
}

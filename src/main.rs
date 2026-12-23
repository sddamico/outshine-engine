mod bench;
mod cache;
mod checkpoint;
mod copy;
mod draft;
mod engine;
mod gpu;
mod lowbit;
mod messages;
mod model;
mod prompt;
mod reasoning;
mod responses;
mod sampling;
mod server;
mod slot;
mod speculative;
#[cfg(test)]
mod tests;
mod video;
mod vision;

/// Prompt tokens per batched prefill pass. `OUTSHINE_PREFILL_CHUNK=1` restores
/// token-by-token prefill for A/B comparison.
fn prefill_chunk() -> anyhow::Result<usize> {
    Ok(std::env::var("OUTSHINE_PREFILL_CHUNK")
        .ok()
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(1536))
}

/// Directory of the DFlash2 assistant checkpoint. When set, greedy requests
/// and sampled ones with `top_k` up to 64 decode speculatively against it.
fn dflash_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("OUTSHINE_DFLASH_DIR").map(Into::into)
}

/// `OUTSHINE_SEED` seeds the sampler of the first request and one more for
/// each request after it, for repeatable comparisons.
fn seed() -> anyhow::Result<Option<u64>> {
    Ok(std::env::var("OUTSHINE_SEED")
        .ok()
        .map(|v| v.parse())
        .transpose()?)
}

fn memory_mode() -> anyhow::Result<model::MemoryMode> {
    match std::env::var("OUTSHINE_LOW_VRAM").as_deref() {
        Ok("1") => Ok(model::MemoryMode::LowVram),
        Ok("embeddings") => Ok(model::MemoryMode::MappedEmbeddings),
        Err(std::env::VarError::NotPresent) | Ok("0") => Ok(model::MemoryMode::Device),
        _ => anyhow::bail!("OUTSHINE_LOW_VRAM must be 0, 1 or embeddings"),
    }
}

fn default_temperature() -> anyhow::Result<f32> {
    let value = match std::env::var("OUTSHINE_DEFAULT_TEMPERATURE") {
        Ok(s) => s.parse()?,
        Err(std::env::VarError::NotPresent) => 1.,
        Err(e) => return Err(e.into()),
    };
    messages::validate_temperature(value)
}

fn reasoning_guard() -> anyhow::Result<bool> {
    match std::env::var("OUTSHINE_REASONING_GUARD").as_deref() {
        Ok("1") => Ok(true),
        Ok("0") | Err(std::env::VarError::NotPresent) => Ok(false),
        _ => anyhow::bail!("OUTSHINE_REASONING_GUARD must be 0 or 1"),
    }
}

/// Pinned host memory for conversations displaced from the GPU, in bytes.
fn host_cache() -> anyhow::Result<usize> {
    let mebibytes: usize = std::env::var("OUTSHINE_HOST_CACHE_MIB")
        .ok()
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(8192);
    Ok(mebibytes << 20)
}

/// Conversations that run at the same time.
fn conversations() -> anyhow::Result<usize> {
    Ok(std::env::var("OUTSHINE_CONVERSATIONS")
        .ok()
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(1))
}

/// Tokens that the conversations on the GPU can have together, by default one full
/// context.
fn shared_context(context: usize) -> anyhow::Result<usize> {
    Ok(std::env::var("OUTSHINE_SHARED_CONTEXT")
        .ok()
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or(context))
}

/// File that keeps the host cache from one run of the server to the next.
fn cache_file() -> Option<std::path::PathBuf> {
    std::env::var_os("OUTSHINE_CACHE_FILE").map(Into::into)
}

fn escapes() -> anyhow::Result<prompt::Escapes> {
    match std::env::var("OUTSHINE_ESCAPES").as_deref() {
        Ok("control") | Err(std::env::VarError::NotPresent) => Ok(prompt::Escapes::ControlTokens),
        Ok("template") => Ok(prompt::Escapes::Template),
        _ => anyhow::bail!("OUTSHINE_ESCAPES must be control or template"),
    }
}

/// The address to listen on. The server does not authenticate its clients.
fn host() -> anyhow::Result<std::net::IpAddr> {
    std::env::var("OUTSHINE_HOST").map_or(Ok(std::net::Ipv4Addr::LOCALHOST.into()), |host| {
        host.parse().context("OUTSHINE_HOST must be an IP address")
    })
}

use anyhow::Context;

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("vision" | "video") => {
            let root = std::path::Path::new(
                args.get(2)
                    .map(String::as_str)
                    .unwrap_or("models/Muse-Glimmer-1.5-30B-NVFP4"),
            );
            let image = args.get(3).ok_or_else(|| {
                anyhow::anyhow!("vision/video requires checkpoint and media path")
            })?;
            let gpu = gpu::Gpu::new()?;
            let vision = vision::Vision::load(root, &gpu)?;
            let result = if args[1] == "video" {
                video::encode(&vision, &gpu, &std::fs::read(image)?, 8192)?
            } else {
                vision.image(&gpu, &std::fs::read(image)?)?
            };
            std::fs::create_dir_all("artifacts")?;
            std::fs::write(
                "artifacts/vision.f32",
                result
                    .embeddings
                    .iter()
                    .flatten()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<_>>(),
            )?;
            tracing::info!(tokens = result.embeddings.len(), "vision features saved");
            Ok(())
        }
        Some("serve") => {
            let root = args
                .get(2)
                .map(String::as_str)
                .unwrap_or("models/Muse-Glimmer-1.5-30B-NVFP4");
            let port = args.get(3).map(|s| s.parse()).transpose()?.unwrap_or(8001);
            let context = args.get(4).map(|s| s.parse()).transpose()?.unwrap_or(8192);
            server::serve(server::Settings {
                engine: engine::Settings {
                    root: root.into(),
                    context,
                    conversations: conversations()?,
                    shared_context: shared_context(context)?,
                    prefill_chunk: prefill_chunk()?,
                    draft_root: dflash_dir(),
                    seed: seed()?,
                    memory_mode: memory_mode()?,
                    reasoning_guard: reasoning_guard()?,
                    host_cache: host_cache()?,
                    cache_file: cache_file(),
                    escapes: escapes()?,
                },
                address: (host()?, port).into(),
                temperature: default_temperature()?,
            })
        }
        Some("generate") => {
            let root = std::path::Path::new(
                args.get(2)
                    .map(String::as_str)
                    .unwrap_or("models/Muse-Glimmer-1.5-30B-NVFP4"),
            );
            let text = args
                .get(3)
                .map(String::as_str)
                .unwrap_or("Reply with just the word hello.");
            let prompt = prompt::Prompt::load(root)?;
            let rendered = prompt.render(
                &serde_json::json!([{"role":"user","content":text}]),
                &serde_json::Value::Null,
                prompt::Effort::Low,
            )?;
            let ids = prompt.encode(&rendered)?;
            tracing::info!(prompt_tokens = ids.len(), "loading model");
            let mut model = model::Model::load(root, 2048, prefill_chunk()?)?;
            let mut sequence = model.sequence(&gpu::PagePool::new(model.max_context)?)?;
            let start = std::time::Instant::now();
            let mut logits =
                model.prefill(&mut sequence, &ids, &vec![None; ids.len()], || false)?;
            let mut output = Vec::new();
            for _ in 0..128 {
                let id = logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32;
                output.push(id);
                if id == prompt.token("<|eot|>")? || id == 200001 {
                    break;
                }
                logits = model.step(&mut sequence, id, None, true)?.unwrap();
            }
            let decoded = prompt.decode(&output)?;
            std::fs::create_dir_all("artifacts")?;
            std::fs::write("artifacts/generation.txt", decoded)?;
            tracing::info!(
                tokens = output.len(),
                seconds = start.elapsed().as_secs_f32(),
                "generation saved to artifacts/generation.txt"
            );
            Ok(())
        }
        Some("bench") => {
            let root = args.get(2).context("bench requires a checkpoint")?;
            let text = args.get(3).context("bench requires a text file")?;
            let depths = args
                .get(4)
                .map_or("4096,32768", String::as_str)
                .split(',')
                .map(str::parse)
                .collect::<Result<_, _>>()?;
            let score = args.get(5).map(|s| s.parse()).transpose()?.unwrap_or(0);
            bench::run(
                root.as_ref(),
                text.as_ref(),
                prefill_chunk()?,
                &bench::Options {
                    depths,
                    score,
                    profile: args.get(6).is_some_and(|a| a == "profile"),
                },
            )
        }
        Some("rounds") => {
            let root = args.get(2).context("rounds requires a checkpoint")?;
            let text = args.get(3).context("rounds requires a text file")?;
            let depths: Vec<_> = args
                .get(4)
                .map_or("8192,65536", String::as_str)
                .split(',')
                .map(str::parse)
                .collect::<Result<_, _>>()?;
            let drafter = dflash_dir().context("rounds requires OUTSHINE_DFLASH_DIR")?;
            bench::rounds(
                root.as_ref(),
                &drafter,
                text.as_ref(),
                prefill_chunk()?,
                &depths,
            )
        }
        Some("self-test") => gpu::self_test(),
        Some("inspect") => {
            let root = args
                .get(2)
                .map(String::as_str)
                .unwrap_or("models/Muse-Glimmer-1.5-30B-NVFP4");
            let ckpt = checkpoint::Checkpoint::open(std::path::Path::new(root))?;
            tracing::info!(tensors = ckpt.tensor_count(), "checkpoint validated");
            Ok(())
        }
        _ => anyhow::bail!(
            "usage: outshine-engine self-test | inspect [checkpoint] | serve [checkpoint] [port] [context] | bench <checkpoint> <text> [depths] [scored tokens] [profile] | rounds <checkpoint> <text> [depths] | generate [checkpoint] [prompt] | vision <checkpoint> <image> | video <checkpoint> <mp4>"
        ),
    }
}

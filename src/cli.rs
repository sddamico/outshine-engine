//! The commands of the program.

use crate::{
    bench, checkpoint, engine, gpu, media, messages, model, prompt, sampling, server, video, vision,
};
use anyhow::Context;
use std::path::Path;

const CHECKPOINT: &str = "models/Muse-Glimmer-1.5-30B-NVFP4";
const USAGE: &str = "usage: outshine-engine self-test | inspect [checkpoint] | serve [checkpoint] [port] [context] | bench <checkpoint> <text> [depths] [scored tokens] [profile] | rounds <checkpoint> <text> [depths] | generate [checkpoint] [prompt] | vision <checkpoint> <image> | video <checkpoint> <mp4>";

/// The number that the environment variable `name` sets, if any.
fn setting<T: std::str::FromStr<Err: std::error::Error + Send + Sync + 'static>>(
    name: &str,
) -> anyhow::Result<Option<T>> {
    let Some(value) = std::env::var_os(name) else {
        return Ok(None);
    };
    let value = value.to_string_lossy();
    let number = value.parse();
    Ok(Some(number.with_context(|| {
        format!("{name} must be a number, not {value:?}")
    })?))
}

/// Prompt tokens per batched prefill pass. `OUTSHINE_PREFILL_CHUNK=1` restores
/// token-by-token prefill for A/B comparison.
fn prefill_chunk() -> anyhow::Result<usize> {
    Ok(setting("OUTSHINE_PREFILL_CHUNK")?.unwrap_or(1536))
}

/// Directory of the `DFlash2` assistant checkpoint. When set, greedy requests
/// and sampled ones with `top_k` up to 64 decode speculatively against it.
fn dflash_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("OUTSHINE_DFLASH_DIR").map(Into::into)
}

/// `OUTSHINE_SEED` seeds the sampler of the first request and one more for
/// each request after it, for repeatable comparisons.
fn seed() -> anyhow::Result<Option<u64>> {
    setting("OUTSHINE_SEED")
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
    messages::validate_temperature(setting("OUTSHINE_DEFAULT_TEMPERATURE")?.unwrap_or(1.))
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
    let mebibytes: usize = setting("OUTSHINE_HOST_CACHE_MIB")?.unwrap_or(8192);
    mebibytes
        .checked_mul(1 << 20)
        .context("OUTSHINE_HOST_CACHE_MIB is too large")
}

/// Conversations that run at the same time.
fn conversations() -> anyhow::Result<usize> {
    Ok(setting("OUTSHINE_CONVERSATIONS")?.unwrap_or(1))
}

/// Tokens that the conversations on the GPU can have together, by default one full
/// context.
fn shared_context(context: usize) -> anyhow::Result<usize> {
    Ok(setting("OUTSHINE_SHARED_CONTEXT")?.unwrap_or(context))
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

/// Arguments after the name of the command.
struct Args(Vec<String>);
impl Args {
    fn get(&self, i: usize) -> Option<&str> {
        self.0.get(i).map(String::as_str)
    }
    /// The first argument of every command.
    fn checkpoint(&self) -> &Path {
        Path::new(self.get(0).unwrap_or(CHECKPOINT))
    }
    fn number<T: std::str::FromStr<Err = std::num::ParseIntError>>(
        &self,
        i: usize,
        default: T,
    ) -> anyhow::Result<T> {
        let Some(text) = self.get(i) else {
            return Ok(default);
        };
        text.parse()
            .with_context(|| format!("invalid number {text}"))
    }
    fn numbers(&self, i: usize, default: &str) -> anyhow::Result<Vec<usize>> {
        let numbers = self.get(i).unwrap_or(default).split(',');
        Ok(numbers.map(str::parse).collect::<Result<_, _>>()?)
    }
}

/// Runs the command that the arguments of the process name.
///
/// # Errors
///
/// If the arguments name no command, or it fails.
pub fn run() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
    let mut args = std::env::args().skip(1);
    let command = args.next();
    let args = Args(args.collect());
    match command.as_deref() {
        Some("vision") => encode(vision::Media::Image, &args),
        Some("video") => encode(vision::Media::Video, &args),
        Some("serve") => serve(&args),
        Some("generate") => generate(&args),
        Some("bench") => measure(&args),
        Some("rounds") => rounds(&args),
        Some("self-test") => gpu::self_test(),
        Some("inspect") => {
            let checkpoint = checkpoint::Checkpoint::open(args.checkpoint())?;
            tracing::info!(tensors = checkpoint.tensor_count(), "checkpoint validated");
            Ok(())
        }
        _ => anyhow::bail!(USAGE),
    }
}

/// Saves the embeddings of an image or a video, for `tests/vision_reference.py`.
fn encode(media: vision::Media, args: &Args) -> anyhow::Result<()> {
    let path = args
        .get(1)
        .context("a checkpoint and a file are required")?;
    let data = std::fs::read(path)?;
    let gpu = gpu::Gpu::new()?;
    let mut vision = vision::Vision::load(args.checkpoint(), &gpu)?;
    let mut decoded = media::Decoded::open(media, &data, 8192)?;
    let mut pass = None;
    while decoded.encode(&mut pass, &mut vision, &gpu)? {}
    let result = decoded.take_features();
    video::remove_files()?;
    let values = result.embeddings.iter().flatten();
    std::fs::create_dir_all("artifacts")?;
    std::fs::write(
        "artifacts/vision.f32",
        values.flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>(),
    )?;
    tracing::info!(tokens = result.embeddings.len(), "vision features saved");
    Ok(())
}

fn serve(args: &Args) -> anyhow::Result<()> {
    let port = args.number(1, 8001)?;
    let context = args.number(2, 8192)?;
    server::serve(server::Settings {
        engine: engine::Settings {
            root: args.checkpoint().into(),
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

fn generate(args: &Args) -> anyhow::Result<()> {
    let text = args.get(1).unwrap_or("Reply with just the word hello.");
    let prompt = prompt::Prompt::load(args.checkpoint())?;
    let rendered = prompt.render(
        &serde_json::json!([{"role":"user","content":text}]),
        &serde_json::Value::Null,
        prompt::Effort::Low,
    )?;
    let ids = prompt.encode(&rendered)?;
    tracing::info!(prompt_tokens = ids.len(), "loading model");
    let mut model = model::Model::load(args.checkpoint(), 2048, prefill_chunk()?)?;
    let mut sequence = model.sequence(&gpu::PagePool::new(model.max_context)?)?;
    let start = std::time::Instant::now();
    let mut logits = model.prefill(&mut sequence, &ids, &vec![None; ids.len()], || false)?;
    let mut output = Vec::new();
    while output.len() < 128 {
        let id = sampling::likeliest(&logits)?;
        output.push(id);
        if prompt.ends_turn(id) {
            break;
        }
        let next = model.step(&mut sequence, id, None, true)?;
        logits = next.context("missing logits")?;
    }
    std::fs::create_dir_all("artifacts")?;
    std::fs::write("artifacts/generation.txt", prompt.decode(&output)?)?;
    tracing::info!(
        tokens = output.len(),
        seconds = start.elapsed().as_secs_f32(),
        "generation saved to artifacts/generation.txt"
    );
    Ok(())
}

fn measure(args: &Args) -> anyhow::Result<()> {
    let text = args
        .get(1)
        .context("bench requires a checkpoint and a text")?;
    let options = bench::Options {
        depths: args.numbers(2, "4096,32768")?,
        score: args.number(3, 0)?,
        profile: args.get(4) == Some("profile"),
    };
    bench::run(args.checkpoint(), text.as_ref(), prefill_chunk()?, &options)
}

fn rounds(args: &Args) -> anyhow::Result<()> {
    let text = args
        .get(1)
        .context("rounds requires a checkpoint and a text")?;
    let depths = args.numbers(2, "8192,65536")?;
    let drafter = dflash_dir().context("rounds requires OUTSHINE_DFLASH_DIR")?;
    bench::rounds(
        args.checkpoint(),
        &drafter,
        text.as_ref(),
        prefill_chunk()?,
        &depths,
    )
}

use crate::{
    media::Decoded,
    messages,
    vision::{Media, Patches, smart_resize},
};
use anyhow::{Context, Result, bail, ensure};
use image::RgbImage;
use std::{
    fmt::Write,
    io,
    os::unix::fs::DirBuilderExt,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::{LazyLock, mpsc},
    thread,
};

/// Frames a video gives at most, and for each second.
const MAX_FRAMES: usize = 600;
const FRAMES_PER_SECOND: f64 = 2.;
/// Pairs of frames in memory that wait for the encoder, 19 MiB each at most.
const READ_AHEAD: usize = 2;
/// In seconds, for each program that reads a video.
const TIME_LIMIT: &str = "30";

/// Holds the files of all videos that this process reads.
static FILES: LazyLock<PathBuf> =
    LazyLock::new(|| std::env::temp_dir().join(format!("outshine-{}", messages::next_id())));

/// Removes what videos leave behind when the process ends before they are read.
pub fn remove_files() -> io::Result<()> {
    // Under another name, no program that still runs can add to them.
    let removed = FILES.with_extension("removed");
    match std::fs::rename(&*FILES, &removed) {
        Ok(()) => std::fs::remove_dir_all(removed),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

struct Clip {
    dir: PathBuf,
}
impl Clip {
    fn new(bytes: &[u8]) -> Result<Self> {
        let dir = FILES.join(messages::next_id());
        let mut private = std::fs::DirBuilder::new();
        private.recursive(true).mode(0o700).create(&dir)?;
        let clip = Self { dir };
        std::fs::write(clip.input(), bytes)?;
        Ok(clip)
    }
    fn input(&self) -> PathBuf {
        self.dir.join("input.mp4")
    }
    fn frame(&self, i: usize) -> Result<RgbImage> {
        // ffmpeg counts from one.
        let path = self.dir.join(format!("frame-{:04}.png", i + 1));
        Ok(image::open(path)?.to_rgb8())
    }
    fn pair(&self, first: usize, second: usize) -> Result<Patches> {
        Ok(Patches::of([&self.frame(first)?, &self.frame(second)?]))
    }
}
impl Drop for Clip {
    fn drop(&mut self) {
        if let Err(error) = std::fs::remove_dir_all(&self.dir) {
            tracing::warn!(%error, dir = %self.dir.display(), "a video stays on disk");
        }
    }
}

struct Stream {
    frames: usize,
    fps: f64,
    height: u32,
    width: u32,
}

/// Extracts the frames that the encoder takes, and reads them ahead of it.
pub fn open(bytes: &[u8], max_tokens: usize) -> Result<Decoded> {
    let media = Media::Video;
    let clip = Clip::new(bytes)?;
    let stream = probe(&clip.input())?;
    let chosen = sample(stream.frames, stream.fps);
    let (height, width) = smart_resize(stream.height, stream.width, media)?;
    let tokens = media.tokens(height, width);
    ensure!(
        chosen.len().div_ceil(2) * tokens <= max_tokens,
        "video embeddings exceed context budget"
    );
    extract(&clip, &chosen, height, width)?;
    let mut replacement = String::from("<|vid_start|>");
    for (i, pair) in chosen.chunks(2).enumerate() {
        if i > 0 {
            replacement.push_str("<|vid_frame_separator|>");
        }
        write!(replacement, "Time: {:.1}s", pair[0] as f64 / stream.fps)?;
        replacement.push_str(&media.token().repeat(tokens));
    }
    replacement.push_str("<|vid_end|>");
    let (sender, pairs) = mpsc::sync_channel(READ_AHEAD);
    thread::Builder::new().spawn(move || {
        for first in (0..chosen.len()).step_by(2) {
            let second = (first + 1).min(chosen.len() - 1);
            if sender.send(clip.pair(first, second)).is_err() {
                // The request is gone.
                break;
            }
        }
    })?;
    Ok(Decoded::new(media, replacement, pairs.into_iter()))
}

fn probe(input: &Path) -> Result<Stream> {
    let probed = limited("ffprobe")
        .args(["-v", "error", "-protocol_whitelist", "file,pipe"])
        .args(["-select_streams", "v:0", "-count_frames", "-show_entries"])
        .arg("stream=nb_read_frames,avg_frame_rate,width,height")
        .args(["-of", "json"])
        .arg(input)
        .output();
    let metadata: serde_json::Value =
        serde_json::from_slice(&succeeded(probed, "ffprobe")?.stdout)?;
    let stream = &metadata["streams"][0];
    let text = |key: &str| {
        let value = stream[key].as_str();
        value.with_context(|| format!("the video has no {key}"))
    };
    let side = |key: &str| {
        let value = stream[key].as_u64();
        let value = value.with_context(|| format!("the video has no {key}"))?;
        u32::try_from(value).with_context(|| format!("the video's {key} is too large"))
    };
    let (numerator, denominator) = text("avg_frame_rate")?
        .split_once('/')
        .context("invalid video frame rate")?;
    let stream = Stream {
        frames: text("nb_read_frames")?.parse()?,
        fps: numerator.parse::<f64>()? / denominator.parse::<f64>()?,
        height: side("height")?,
        width: side("width")?,
    };
    ensure!(
        stream.frames > 0 && stream.fps.is_finite() && stream.fps > 0.,
        "video has no usable frames"
    );
    Ok(stream)
}

/// The frames to encode, spread evenly over all of them. An even number, unless there is
/// only one. Ported from Transformers' `video_processing_muse_glimmer.py` (Apache-2.0).
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a count of frames is not negative, and the conversion saturates"
)]
fn sample(frames: usize, fps: f64) -> Vec<usize> {
    let wanted = (frames as f64 * FRAMES_PER_SECOND / fps) as usize;
    let wanted = wanted.min(MAX_FRAMES).min(frames) / 2 * 2;
    let count = wanted.max(2).min(frames);
    let last = |count: usize| count.saturating_sub(1);
    (0..count)
        .map(|i| i * last(frames) / last(count).max(1))
        .collect()
}

/// Writes the chosen frames as images of the given size.
fn extract(clip: &Clip, frames: &[usize], height: u32, width: u32) -> Result<()> {
    let select = any_of(frames);
    let decoded = limited("ffmpeg")
        .args(["-v", "error", "-nostdin"])
        .args(["-protocol_whitelist", "file,pipe", "-i"])
        .arg(clip.input())
        .arg("-vf")
        .arg(format!(
            "select={select},scale={width}:{height}:flags=lanczos"
        ))
        .args(["-fps_mode", "passthrough", "-frames:v"])
        .arg(frames.len().to_string())
        .arg(clip.dir.join("frame-%04d.png"))
        .output();
    succeeded(decoded, "ffmpeg").map(drop)
}

/// Runs `program` for `TIME_LIMIT` at most, as other videos can wait for it.
fn limited(program: &str) -> Command {
    let mut command = Command::new("timeout");
    command.args([TIME_LIMIT, program]);
    command
}
fn succeeded(output: io::Result<Output>, program: &str) -> Result<Output> {
    let output = output.context("cannot run timeout")?;
    match output.status.code() {
        Some(0) => Ok(output),
        Some(124) => bail!("the video takes {program} more than {TIME_LIMIT} seconds"),
        Some(126 | 127) => Err(io::Error::from(io::ErrorKind::NotFound))
            .with_context(|| format!("cannot run {program}, which videos need")),
        _ => bail!(
            "{program} cannot read the video: {}",
            String::from_utf8_lossy(&output.stderr)
        ),
    }
}

/// An ffmpeg expression that holds for these frames. It nests, as ffmpeg takes no sum of
/// hundreds of terms.
fn any_of(frames: &[usize]) -> String {
    match frames {
        [] => "0".into(),
        [frame] => format!("eq(n\\,{frame})"),
        _ => {
            let (a, b) = frames.split_at(frames.len() / 2);
            format!("({}+{})", any_of(a), any_of(b))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    #[test]
    fn frames_are_spread_evenly_in_pairs() {
        assert_eq!(sample(1, 30.), [0]);
        assert_eq!(sample(8, 4.), [0, 2, 4, 7]);
        // A clip shorter than a second still gives a pair.
        assert_eq!(sample(10, 30.), [0, 9]);
        let long = sample(100_000, 25.);
        assert_eq!((long.len(), long[MAX_FRAMES - 1]), (MAX_FRAMES, 99_999));
    }

    proptest! {
        #[test]
        fn frames_come_in_order_from_the_whole_video(frames in 1..1_000_000usize, fps in 0.01..1000.) {
            let chosen = sample(frames, fps);
            prop_assert!(chosen.is_sorted_by(|a, b| a < b));
            prop_assert_eq!(chosen[0], 0);
            prop_assert!(frames == 1 || *chosen.last().unwrap() == frames - 1);
            prop_assert!(chosen.len() == 1 || chosen.len().is_multiple_of(2) || frames < 4);
        }
    }
}

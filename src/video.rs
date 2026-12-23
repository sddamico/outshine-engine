use crate::{
    gpu::Gpu,
    vision::{MediaFeatures, Vision},
};
use anyhow::{Context, Result, ensure};
use std::{os::unix::fs::DirBuilderExt, path::PathBuf, process::Command};

struct Clip {
    dir: PathBuf,
}
impl Drop for Clip {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}
pub fn encode(
    vision: &Vision,
    gpu: &Gpu,
    bytes: &[u8],
    max_tokens: usize,
) -> Result<MediaFeatures> {
    let dir = std::env::temp_dir().join(format!("glimmer-video-{}", crate::messages::next_id()));
    std::fs::DirBuilder::new().mode(0o700).create(&dir)?;
    let clip = Clip { dir };
    let input = clip.dir.join("input.mp4");
    std::fs::write(&input, bytes)?;
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames,avg_frame_rate,width,height",
            "-of",
            "json",
        ])
        .arg(&input)
        .output()?;
    ensure!(
        probe.status.success(),
        "video probing failed: {}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let metadata: serde_json::Value = serde_json::from_slice(&probe.stdout)?;
    let stream = &metadata["streams"][0];
    let total = stream["nb_read_frames"]
        .as_str()
        .context("video frame count unavailable")?
        .parse::<usize>()?;
    let fps = stream["avg_frame_rate"]
        .as_str()
        .context("video frame rate unavailable")?;
    let (numerator, denominator) = fps.split_once('/').context("invalid video frame rate")?;
    let fps = numerator.parse::<f64>()? / denominator.parse::<f64>()?;
    ensure!(
        total > 0 && fps.is_finite() && fps > 0.,
        "video has no usable frames"
    );
    let sampled = ((total as f64 * 2. / fps) as usize).min(600).min(total);
    let sampled = (sampled / 2 * 2).max(2).min(total);
    let indices: Vec<usize> = (0..sampled)
        .map(|i| {
            if sampled == 1 {
                0
            } else {
                i * (total - 1) / (sampled - 1)
            }
        })
        .collect();
    let h = stream["height"].as_u64().context("missing height")? as usize;
    let w = stream["width"].as_u64().context("missing width")? as usize;
    let (h, w) = crate::vision::smart_resize(h, w, 256)?;
    ensure!(
        sampled.div_ceil(2) * (h / 28) * (w / 28) <= max_tokens,
        "video embeddings exceed context budget"
    );
    let filter = format!("select={},scale={w}:{h}:flags=lanczos", any_of(&indices));
    let decode = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-nostdin",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
        ])
        .arg(&input)
        .args([
            "-vf",
            &filter,
            "-fps_mode",
            "passthrough",
            "-frames:v",
            &sampled.to_string(),
        ])
        .arg(clip.dir.join("frame-%04d.png"))
        .output()?;
    ensure!(
        decode.status.success(),
        "video decode failed: {}",
        String::from_utf8_lossy(&decode.stderr)
    );
    let mut embeddings = Vec::new();
    let mut replacement = String::from("<|vid_start|>");
    for i in (0..sampled).step_by(2) {
        let first = image::open(clip.dir.join(format!("frame-{:04}.png", i + 1)))?.to_rgb8();
        let second = image::open(
            clip.dir
                .join(format!("frame-{:04}.png", (i + 2).min(sampled))),
        )?
        .to_rgb8();
        let features = vision.frame_pair(gpu, &first, &second, 256)?;
        replacement.push_str(&format!("Time: {:.1}s", indices[i] as f64 / fps));
        replacement.push_str(&"<|video|>".repeat(features.len()));
        replacement.push_str(if i + 2 < sampled {
            "<|vid_frame_separator|>"
        } else {
            "<|vid_end|>"
        });
        embeddings.extend(features);
    }
    Ok(MediaFeatures {
        replacement,
        embeddings,
        token: 200091,
    })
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

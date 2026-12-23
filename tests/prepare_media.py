"""Generate deterministic images and a motion video for live inference checks."""

import pathlib
import subprocess

from PIL import Image, ImageDraw

root = pathlib.Path(__file__).resolve().parents[1] / "artifacts"
root.mkdir(exist_ok=True)
im = Image.new("RGB", (112, 84), "white")
draw = ImageDraw.Draw(im)
draw.rectangle((8, 8, 48, 70), fill="red")
draw.ellipse((58, 12, 103, 65), fill="blue")
im.save(root / "shapes.png")
frames = root / "video-frames"
frames.mkdir(exist_ok=True)
for i in range(8):
    im = Image.new("RGB", (224, 112), "white")
    ImageDraw.Draw(im).ellipse((10 + 25 * i, 36, 50 + 25 * i, 76), fill="red")
    im.save(frames / f"frame-{i:02}.png")
subprocess.run(
    [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-framerate",
        "4",
        "-i",
        str(frames / "frame-%02d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(root / "moving-ball.mp4"),
    ],
    check=True,
)

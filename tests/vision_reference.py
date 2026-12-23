"""Independent eager Torch vision forward for the pinned ModelOpt checkpoint.

Compares what the engine's `vision` and `video` commands saved for the files of
`prepare_media.py`: pass `image` or `video`, whichever ran last.
"""

import json
import pathlib
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from torch import Tensor

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models/Muse-Glimmer-1.5-30B-NVFP4"
index = json.loads((CHECKPOINT / "model.safetensors.index.json").read_text())["weight_map"]
vision = json.loads((CHECKPOINT / "config.json").read_text())["vision_config"]
PREFIX = "model.vision_tower"
PATCH = 14
device, dtype = "cuda", torch.bfloat16


def tensor(name: str) -> Tensor:
    with safe_open(CHECKPOINT / index[name], framework="pt", device="cpu") as file:
        return file.get_tensor(name).to(device)


def weight(name: str) -> Tensor:
    w = tensor(name + ".weight")
    if w.dtype == torch.uint8:
        lut = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device=device
        )
        codes = torch.stack([w & 15, w >> 4], dim=-1).flatten(-2)
        s = tensor(name + ".weight_scale").float().repeat_interleave(16, dim=-1)
        return (lut[codes.long()] * s * tensor(name + ".weight_scale_2").float()).to(dtype)
    if w.dtype == torch.float8_e4m3fn:
        s = (tensor(name + ".weight_scale_inv").float() - 127).exp2().repeat_interleave(32, dim=-1)
        return (w.float() * s).to(dtype)
    return w


def linear(x: Tensor, name: str) -> Tensor:
    b = tensor(name + ".bias") if name + ".bias" in index else None
    return F.linear(x, weight(name), b)


def norm(x: Tensor, name: str) -> Tensor:
    return F.layer_norm(x, (x.shape[-1],), tensor(name + ".weight"), tensor(name + ".bias"), 1e-5)


def rope(x: Tensor, gh: int, gw: int) -> Tensor:
    dim = x.shape[-1]
    coords = (
        torch.stack(
            torch.meshgrid(
                torch.arange(gh, device=device), torch.arange(gw, device=device), indexing="ij"
            ),
            -1,
        )
        .reshape(-1, 2)
        .flip(-1)
        + 1
    )
    freq = 1 / (10000 ** (torch.arange(0, dim // 2, 2, device=device).float() / (dim // 2)))
    angles = (coords[:, :, None] * freq).flatten(1).repeat(1, 2)
    co, si = angles.cos().to(dtype).float()[:, None], angles.sin().to(dtype).float()[:, None]
    xf = x.float()
    rotated = torch.cat([-xf[..., dim // 2 :], xf[..., : dim // 2]], -1)
    return (xf * co + rotated * si).to(dtype)


def patches(frames: list[Tensor]) -> Tensor:
    """Both frames of a pair, or the image twice, cut into rows of 14 x 14 patches."""
    h, w = frames[0].shape[:2]
    pixels = torch.stack(frames).to(device).float() / 127.5 - 1
    cut = pixels.reshape(2, h // PATCH, PATCH, w // PATCH, PATCH, 3)
    return cut.permute(1, 3, 0, 5, 2, 4).flatten(2).flatten(0, 1).to(dtype)


def positions(gh: int, gw: int) -> Tensor:
    table = tensor(PREFIX + ".patch_embedder.position_embedding_table.weight").float()
    table = table.reshape(32, 32, 1536).permute(2, 0, 1)[None]
    # Rows of the table go down the image and its columns across, for any shape.
    down = (torch.arange(gh, device=device).float() + 0.5) / gh * 2 - 1
    across = (torch.arange(gw, device=device).float() + 0.5) / gw * 2 - 1
    y, x = torch.meshgrid(down, across, indexing="ij")
    grid = torch.stack([x, y], -1)[None]
    sampled = F.grid_sample(table, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return sampled[0].permute(1, 2, 0).reshape(gh * gw, 1536).to(dtype)


def attention(x: Tensor, name: str, *, window: bool, gh: int, gw: int) -> Tensor:
    q = rope(linear(x, name + ".q_proj").reshape(-1, 16, 96), gh, gw)
    k = rope(linear(x, name + ".k_proj").reshape(-1, 16, 96), gh, gw)
    v = linear(x, name + ".v_proj").reshape(-1, 16, 96)
    scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) / 96**0.5
    if window:
        cell = torch.arange(gh * gw, device=device)
        own = torch.stack([cell // gw // 32, cell % gw // 32], -1)
        scores.masked_fill_((own[:, None] != own[None]).any(-1), -torch.inf)
    probs = scores.softmax(-1).to(dtype)
    out = torch.einsum("hqk,khd->qhd", probs.float(), v.float()).to(dtype)
    return linear(out.reshape(-1, 1536), name + ".proj")


def encode(frames: list[Tensor], *, video: bool) -> Tensor:
    h, w = frames[0].shape[:2]
    gh, gw = h // PATCH, w // PATCH
    x = linear(patches(frames), PREFIX + ".patch_embedder.patch_embedding")
    x = norm(x + positions(gh, gw), PREFIX + ".ln_pre")
    for i, kind in enumerate(vision["layer_types"]):
        p = f"{PREFIX}.layers.{i}"
        window = kind == "window_attention"
        x = x + attention(norm(x, p + ".norm1"), p + ".attn", window=window, gh=gh, gw=gw)
        x = x + linear(F.gelu(linear(norm(x, p + ".norm2"), p + ".mlp.fc1")), p + ".mlp.fc2")
    x = norm(x, PREFIX + ".ln_post").reshape(gh, gw, 1536)
    if video:
        # `video_compression_ratio`: the mean of every 2 x 2 patches stands for them.
        assert vision["video_compression_ratio"] == 4
        gh, gw = gh // 2, gw // 2
        x = x.float().reshape(gh, 2, gw, 2, 1536).mean((1, 3)).to(dtype)
    x = x.reshape(gh // 2, 2, gw // 2, 2, 1536).permute(0, 2, 4, 1, 3).reshape(-1, 6144)
    x = F.gelu(linear(x, "model.vision_adapter.fc1"))
    x = F.gelu(linear(x, "model.vision_adapter.fc2"))
    x = linear(x, "model.vision_projection").float()
    return (x * (x.square().mean(-1, keepdim=True) + 1e-5).pow(-0.5)).to(dtype).float().cpu()


def picture(path: pathlib.Path) -> Tensor:
    return torch.from_numpy(np.asarray(Image.open(path).convert("RGB")).copy())


def video_pairs() -> list[list[Tensor]]:
    """Decode the pairs that the engine takes: two frames a second, spread over all eight."""
    path = ROOT / "artifacts/moving-ball.mp4"
    command = ["ffmpeg", "-v", "error", "-i", path, "-vf", "scale=224:112:flags=lanczos"]
    command += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(command, check=True, capture_output=True).stdout
    frames = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(8, 112, 224, 3)
    return [[frames[0], frames[2]], [frames[4], frames[7]]]


kind = sys.argv[1]
with torch.no_grad():
    if kind == "video":
        expected = torch.cat([encode(pair, video=True) for pair in video_pairs()])
    else:
        image = picture(ROOT / "artifacts/shapes.png")
        expected = encode([image, image], video=False)
native = torch.from_numpy(np.fromfile(ROOT / "artifacts/vision.f32", dtype="float32"))
assert native.numel() == expected.numel(), (native.numel(), expected.numel())
native = native.reshape_as(expected)
similarity = F.cosine_similarity(native, expected, dim=1).min().item()
rms = (native - expected).square().mean().sqrt().item()
report = {"tokens": len(expected), "lowest_cosine_similarity": similarity, "rms_error": rms}
print(json.dumps(report))
assert similarity > 0.99, "the engine and the reference disagree"

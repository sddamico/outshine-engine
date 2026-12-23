"""Compare compressed head scales with their reference layout and the raw head.

They must pack to the F4E layout of kernels/head_f4e.cuh and reproduce the
raw single-token head bit for bit.

Checks the device packer against a brute-force reference encoder and the
F4E head against gl_gemv4 on five synthetic scale regimes and the
checkpoint's lm_head, each with two activations. Exception lanes, which read
raw codes from the table, cover sign bits and NaN codes.

/opt/cuda/bin/nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a -Xcompiler -fPIC \
  -shared kernels/engine.cu -lcublasLt -lcublas -o artifacts/liboutshine_cuda.so
python3 tests/head_scales.py
"""

import ctypes as C
import json
import pathlib
from collections.abc import Callable, Iterator
from typing import Any

import torch
from safetensors import safe_open
from torch import Tensor

type Json = dict[str, Any]
type Expect = Callable[[Json], bool]

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models/Muse-Glimmer-1.5-30B-NVFP4"
lib = C.CDLL(str(ROOT / "artifacts/liboutshine_cuda.so"))
lib.gl_error.restype = C.c_char_p
device = "cuda"
u8: Json = {"device": device, "dtype": torch.uint8}
WIDTH, GROUPS, LANES, CODES, SENTINEL = 6656, 416, 32, 13, 0x7F
# Odd, and at least the 32,768 rows from which gl_gemv4 takes the two-row
# warp kernel, so the last warp holds one row.
ROWS = 32771


def call(name: str, *args: object) -> None:
    if getattr(lib, name)(*args):
        raise RuntimeError(lib.gl_error().decode())


def ptr(t: Tensor) -> C.c_void_p:
    return C.c_void_p(t.data_ptr())


def to_lanes(scales: Tensor) -> Tensor:
    """Reshape [rows, 416] scales to [rows * 32, 13], the codes each GEMV lane owns."""
    return scales.view(-1, CODES, LANES).transpose(1, 2).reshape(-1, CODES)


def from_lanes(lanes: Tensor) -> Tensor:
    return lanes.view(-1, LANES, CODES).transpose(1, 2).reshape(-1, GROUPS).contiguous()


def reference(scales: Tensor) -> tuple[Tensor, Tensor, Json]:
    """Encode as the benchmark's host encoder does.

    The base is the lane minimum when all codes fit, otherwise the lowest base
    0..0x7e that leaves no code, or one code 16..31 above or 1..16 below the
    nibble range, outside.
    """
    v = to_lanes(scales).long()
    n = v.shape[0]
    mn, mx = v.min(1).values, v.max(1).values
    base = torch.full((n,), -1, device=device, dtype=torch.long)
    pos = torch.full_like(base, 15)
    neg = torch.zeros_like(base)
    direct = (mx < 0x80) & (mx - mn <= 15) & (mn < SENTINEL)
    base[direct] = mn[direct]
    pending = ((mx < 0x80) & ~direct).nonzero().squeeze(1)
    for b in range(SENTINEL):
        if pending.numel() == 0:
            break
        p = v[pending]
        outside = (p < b) | (p > b + 15)
        count = outside.sum(1)
        k = outside.int().argmax(1)
        d = p.gather(1, k[:, None]).squeeze(1) - b
        up = (count == 1) & (d >= 16) & (d <= 31)
        down = (count == 1) & (d >= -16) & (d <= -1)
        hit = (count == 0) | up | down
        lanes = pending[hit]
        base[lanes] = b
        escaped = (up | down)[hit]
        pos[lanes[escaped]] = k[hit][escaped]
        neg[lanes] = down[hit].long()
        pending = pending[~hit]
    sentinel = base < 0
    nibbles = v - base[:, None]
    rows = torch.arange(n, device=device)
    escaped = pos != 15
    nibbles[rows[escaped], pos[escaped]] += torch.where(neg[escaped] == 1, 16, -16)
    shifts = 4 * torch.arange(8, device=device)
    lo = (nibbles[:, :8] << shifts).sum(1)
    hi = (nibbles[:, 8:] << shifts[:5]).sum(1) | base << 20 | pos << 27 | neg << 31
    index = sentinel.long().cumsum(0) - 1
    lo = torch.where(sentinel, index, lo)
    hi = torch.where(sentinel, SENTINEL << 20, hi)
    table = torch.cat(
        [v[sentinel], torch.zeros(int(sentinel.sum()), 3, device=device, dtype=torch.long)], 1
    ).to(torch.uint8)
    stats = {
        "base": torch.where(sentinel, SENTINEL, base),
        "pos": pos,
        "neg": neg,
        "sentinels": int(sentinel.sum()),
        "sign": bool((v[sentinel] >= 0x80).any()),
        "nan": bool(((v[sentinel] & 0x7F) == 0x7F).any()),
    }
    return torch.stack([lo, hi], 1), table, stats


def pack(scales: Tensor) -> tuple[Tensor, Tensor, int]:
    rows = scales.shape[0]
    words = torch.empty(rows * LANES * 2, device=device, dtype=torch.int32)
    offsets = torch.empty(rows + 1, device=device, dtype=torch.int32)
    count = C.c_uint32()
    call("gl_pack_head_scales", ptr(scales), ptr(words), ptr(offsets), rows, C.byref(count))
    table = torch.zeros(max(count.value, 1), 16, **u8)
    call("gl_fill_head_exceptions", ptr(scales), ptr(words), ptr(offsets), ptr(table), rows)
    return words, table, count.value


def activations(kind: str, seed: int) -> Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(WIDTH, device=device, generator=g)
    if kind == "heavy-tail":
        # A few hidden dimensions dominate, as after the final norm.
        x *= torch.where(torch.arange(WIDTH, device=device) % 97 == 0, 40.0, 0.5)
    return x.to(torch.bfloat16)


def check(name: str, weights: Tensor, scales: Tensor, global_scale: float, expect: Expect) -> None:
    words, table, count = pack(scales)
    ref_words, ref_table, stats = reference(scales)
    assert count == stats["sentinels"], (
        f"{name}: {count} exception lanes, expected {stats['sentinels']}"
    )
    assert torch.equal(words.view(-1, 2).long() & 0xFFFFFFFF, ref_words), (
        f"{name}: F4E words differ from the reference"
    )
    assert torch.equal(table[:count], ref_table), (
        f"{name}: exception table differs from the reference"
    )
    assert expect(stats), f"{name}: regime misses its case"
    rows = scales.shape[0]
    for kind, seed in (("normal", 1), ("heavy-tail", 2)):
        x = activations(kind, seed)
        want = torch.full((rows,), float("nan"), device=device, dtype=torch.bfloat16)
        got = torch.full_like(want, -1.0)
        call(
            "gl_gemv4",
            ptr(weights),
            ptr(scales),
            C.c_float(global_scale),
            ptr(x),
            ptr(want),
            rows,
            WIDTH,
        )
        call(
            "gl_head_f4e",
            ptr(weights),
            ptr(words),
            ptr(table),
            C.c_float(global_scale),
            ptr(x),
            ptr(got),
            rows,
        )
        torch.cuda.synchronize()
        bad = int((got.view(torch.int16) != want.view(torch.int16)).sum())
        assert bad == 0, f"{name} {kind}: {bad} of {rows} logits differ"
    print(f"{name:10} rows {rows:6}  exception lanes {stats['sentinels']:7}  logits match")


def edge_lanes() -> Tensor:
    """Return the lanes at the limits of the encoding.

    Sentinel bases, full nibble fields, both escape directions at both ends,
    ranges one past each limit, zero and subnormal codes, sign bits and NaN.
    """

    def fill(c: int) -> list[int]:
        return [c] * CODES

    out = [fill(0x7E), fill(0x7F), fill(0x00), fill(0x80), fill(0xFF)]
    lane = fill(0x7E)
    lane[3] = lane[12] = 0x7F
    out.append(lane)
    lane = fill(0x6F)
    lane[0] = 0x60
    out.append(lane)
    for k in (0, 12):
        for d in (16, 31, 32, -1, -16, -17):
            lane = fill(0x50)
            lane[(k + 5) % CODES] = 0x5F
            lane[k] = 0x50 + d
            out.append(lane)
    lane = fill(0x40)
    lane[6:] = [0x5F] * 7
    out.append(lane)
    out.append([*lane[:12], 0x60])
    out.append([*fill(0x5F)[:12], 0x40])
    lane = fill(0x50)
    lane[2], lane[9] = 0x60, 0x61
    out.append(lane)
    out.append([k % 8 for k in range(CODES)])
    lane = fill(0x5C)
    lane[7] = 0xDC
    out.append(lane)
    lane = fill(0x6E)
    lane[0], lane[1] = 0x7E, 0x7F
    out.append(lane)
    return torch.tensor(out, device=device)


def regimes(rows: int) -> Iterator[tuple[str, Tensor, Expect]]:
    g = torch.Generator(device=device).manual_seed(17)
    n = rows * LANES

    def randint(high: int, shape: tuple[int, ...]) -> Tensor:
        return torch.randint(high, shape, device=device, generator=g)

    def rand(shape: tuple[int, ...]) -> Tensor:
        return torch.rand(shape, device=device, generator=g)

    yield (
        "narrow",
        (0x58 + randint(9, (rows, GROUPS))).to(torch.uint8),
        lambda s: s["sentinels"] == 0 and not (s["pos"] != 15).any(),
    )

    realistic = 0x5C + 2.5 * torch.randn(rows, GROUPS, device=device, generator=g)
    realistic = realistic.clamp(0x48, 0x7E).long()
    realistic = torch.where(
        rand((rows, GROUPS)) < 1 / 200, 0x40 + randint(0x3F, (rows, GROUPS)), realistic
    ).to(torch.uint8)
    yield "realistic", realistic, lambda s: s["sentinels"] > 0 and (s["pos"] != 15).any()

    # Every lane spans its full field width, and half of them carry one code
    # 16 to 31 steps beyond the nibble range in either direction.
    lane = torch.arange(n, device=device)
    base = 16 + randint(0x50, (n,))
    span = torch.where(rand((n,)) < 0.75, 16, 32)
    wide = base[:, None] + (rand((n, CODES)) * span[:, None]).long()
    wide[lane, randint(CODES, (n,))] = base
    wide[lane, randint(CODES, (n,))] = base + span - 1
    d = 16 + randint(16, (n,))
    escaped = rand((n,)) < 0.5
    outlier = base + torch.where(rand((n,)) < 0.5, d, -d)
    wide[lane[escaped], randint(CODES, (n,))[escaped]] = outlier[escaped]
    yield (
        "wide",
        from_lanes((wide & 0xFF).to(torch.uint8)),
        lambda s: (
            s["sentinels"] > 0
            and (s["neg"] == 1).any()
            and ((s["pos"] != 15) & (s["neg"] == 0)).any()
        ),
    )

    yield (
        "extreme",
        randint(256, (rows, GROUPS)).to(torch.uint8),
        lambda s: s["sign"] and s["nan"] and s["sentinels"] > n // 2,
    )

    edges = to_lanes(realistic).clone()
    every_third = torch.arange(0, n, 3, device=device)
    table = edge_lanes()
    edges[every_third] = table[(every_third // 3) % len(table)].to(torch.uint8)
    yield (
        "edges",
        from_lanes(edges),
        lambda s: (
            s["sign"]
            and s["nan"]
            and (s["base"] == 0x70).any()
            and all(((s["pos"] == k) & (s["neg"] == d)).any() for k in (0, 12) for d in (0, 1))
        ),
    )


for name, scales, expect in regimes(ROWS):
    weights = torch.randint(256, (ROWS, WIDTH // 2), **u8)
    check(name, weights, scales, 3.1 / (448 * 6), expect)

index = json.loads((CHECKPOINT / "model.safetensors.index.json").read_text())["weight_map"]


def tensor(name: str) -> Tensor:
    with safe_open(CHECKPOINT / index[name], framework="pt", device="cpu") as file:
        return file.get_tensor(name)


head = tensor("lm_head.weight").to(device)
head_scales = tensor("lm_head.weight_scale").view(torch.uint8).to(device).contiguous()
check(
    "checkpoint",
    head,
    head_scales,
    tensor("lm_head.weight_scale_2").item(),
    lambda s: s["sentinels"] > 0 and (s["pos"] != 15).any(),
)
print("PASS: compressed head scales")

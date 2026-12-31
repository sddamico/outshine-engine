"""Compare the CUDA ABI against independent Torch calculations on the actual GPU."""

import ctypes as C
import itertools
import pathlib
import random
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import torch
from torch import Tensor

type Json = dict[str, Any]

ROOT = pathlib.Path(__file__).resolve().parents[1]
lib = C.CDLL(str(ROOT / "artifacts/liboutshine_cuda.so"))
lib.gl_error.restype = C.c_char_p
lib.gl_attention_workspace.restype = C.c_size_t
lib.gl_history_codes.restype = C.c_size_t


def call(name: str, *args: object) -> None:
    status = getattr(lib, name)(*args)
    if status:
        raise RuntimeError(lib.gl_error().decode())


def ptr(t: Tensor | None) -> C.c_void_p:
    return C.c_void_p(t.data_ptr()) if t is not None else C.c_void_p()


torch.manual_seed(17)
device = "cuda"
dtype = torch.bfloat16
for mode in [0, 1, 3]:
    x = torch.randn(7, 6656, device=device, dtype=dtype)
    w = torch.randn(6656, device=device, dtype=dtype)
    b = torch.randn_like(w) if mode == 3 else None
    out = torch.empty_like(x)
    eps = 1e-5
    call("gl_norm", ptr(x), ptr(w), ptr(b), ptr(out), 7, 6656, C.c_float(eps), mode)
    if mode == 1:
        residual = torch.randn_like(x)
        fused = residual.clone()
        expected_sum = residual + out
        call("gl_post_norm", ptr(x), ptr(w), ptr(residual), 7, C.c_float(eps))
        assert torch.equal(residual, expected_sum), "post-norm must round before residual addition"
        gain = torch.randn_like(w)
        next_x, ref = torch.empty_like(x), torch.empty_like(x)
        call("gl_norm", ptr(residual), ptr(gain), None, ptr(ref), 7, 6656, C.c_float(1e-6), 1)
        call(
            "gl_residual_norm",
            ptr(x),
            ptr(w),
            ptr(fused),
            7,
            C.c_float(eps),
            ptr(gain),
            ptr(next_x),
            C.c_float(1e-6),
            None,
            False,  # noqa: FBT003 - an argument of the C function
        )
        assert torch.equal(residual, fused) and torch.equal(next_x, ref)
    xf = x.float()
    if b is not None:
        centered = xf - xf.mean(-1, keepdim=True)
        expected = centered * (centered.square().mean(-1, keepdim=True) + eps).rsqrt()
        expected = expected * w.float() + b.float()
    else:
        expected = xf * (xf.square().mean(-1, keepdim=True) + eps).rsqrt()
        expected = expected * (w.float() + (1 if mode == 1 else 0))
    torch.testing.assert_close(out, expected.to(dtype), atol=0.03125, rtol=0.008)

# The mean and the variance share the memory of a block, so a warp that falls behind can take
# one for the other. That happens to a few rows in a million.
x = torch.randn(5236, 1536, device=device, dtype=dtype) + 1
w, b = torch.randn(2, 1536, device=device, dtype=dtype)
first = torch.empty_like(x)
out = torch.empty_like(x)
for i in range(1000):
    call("gl_norm", ptr(x), ptr(w), ptr(b), ptr(out if i else first), *x.shape, C.c_float(1e-5), 3)
    assert i == 0 or torch.equal(out, first), "the norm of the same rows changed"

for rows in (1, 24, 64):
    w = torch.randn(6656, device=device, dtype=dtype)
    gain = torch.randn_like(w)
    x = torch.randn(rows, 6656, device=device, dtype=dtype)
    residual = torch.randn_like(x)
    fused = residual.clone()
    ref, actual = torch.empty_like(x), torch.empty_like(x)
    call("gl_post_norm", ptr(x), ptr(w), ptr(residual), rows, C.c_float(1e-5))
    call("gl_norm", ptr(residual), ptr(gain), None, ptr(ref), rows, 6656, C.c_float(1e-6), 1)
    hints = [(None, False)]
    if rows == 1:
        weights = torch.empty(6656 * 19968 // 2 // 64 * 63, device=device, dtype=torch.uint8)
        hints += [(ptr(weights), False), (ptr(weights), True)]
    for weight, early in hints:
        y = fused.clone()
        actual.fill_(float("nan"))
        call(
            "gl_residual_norm",
            ptr(x),
            ptr(w),
            ptr(y),
            rows,
            C.c_float(1e-5),
            ptr(gain),
            ptr(actual),
            C.c_float(1e-6),
            weight,
            early,
        )
        assert torch.equal(y, residual) and torch.equal(actual, ref)

for rows in (1, 16, 144):
    width = 19968
    gate = torch.randn(rows, width, device=device, dtype=dtype) * 4
    up = torch.randn_like(gate)
    product = torch.empty_like(up)
    call("gl_element", ptr(gate), ptr(up), ptr(product), up.numel(), 1, C.c_float(1.0))
    packed = torch.empty(rows, width // 2, device=device, dtype=torch.uint8)
    scales = torch.zeros((rows + 127) // 128 * 128, width // 16, device=device, dtype=torch.uint8)
    fused, fused_scales = torch.empty_like(packed), torch.zeros_like(scales)
    scale = C.c_float(0.0137)
    call("gl_quant4", ptr(product), ptr(packed), ptr(scales), rows, width, scale, None, None)
    call("gl_quant4", ptr(gate), ptr(fused), ptr(fused_scales), rows, width, scale, ptr(up), None)
    assert torch.equal(fused, packed) and torch.equal(fused_scales, scales)


class Projection(C.Structure):
    _fields_ = [
        ("w", C.c_void_p),
        ("s", C.c_void_p),
        ("out", C.c_void_p),
        ("global_scale", C.c_float),
    ]


def check_draft_kv() -> None:
    m, k = 1024, 6656
    u8: Json = {"dtype": torch.uint8, "device": device}
    w = torch.randint(256, (10, m, k // 2), **u8)
    scales = torch.randint(127, (10, m, k // 16), **u8)
    x = torch.randn(16, k, dtype=dtype, device=device)
    out = torch.empty(10, 16, m, dtype=dtype, device=device)
    args = (Projection * 10)(
        *(Projection(ptr(w[i]), ptr(scales[i]), ptr(out[i]), 0.001 + i * 0.0001) for i in range(10))
    )
    ref = torch.empty_like(out)
    for n in (1, 8, 9, 16):
        for i in range(10):
            call(
                "dr_gemm4",
                ptr(w[i]),
                ptr(scales[i]),
                C.c_float(args[i].global_scale),
                ptr(x),
                ptr(ref[i]),
                m,
                n,
                k,
                0,
            )
        for count in (2, 10):
            out.fill_(float("nan"))
            call("dr_kv", args, count, ptr(x), n)
            assert torch.equal(out[:count, :n], ref[:count, :n])
            assert out[count:].isnan().all() and out[:, n:].isnan().all()


check_draft_kv()


def check_projections() -> None:
    x = torch.randn(6656, device=device, dtype=dtype)
    args = (Projection * 4)()
    matrices = []
    for i, rows in enumerate((4096, 4096, 256, 256)):
        w = torch.randint(256, (rows, 3328), device=device, dtype=torch.uint8)
        s = torch.randint(127, (rows, 416), device=device, dtype=torch.uint8)
        y = torch.empty(rows, device=device, dtype=dtype)
        ref = torch.empty_like(y)
        scale = C.c_float(0.00013 * (i + 1))
        call("gl_gemv4", ptr(w), ptr(s), scale, ptr(x), ptr(ref), rows, 6656)
        matrices.append((w, s, y, ref))
        args[i] = Projection(ptr(w), ptr(s), ptr(y), scale)
    call("gl_project_attention", ptr(x), args)
    for _, _, y, ref in matrices:
        assert torch.equal(y, ref), "combined projection changed BF16 outputs"


check_projections()

ctx = C.c_void_p()
call("gl_init", C.byref(ctx))
levels = torch.tensor(
    [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device=device
)


def nvfp4(packed: Tensor, scales: Tensor) -> Tensor:
    codes = torch.stack([packed & 15, packed >> 4], -1).flatten(1)
    return levels[codes.long()] * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1)


def check_rounding(new: Tensor, old: Tensor, exact: Tensor, name: str) -> None:
    """Let `new` round differently from `old`, but not wrongly more often."""
    nearest = exact.float().to(dtype)
    wrong, allowed = ((out != nearest).sum().item() for out in (new, old))
    assert wrong <= allowed, f"{name}: {wrong} instead of {allowed} of {new.numel()} misrounded"
    # A misrounded output lies just past the half unit that bounds the others.
    assert (new - exact).abs().max() <= 1.01 * (old - exact).abs().max(), name


def check_short_projections() -> None:
    """Check attention projections of up to 16 rows against cuBLAS over the same BF16 weights."""
    u8: Json = {"dtype": torch.uint8, "device": device}
    scale = C.c_float(0.00013)
    for width, heights in ((6656, (4096, 4096, 256, 256)), (4096, (6656,))):
        x = torch.randn(16, width, device=device) * torch.randn(width, device=device).exp()
        x = x.to(dtype)
        matrices, cublas, exact = [], [], []
        for height in heights:
            packed = torch.randint(256, (height, width // 2), **u8)
            scales = torch.randint(20, 100, (height, width // 16), **u8)
            dense = torch.empty(height, width, dtype=dtype, device=device)
            call(
                "gl_dequant",
                ptr(packed),
                ptr(scales),
                ptr(dense),
                C.c_size_t(dense.numel()),
                0,
                scale,
            )
            out = torch.empty(16, height, dtype=dtype, device=device)
            call("gl_matmul16", ctx, ptr(dense), ptr(x), ptr(out), height, 16, width)
            matrices.append((packed, scales))
            cublas.append(out)
            exact.append(x.double() @ dense.double().T)
        for n in (16, 8, 3):
            outs = [torch.full_like(out, float("nan")) for out in cublas]
            projections = (Projection * len(heights))(
                *(
                    Projection(ptr(w), ptr(s), ptr(out), scale)
                    for (w, s), out in zip(matrices, outs, strict=True)
                )
            )
            if len(heights) == 4:
                call("gl_project_attention_rows", ptr(x), projections, n)
            else:
                call("gl_gemm4_rows", projections, ptr(x), heights[0], n, width)
            new, old, reference = (torch.cat(parts, 1) for parts in (outs, cublas, exact))
            check_rounding(new[:n], old[:n], reference[:n], f"{n} rows of {width}")
            assert new[n:].isnan().all()


def check_verify_head() -> None:
    """Check the head of a verification pass against the one of single-token decode."""
    # The last block of vocabulary is incomplete.
    vocab, width, scale = 65536 + 16, 6656, 0.00171
    packed = torch.randint(256, (vocab, width // 2), dtype=torch.uint8, device=device)
    scales = torch.randint(127, (vocab, width // 16), dtype=torch.uint8, device=device)
    x = torch.randn(40, width, dtype=dtype, device=device)
    # One context in three places of a pass, two of them in one batch.
    x[17] = x[39] = x[2]
    exact = torch.cat(
        [
            x.double() @ (nvfp4(w, s) * scale).to(dtype).double().T
            for w, s in zip(packed.split(8192), scales.split(8192), strict=True)
        ],
        1,
    )
    decoded = torch.empty(40, vocab, dtype=dtype, device=device)
    for row, out in zip(x, decoded, strict=True):
        call(
            "gl_gemv4", ptr(packed), ptr(scales), C.c_float(scale), ptr(row), ptr(out), vocab, width
        )

    def verify(n: int) -> Tensor:
        logits = torch.full_like(decoded, float("nan"))
        call(
            "gl_head_rows",
            ptr(packed),
            ptr(scales),
            C.c_float(scale),
            ptr(x),
            ptr(logits),
            vocab,
            width,
            n,
        )
        assert logits[n:].isnan().all()
        return logits[:n]

    logits = verify(40)
    check_rounding(logits, decoded, exact, "head")
    assert torch.equal(logits[2], logits[17]) and torch.equal(logits[2], logits[39])
    for n in (1, 2, 8, 9, 15, 16, 31, 32):
        assert torch.equal(verify(n), logits[:n]), f"logits depend on verifying {n} rows"


check_short_projections()
check_verify_head()


def check_terms(rows: int, width: int, heights: tuple[int, ...]) -> None:
    """Check projections of BF16 rows as products of two NVFP4 terms."""
    u8: Json = {"device": device, "dtype": torch.uint8}
    x = (
        torch.randn(rows, width, device=device)
        * torch.logspace(-3, 3, rows, device=device)[:, None]
    )
    x = (x * torch.logspace(-2, 0, width // 16, device=device).repeat_interleave(16)).to(dtype)
    # Second terms start at the next block of 128 rows of scales.
    second = -(-rows // 128) * 128
    packed = torch.zeros(second + rows, width // 2, **u8)
    xs = torch.zeros(2 * second, width // 16, **u8)
    inverse = torch.empty(rows, device=device)
    call("gl_quant4_terms", ptr(x), ptr(packed), ptr(xs), ptr(inverse), rows, width)
    row_scales = xs.view(-1, width // 64, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(2 * second, -1)
    terms = nvfp4(packed, row_scales[: second + rows])
    decoded = (terms[:rows] + terms[second:]) * inverse[:, None]
    # The terms add up to the row within a thirtieth of each group's largest value.
    error = (decoded - x.float()).view(rows, -1, 16).abs().amax(-1)
    assert (error <= x.float().view(rows, -1, 16).abs().amax(-1) / 30).all()

    parts, weights, outs = len(heights), [], []
    for height in heights:
        w = torch.randint(256, (height, width // 2), **u8)
        scales = torch.randint(20, 74, (height, width // 16), **u8)
        swizzled = torch.empty_like(scales)
        call("gl_swizzle", ptr(scales), ptr(swizzled), height, width // 16)
        weights.append((w, scales, swizzled))
        outs.append(torch.full((rows + 1, height), float("nan"), device=device, dtype=dtype))
    alphas = [0.013 + 0.004 * i for i in range(parts)]

    def pointers(tensors: Iterable[Tensor]) -> C.Array[C.c_void_p]:
        return (C.c_void_p * parts)(*(t.data_ptr() for t in tensors))

    def multiply(outs: list[Tensor]) -> None:
        call(
            "gl_multiply_terms",
            ctx,
            pointers(w for w, _, _ in weights),
            pointers(s for _, _, s in weights),
            (C.c_float * parts)(*alphas),
            (C.c_int * parts)(*heights),
            pointers(outs),
            parts,
            ptr(packed),
            ptr(xs),
            ptr(inverse),
            rows,
            width,
        )

    multiply(outs)
    for (w, scales, _), out, alpha in zip(weights, outs, alphas, strict=True):
        weight = nvfp4(w, scales)
        expected = decoded @ weight.T * alpha
        # FP32 sums, then one BF16 rounding.
        slack = expected.abs() / 256 + 1e-5 * alpha * decoded.norm(dim=1)[:, None] * weight.norm(
            dim=1
        )
        assert ((out[:rows].float() - expected).abs() <= slack).all(), (
            f"{rows} rows of {width} differ"
        )
        assert out[rows:].isnan().all(), "wrote past the last row"
    # The product starts while its rows are still being encoded, and must not
    # read what the buffers held before.
    other = x.flip(0)
    for _ in range(4):
        call("gl_quant4_terms", ptr(other), ptr(packed), ptr(xs), ptr(inverse), rows, width)
        call("gl_quant4_terms", ptr(x), ptr(packed), ptr(xs), ptr(inverse), rows, width)
        again = [torch.empty_like(out) for out in outs]
        multiply(again)
        for out, repeated in zip(outs, again, strict=True):
            assert torch.equal(repeated[:rows], out[:rows]), f"stale rows of {width} at {rows}"


# Every tile shape, and more tiles than the GPU has SMs.
for rows in (17, 32, 100, 190, 250, 380, 500, 700, 1000):
    check_terms(rows, 6656, (4096, 4096, 256, 256))
    check_terms(rows, 4096, (6656,))
    check_terms(rows, 33280, (6656,))


def check_prefill_mlp(tokens: int) -> None:
    """Check the feed-forward kernels of long passes against the products one by one."""
    u8: Json = {"device": device, "dtype": torch.uint8}
    hidden, inner = 6656, 19968
    padded = -(-tokens // 128) * 128

    def rows_of(count: int, width: int) -> list[Tensor]:
        return [torch.zeros(count, width // 2, **u8), torch.zeros(padded, width // 16, **u8)]

    def matrix(height: int, width: int) -> tuple[Tensor, Tensor, Tensor]:
        scales = torch.randint(20, 74, (height, width // 16), **u8)
        swizzled = torch.empty_like(scales)
        call("gl_swizzle", ptr(scales), ptr(swizzled), height, width // 16)
        return torch.randint(256, (height, width // 2), **u8), scales, swizzled

    x = torch.randn(tokens, hidden, device=device, dtype=dtype)
    up, gate, down = matrix(inner, hidden), matrix(inner, hidden), matrix(hidden, inner)
    alphas = (C.c_float * 2)(0.0013, 0.0017)
    in_scale, product_scale = C.c_float(0.125), C.c_float(0.0137)
    packed, xs = rows_of(tokens, hidden)
    call("gl_quant4", ptr(x), ptr(packed), ptr(xs), tokens, hidden, in_scale, None, None)
    outs = [torch.empty(tokens, inner, device=device, dtype=dtype) for _ in range(2)]
    for (w, _, ws), out, alpha in zip((up, gate), outs, alphas, strict=True):
        call(
            "gl_matmul4",
            ctx,
            ptr(w),
            ptr(ws),
            ptr(packed),
            ptr(xs),
            ptr(out),
            inner,
            tokens,
            hidden,
            C.c_float(alpha),
        )
    expected, expected_scales = rows_of(tokens, inner)
    call(
        "gl_quant4",
        ptr(outs[1]),
        ptr(expected),
        ptr(expected_scales),
        tokens,
        inner,
        product_scale,
        ptr(outs[0]),
        None,
    )

    codes, scales = rows_of(tokens + 1, inner)
    codes[tokens:] = 0xA5
    call(
        "gl_prefill_gate_up",
        ctx,
        (C.c_void_p * 2)(up[0].data_ptr(), gate[0].data_ptr()),
        (C.c_void_p * 2)(up[2].data_ptr(), gate[2].data_ptr()),
        alphas,
        ptr(packed),
        ptr(xs),
        ptr(codes),
        ptr(scales),
        product_scale,
        inner,
        tokens,
        hidden,
    )
    assert torch.equal(codes[:tokens], expected), f"codes of {tokens} rows differ"
    assert torch.equal(scales, expected_scales), f"scales of {tokens} rows differ"
    assert (codes[tokens:] == 0xA5).all(), "wrote past the last row"

    out = torch.full((tokens + 1, hidden), float("nan"), device=device, dtype=dtype)
    alpha = 0.0011
    call(
        "gl_prefill_down",
        ctx,
        ptr(down[0]),
        ptr(down[2]),
        C.c_float(alpha),
        ptr(codes),
        ptr(scales),
        ptr(out),
        hidden,
        tokens,
        inner,
    )
    row_scales = scales.view(-1, inner // 64, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(padded, -1)
    rows, weight = nvfp4(codes[:tokens], row_scales[:tokens]), nvfp4(down[0], down[1])
    exact = rows @ weight.T * alpha
    # FP32 sums, then one BF16 rounding.
    slack = exact.abs() / 256 + 1e-5 * alpha * rows.norm(dim=1)[:, None] * weight.norm(dim=1)
    assert ((out[:tokens].float() - exact).abs() <= slack).all(), f"{tokens} rows differ"
    assert out[tokens:].isnan().all(), "wrote past the last row"


# Tiles have 192 rows: one short last tile, one of a few rows, and none.
for rows in (1040, 1156, 1536):
    check_prefill_mlp(rows)


class TreeRows(C.Structure):
    _fields_ = [("reads", C.c_uint32 * 32), ("depth", C.c_uint8 * 32)]


def tree_rows(parents: list[int]) -> TreeRows:
    tree = TreeRows()
    tree.reads[0] = 1
    for row in range(1, len(parents)):
        tree.reads[row] = tree.reads[parents[row]] | 1 << row
        tree.depth[row] = tree.depth[parents[row]] + 1
    return tree


class TilePages(C.Structure):
    _fields_ = [
        ("tiles", C.c_void_p),
        ("slots", C.c_int),
        ("page_slots", C.c_int),
        ("stride", C.c_int),
    ]


class HistoryCodes(C.Structure):
    _fields_ = [("layout", TilePages), ("first", C.c_int), ("end", C.c_int), ("pages", C.c_void_p)]


# The tensor owns the tiles.
def history_codes(positions: int) -> tuple[HistoryCodes, Tensor]:
    codes = HistoryCodes()
    size = lib.gl_history_codes(C.byref(codes), positions)
    tiles = torch.randint(256, (size,), device=device, dtype=torch.uint8)
    codes.layout.tiles = tiles.data_ptr()
    return codes, tiles


def check_gated_attention(name: str, out: Tensor, *args: object) -> None:
    gate, expected = torch.randn_like(out), torch.empty_like(out)
    call(name, *args, None)
    original = out.clone()
    call("gl_element", ptr(out), ptr(gate), ptr(expected), out.numel(), 2, C.c_float(1.0))
    call(name, *args, ptr(gate))
    assert torch.equal(out, expected)
    out.copy_(original)


def attention_workspace(qh: int) -> Tensor:
    return torch.empty(lib.gl_attention_workspace(qh), device=device, dtype=torch.uint8)


def reference_attention(q: Tensor, kc: Tensor, vc: Tensor, pos: int, window: int) -> Tensor:
    qh, kvh, dim = q.shape[0], kc.shape[1], kc.shape[2]
    slots = torch.arange(max(0, pos - window + 1), pos + 1, device=device) % kc.shape[0]
    ks = kc[slots].float().repeat_interleave(qh // kvh, dim=1)
    vs = vc[slots].float().repeat_interleave(qh // kvh, dim=1)
    scores = torch.einsum("hd,thd->ht", q.float(), ks) / dim**0.5
    return torch.einsum("ht,thd->hd", scores.softmax(-1), vs).to(dtype)


capacity, window, qh, kvh, dim = 7, 5, 32, 2, 128
kc = torch.zeros(capacity, kvh, dim, device=device, dtype=dtype)
vc = torch.zeros_like(kc)
workspace = attention_workspace(qh)
for pos in range(12):
    k = torch.randn(kvh, dim, device=device, dtype=dtype)
    v = torch.randn_like(k)
    q = torch.randn(qh, dim, device=device, dtype=dtype)
    out = torch.empty_like(q)
    call("gl_cache_rows", ptr(k), ptr(v), ptr(kc), ptr(vc), pos, 1, capacity, kvh * dim)
    check_gated_attention(
        "gl_attention",
        out,
        ptr(q),
        ptr(kc),
        ptr(vc),
        ptr(out),
        ptr(workspace),
        pos,
        capacity,
        window,
        qh,
        kvh,
        dim,
    )
    torch.testing.assert_close(
        out, reference_attention(q, kc, vc, pos, window), atol=0.015625, rtol=0.015625
    )

# Long contexts cross split-KV chunk boundaries, the 64-split cap, and the
# sliding ring wrap. Unwritten slots hold NaN so reading one fails the check.
# The query scale makes softmax peaky, exercising max-subtraction across splits.
qh, kvh = 16, 2
workspace = attention_workspace(qh)
for capacity, window, positions in [
    (2048, 2048, [0, 127, 128, 129, 1000, 2047, 2048, 3001, 8191]),
    (2368, 2048, [1000, 2047, 2048, 2400, 8191]),
    (32768, 32768, [4095, 20000, 32767, 40000]),
]:
    kc = torch.full((capacity, kvh, dim), float("nan"), device=device, dtype=dtype)
    vc = torch.full_like(kc, float("nan"))
    written = 0
    for pos in positions:
        for t in range(written, pos + 1, capacity):
            n = min(capacity, pos + 1 - t)
            slots = torch.arange(t, t + n, device=device) % capacity
            kc[slots] = torch.randn(n, kvh, dim, device=device, dtype=dtype)
            vc[slots] = torch.randn(n, kvh, dim, device=device, dtype=dtype)
        written = pos + 1
        for q_scale in [1, 8]:
            q = (torch.randn(qh, dim, device=device) * q_scale).to(dtype)
            out = torch.empty_like(q)
            check_gated_attention(
                "gl_attention",
                out,
                ptr(q),
                ptr(kc),
                ptr(vc),
                ptr(out),
                ptr(workspace),
                pos,
                capacity,
                window,
                qh,
                kvh,
                dim,
            )
            torch.testing.assert_close(
                out, reference_attention(q, kc, vc, pos, window), atol=0.015625, rtol=0.015625
            )

# Chunked prefill must agree with token-by-token decode: RoPE bit-for-bit,
# and attention across sliding-ring wraparound, including chunks longer than
# the ring and the first chunk after a populated cache.
heads, dim = 32, 128
for theta in (0.0, 500000.0):
    q = torch.randn(9, heads, dim, device=device, dtype=dtype)
    k = torch.randn(9, 2, dim, device=device, dtype=dtype)
    v = torch.randn_like(k)
    eps = C.c_float(1e-6)
    args = (eps, C.c_float(theta), C.c_float(3.87))
    expected_q, expected_k = q.clone(), k.clone()
    for x, scale in [(expected_q, 3.87), (expected_k, 1.0)]:
        call("gl_norm", ptr(x), None, None, ptr(x), 9 * x.size(1), dim, eps, 0)
        call("gl_rope_rows", ptr(x), 9, x.size(1), dim, 37, C.c_float(theta), C.c_float(scale))
    rows, keys = q.clone(), k.clone()
    call("gl_prepare_qk", ptr(rows), ptr(keys), None, None, None, 9, heads, 2, 37, 0, *args)
    assert torch.equal(rows, expected_q) and torch.equal(keys, expected_k)
    rows, keys = q.clone(), k.clone()
    kc = torch.zeros(46, 2, dim, device=device, dtype=dtype)
    vc = torch.zeros_like(kc)
    call(
        "gl_prepare_qk", ptr(rows), ptr(keys), ptr(v), ptr(kc), ptr(vc), 9, heads, 2, 37, 46, *args
    )
    assert torch.equal(rows, expected_q) and torch.equal(keys, expected_k)
    assert torch.equal(kc[37:], expected_k) and torch.equal(vc[37:], v)
    assert not kc[:37].any() and not vc[:37].any()
    kc, vc = torch.zeros_like(k[:4]), torch.zeros_like(v[:4])
    for i in range(9):
        pos = 37 + i
        call(
            "gl_prepare_qk",
            ptr(q[i]),
            ptr(k[i]),
            ptr(v[i]),
            ptr(kc),
            ptr(vc),
            1,
            heads,
            2,
            pos,
            4,
            *args,
        )
        assert torch.equal(q[i], expected_q[i])
        assert torch.equal(kc[pos % 4], expected_k[i]) and torch.equal(vc[pos % 4], v[i])
    # A tree row keeps its slot and takes the position of its depth.
    parents = [0, 0, 1, 0, 2, 3, 3, 6, 4]
    depth = [0] * 9
    for row in range(1, 9):
        depth[row] = depth[parents[row]] + 1
    tree = tree_rows(parents)
    rows, keys = q.clone(), k.clone()
    kc = torch.zeros(46, 2, dim, device=device, dtype=dtype)
    vc = torch.zeros_like(kc)
    call(
        "gl_prepare_tree_qk",
        ptr(rows),
        ptr(keys),
        ptr(v),
        ptr(kc),
        ptr(vc),
        9,
        heads,
        2,
        37,
        46,
        *args,
        C.byref(tree),
    )
    for i in range(9):
        alone_q, alone_k = q[i].clone(), k[i].clone()
        call(
            "gl_prepare_qk",
            ptr(alone_q),
            ptr(alone_k),
            None,
            None,
            None,
            1,
            heads,
            2,
            37 + depth[i],
            0,
            *args,
        )
        assert (
            torch.equal(rows[i], alone_q)
            and torch.equal(kc[37 + i], alone_k)
            and torch.equal(vc[37 + i], v[i])
        )

# Fused decode must match prepare_qk followed by attention bit for bit.
qh, kvh, capacity, window = 32, 2, 2368, 2048
workspace = attention_workspace(qh)
gate = torch.randn(qh, dim, device=device, dtype=dtype)
# An extra row selects the generic warp kernel as a reference for the
# 6656-row output projection. Keep the actual launch adjacent to attention.
out_w = torch.randint(256, (6657, 2048), device=device, dtype=torch.uint8)
out_s = torch.randint(127, (6657, 256), device=device, dtype=torch.uint8)
out_scale = C.c_float(0.00017)
projected = torch.empty(6656, device=device, dtype=dtype)
reference = torch.empty(6657, device=device, dtype=dtype)
mlp_weights = torch.zeros((2, 19968, 3328), device=device, dtype=torch.uint8)
projection = Projection(ptr(out_w), ptr(out_s), ptr(projected), out_scale)
for pos in (0, 15, 152, 300, 536, 1000, 2100, 8000):
    kc = torch.randn(capacity, kvh, dim, device=device, dtype=dtype)
    vc = torch.randn_like(kc)
    q = torch.randn(qh, dim, device=device, dtype=dtype)
    k = torch.randn(kvh, dim, device=device, dtype=dtype)
    v = torch.randn_like(k)
    q2, k2, kc2, vc2 = q.clone(), k.clone(), kc.clone(), vc.clone()
    expected, out = torch.empty_like(q), torch.empty_like(q)
    call(
        "gl_prepare_qk",
        ptr(q2),
        ptr(k2),
        ptr(v),
        ptr(kc2),
        ptr(vc2),
        1,
        qh,
        kvh,
        pos,
        capacity,
        *args,
    )
    call(
        "gl_attention",
        ptr(q2),
        ptr(kc2),
        ptr(vc2),
        ptr(expected),
        ptr(workspace),
        pos,
        capacity,
        window,
        qh,
        kvh,
        dim,
        ptr(gate),
    )
    call("gl_gemv4", ptr(out_w), ptr(out_s), out_scale, ptr(expected), ptr(reference), 6657, 4096)
    for prefetch in (False, True):
        out.fill_(float("nan"))
        call(
            "gl_decode_attention",
            ptr(q),
            ptr(k),
            ptr(v),
            ptr(kc),
            ptr(vc),
            ptr(out),
            ptr(workspace),
            ptr(gate),
            pos,
            capacity,
            window,
            qh,
            kvh,
            dim,
            *args,
        )
        if prefetch:
            call(
                "gl_decode_output",
                ptr(out),
                C.byref(projection),
                ptr(mlp_weights[0]),
                ptr(mlp_weights[1]),
            )
        else:
            call(
                "gl_gemv4", ptr(out_w), ptr(out_s), out_scale, ptr(out), ptr(projected), 6656, 4096
            )
        assert torch.equal(projected, reference[:-1]), (
            f"output projection differs at {pos=} {prefetch=}"
        )
        assert torch.equal(out, expected) and torch.equal(kc, kc2) and torch.equal(vc, vc2)

vocab, width = 11, 6656
weights = torch.randint(0, 256, (vocab, width // 2), device=device, dtype=torch.uint8)
scales = torch.randint(0x20, 0x40, (vocab, width // 16), device=device, dtype=torch.uint8)
tokens = torch.tensor([3, 0, 10, 3, 7], device=device, dtype=torch.int32)
embedded = torch.empty(5, width, device=device, dtype=dtype)
call(
    "gl_embed_rows", ptr(weights), ptr(scales), C.c_float(0.5), ptr(embedded), ptr(tokens), 5, width
)
for i, t in enumerate(tokens.tolist()):
    single = torch.empty(width, device=device, dtype=dtype)
    call("gl_embed", ptr(weights), ptr(scales), C.c_float(0.5), ptr(single), t, width)
    assert torch.equal(single, embedded[i]), "embed_rows differs from embed"

ids = torch.empty(1, dtype=torch.int32, device=device)
for width in (103, 202752):
    scores = torch.full((width,), -float("inf"), device=device, dtype=dtype)
    for maximum in (-float("inf"), -0.5, 1.0):
        scores[7] = scores[width - 3] = maximum
        expected = width - 1 - scores.flip(0).argmax().item()
        call("gl_argmax", ctx, ptr(scores), ptr(ids), width, 0)
        scores[5] = 2
        call("gl_argmax", ctx, ptr(scores), ptr(ids), width, 1)
        first, second = C.c_int(), C.c_int()
        call("gl_wait_argmax", ctx, 0, C.byref(first))
        call("gl_wait_argmax", ctx, 1, C.byref(second))
        assert first.value == expected
        assert second.value == ids[0].item() == 5
        scores[5] = -float("inf")


def eight_bits(x: Tensor) -> Tensor:
    # BF16 values often fall halfway between two codes, so the scale has to round
    # as the kernel's does. Torch would evaluate 127 / top as a reciprocal.
    top = x.abs().amax(-1, keepdim=True)
    scale = torch.full_like(top, 127) / top
    return (x.double() * scale.double()).round().float() * top / 127


def attend(qkv: Iterable[Tensor], hidden: Tensor) -> Tensor:
    q, k, v = qkv
    out = torch.empty_like(q)
    for h in range(qh):
        scores = q[:, h] @ k[:, h * kvh // qh].T / dim**0.5
        out[:, h] = scores.masked_fill(hidden, -torch.inf).softmax(-1) @ v[:, h * kvh // qh]
    return out


# Eight-bit products add only the rounding of the attention weights.
def check_eight_bits(out: Tensor, expected: Tensor) -> None:
    error = (out.float() - expected).norm(dim=-1) / expected.norm(dim=-1)
    assert error.max() < 0.025 and error.mean() < 0.007, (error.max(), error.mean())


# Windows end inside a 128-key tile, chunks inside an 8-token block, and the ring
# wraps. Long chunks after a long history divide the keys over many blocks.
for window, capacity, chunks in [
    (40, 128, [7, 50, 3, 33, 1, 40, 17]),
    (200, 320, [64, 1, 100, 120]),
    (517, 1088, [512, 16, 1, 7, 500, 300]),
    (4096, 4096, [1024, 16, 1000, 64, 1024, 33, 1000, 16, 5]),
]:
    total = sum(chunks)
    # Heads range from flat averages to nearly picking one key.
    sharpness = torch.linspace(0.5, 6, qh, device=device)[:, None]
    q_all = (torch.randn(total, qh, dim, device=device) * sharpness).to(dtype)
    k_all = torch.randn(total, kvh, dim, device=device, dtype=dtype)
    v_all = torch.randn_like(k_all)
    kc = torch.zeros(capacity, kvh, dim, device=device, dtype=dtype)
    vc = torch.zeros_like(kc)
    out = torch.empty_like(q_all)
    pos = 0
    for n in chunks:
        q, k, v = (t[pos : pos + n].contiguous() for t in (q_all, k_all, v_all))
        chunk_out = torch.empty_like(q)
        check_gated_attention(
            "gl_prefill_attention",
            chunk_out,
            ptr(q),
            ptr(k),
            ptr(v),
            ptr(kc),
            ptr(vc),
            ptr(chunk_out),
            pos,
            n,
            capacity,
            window,
            qh,
            kvh,
            dim,
            ctx,
        )
        call("gl_cache_rows", ptr(k), ptr(v), ptr(kc), ptr(vc), pos, n, capacity, kvh * dim)
        out[pos : pos + n] = chunk_out
        pos += n
    position = torch.arange(total, device=device)
    distance = position[:, None] - position[None, :]
    hidden = (distance < 0) | (distance >= window)
    # Long chunks, and short ones after a long history, are computed from
    # eight-bit vectors.
    exact = [t.float() for t in (q_all, k_all, v_all)]
    starts = [sum(chunks[:i]) for i in range(len(chunks))]
    coarse = torch.cat(
        [
            torch.full((n,), n > 16 or min(start, window) >= 4096, device=device)
            for start, n in zip(starts, chunks, strict=True)
        ]
    )
    expected = torch.where(
        coarse[:, None, None], attend(map(eight_bits, exact), hidden), attend(exact, hidden)
    )
    check_eight_bits(out, expected)
    slots = torch.arange(max(0, total - capacity), total, device=device) % capacity
    assert torch.equal(kc[slots], k_all[max(0, total - capacity) :]), "cache_rows wrote wrong slots"
    assert torch.equal(vc[slots], v_all[max(0, total - capacity) :]), "cache_rows wrote wrong slots"

# With a million keys neither all codes nor the sums of all rows fit the scratch
# memory at once.
n, capacity = 1024, 1 << 20
pos = capacity - n
kv = [torch.randn(capacity, kvh, dim, device=device, dtype=dtype) for _ in range(2)]
q = (torch.randn(n, qh, dim, device=device) * sharpness).to(dtype)
gate = torch.randn_like(q)
out, gated = torch.empty_like(q), torch.empty_like(q)
for result, factor in ((out, None), (gated, gate)):
    call(
        "gl_prefill_attention",
        ptr(q),
        *(ptr(t[pos:].contiguous()) for t in kv),
        *map(ptr, kv),
        ptr(result),
        pos,
        n,
        capacity,
        capacity,
        qh,
        kvh,
        dim,
        ctx,
        ptr(factor),
    )
some = torch.cat([torch.arange(0, n, 97), torch.arange(1000, n)]).to(device)
hidden = pos + some[:, None] < torch.arange(capacity, device=device)
expected = attend((eight_bits(t.float()) for t in (q[some], *kv)), hidden)
check_eight_bits(out[some], expected)
check_eight_bits(gated[some], expected * gate[some].float().sigmoid())
# Kept codes need no scratch memory, so one launch reads them all and adds in
# another order.
codes, tiles = history_codes(capacity)
call(
    "gl_tree_attention",
    ptr(q),
    *(ptr(t[pos:].contiguous()) for t in kv),
    *map(ptr, kv),
    ptr(gated),
    pos,
    n,
    capacity,
    capacity,
    qh,
    kvh,
    dim,
    ctx,
    None,
    None,
    C.byref(codes),
)
check_eight_bits(gated[some], expected)
del kv, expected, codes, tiles

# Codes kept between passes must be those of the cache, through rewinds, writes that
# no batched pass sees, and wraps of both rings.
random.seed(5)
for window, capacity, longest in [(300, 700, 150), (517, 4000, 600), (9000, 9000, 1024)]:
    codes, tiles = history_codes(min(window + longest, capacity))
    kc = torch.randn(capacity, kvh, dim, device=device, dtype=dtype)
    vc = torch.randn_like(kc)
    pos = newest = 0
    for _ in range(150):
        n = random.choice([1, 3, 16, 17, 32, random.randint(17, longest), longest])
        if pos + n > capacity and window == capacity:
            pos = newest = 0
        q = (torch.randn(n, qh, dim, device=device) * sharpness).to(dtype)
        k, v = (torch.randn(n, kvh, dim, device=device, dtype=dtype) for _ in range(2))
        codes.end = min(codes.end, pos)
        slots = torch.arange(pos, pos + n, device=device) % capacity
        kc[slots], vc[slots] = k, v
        results = []
        for kept in (C.byref(codes), None):
            results.append(torch.empty_like(q))
            call(
                "gl_tree_attention",
                ptr(q),
                ptr(k),
                ptr(v),
                ptr(kc),
                ptr(vc),
                ptr(results[-1]),
                pos,
                n,
                capacity,
                window,
                qh,
                kvh,
                dim,
                ctx,
                None,
                None,
                kept,
            )
        assert torch.equal(*results), (window, pos, n, codes.first, codes.end)
        pos += n
        newest = max(newest, pos)
        if random.random() < 0.4:
            # The ring still has to hold the window.
            oldest = max(0, newest - capacity + window) if newest > capacity else 0
            pos = random.choice([random.randint(oldest, pos), max(oldest, pos - n)])

# Rows of a draft tree read the history their depth allows and, of the chunk,
# their ancestors and themselves. The chunk straddles a key tile, the window
# starts inside the history and the ring wraps.
parents = [0, 0, 1, 0, 2, 3, 3, 6, 4, 8, 5, 10, 0, 12, 13, 9, *range(15, 27), 5, 27, 0, 30]
for n, (window, capacity, pos) in itertools.product(
    (16, 32),
    [
        (2048, 2368, 2300),
        (2048, 2368, 9),
        (8192, 8192, 4470),
        (8192, 8192, 8160),
        (4200, 4300, 9000),
    ],
):
    tree = tree_rows(parents[:n])
    depth = torch.tensor(list(tree.depth)[:n], device=device)
    reads = torch.tensor(
        [[tree.reads[row] >> key & 1 for key in range(n)] for row in range(n)],
        device=device,
        dtype=torch.bool,
    )
    history = min(pos, capacity - n)
    q = (torch.randn(n, qh, dim, device=device) * sharpness).to(dtype)
    k, v = (torch.randn(n, kvh, dim, device=device, dtype=dtype) for _ in range(2))
    kc = torch.randn(capacity, kvh, dim, device=device, dtype=dtype)
    vc = torch.randn_like(kc)
    # Row 5 would pick row 4, which is on another branch. Row 12 picks the
    # oldest key its depth of 1 allows, which its slot would not.
    k[4, 0] = (q[5, 0].float() * 4).to(dtype)
    edge = pos + 3 - window
    if edge >= 0:
        kc[edge % capacity, 0] = (q[12, 0].float() * 4).to(dtype)
    out = torch.empty_like(q)
    call(
        "gl_tree_attention",
        ptr(q),
        ptr(k),
        ptr(v),
        ptr(kc),
        ptr(vc),
        ptr(out),
        pos,
        n,
        capacity,
        window,
        qh,
        kvh,
        dim,
        ctx,
        None,
        C.byref(tree),
        None,
    )
    past = torch.arange(pos - history, pos, device=device)
    hidden = torch.cat([pos + depth[:, None] - past[None, :] >= window, ~reads], 1)
    keys, values = (
        torch.cat([cache[past % capacity], chunk]).float() for cache, chunk in ((kc, k), (vc, v))
    )
    exact = (q.float(), keys, values)
    coarse = n > 16 or min(pos, window) >= 4096
    check_eight_bits(
        out, attend(map(eight_bits, exact), hidden) if coarse else attend(exact, hidden)
    )


class AttentionLane(C.Structure):
    _fields_ = [
        ("kc", C.c_void_p),
        ("vc", C.c_void_p),
        ("codes", C.POINTER(HistoryCodes)),
        ("tree", C.POINTER(TreeRows)),
        ("pos", C.c_int),
        ("rows", C.c_int),
        ("capacity", C.c_int),
        ("window", C.c_int),
    ]


# Conversations that share a pass attend as each would alone, up to the order of their
# sums. Their histories take different numbers of splits, but for two neighbours.
tree = tree_rows(parents)
lanes, caches = [], []
for pos, n in (
    (700, 19),
    (40_000, 32),
    (5000, 13),
    (5010, 24),
    (90, 17),
    (9000, 16),
    (12_000, 1),
    (300, 23),
):
    capacity = pos + n
    kept, tiles = history_codes(capacity)
    kc = torch.randn(capacity, kvh, dim, device=device, dtype=dtype)
    vc = torch.randn_like(kc)
    caches.append((kc, vc, tiles))
    branches = C.pointer(tree) if n == len(parents) else None
    lanes.append(
        AttentionLane(
            kc.data_ptr(), vc.data_ptr(), C.pointer(kept), branches, pos, n, capacity, capacity
        )
    )
total = sum(lane.rows for lane in lanes)
q = torch.randn(total, qh, dim, device=device, dtype=dtype)
k, v = (torch.randn(total, kvh, dim, device=device, dtype=dtype) for _ in range(2))
out, gate = torch.empty_like(q), torch.randn_like(q)
call(
    "gl_lane_attention",
    ctx,
    ptr(q),
    ptr(k),
    ptr(v),
    ptr(gate),
    ptr(out),
    (AttentionLane * len(lanes))(*lanes),
    len(lanes),
    C.c_float(1e-6),
    C.c_float(10000),
    C.c_float(3),
)
start = 0
for lane in lanes:
    own = slice(start, start + lane.rows)
    alone = torch.empty_like(q[own])
    # The pass left its prepared queries and keys in place.
    call(
        "gl_tree_attention",
        ptr(q[own]),
        ptr(k[own]),
        ptr(v[own]),
        C.c_void_p(lane.kc),
        C.c_void_p(lane.vc),
        ptr(alone),
        lane.pos,
        lane.rows,
        lane.capacity,
        lane.window,
        qh,
        kvh,
        dim,
        ctx,
        ptr(gate[own]),
        lane.tree,
        lane.codes,
    )
    torch.testing.assert_close(out[own], alone, atol=2**-6, rtol=2**-6)
    start += lane.rows
del lanes, caches

# Keeping rows 0, 3, 6 and 7 of a pass moves them to its first four slots.
buffers = [torch.randn(slots, 300, device=device, dtype=dtype) for slots in (40, 16, 23)]
before = [b.clone() for b in buffers]
kept = (C.c_uint8 * 4)(0, 3, 6, 7)
pointers = (C.c_void_p * 3)(*(b.data_ptr() for b in buffers))
call("gl_keep_rows", pointers, (C.c_int * 3)(40, 16, 23), 3, 13, 300, kept, 4)
for b, original in zip(buffers, before, strict=True):
    slots = b.size(0)
    expected = original.clone()
    for i, row in enumerate(kept):
        expected[(13 + i) % slots] = original[(13 + row) % slots]
    assert torch.equal(b, expected), "keep_rows moved the wrong rows"

for window in [0, 1]:
    # Cross both spatial window boundaries with a rectangular grid.
    height, width, heads, dim = 34, 34, 2, 96
    n = height * width
    q = torch.randn(n, heads, dim, device=device, dtype=dtype)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    out = torch.empty_like(q)
    rows = 500  # queries at a time, the last of them fewer
    scores = torch.empty(rows, n, device=device, dtype=torch.float32)
    probs = torch.empty(rows, n, device=device, dtype=dtype)
    call(
        "gl_vision_attention",
        ctx,
        ptr(q),
        ptr(k),
        ptr(v),
        ptr(out),
        ptr(scores),
        ptr(probs),
        rows,
        n,
        heads,
        dim,
        width,
        window,
    )
    reference_scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) / dim**0.5
    if window:
        coords = torch.arange(n, device=device)
        y, x = coords // width // 32, coords % width // 32
        mask = (y[:, None] == y[None, :]) & (x[:, None] == x[None, :])
        reference_scores.masked_fill_(~mask, -torch.inf)
    probs_ref = reference_scores.softmax(-1).to(dtype)
    expected = torch.einsum("hqk,khd->qhd", probs_ref.float(), v.float()).to(dtype)
    torch.testing.assert_close(out, expected, atol=0.0078125, rtol=0.015625)


class PackedMlp(C.Structure):
    _fields_ = [
        ("w", C.c_void_p),
        ("ws_packed", C.c_void_p),
        ("ws_bases", C.c_void_p),
        ("ws_swizzled", C.c_void_p),
        ("out", C.c_void_p),
        ("alpha", C.c_float),
    ]


def fill_radix_weights(w: Tensor) -> None:
    # The checkpoint uses every E2M1 code except negative zero.
    w.random_(15).bitwise_xor_(7)
    w.bitwise_or_((torch.randint_like(w, 15) ^ 7) << 4)


# Single-token decode uses the same packed weights and scale layout as
# batched cuBLASLt. Compare against its first column for each actual MLP shape,
# and verify 5-bit packed scales match the swizzled n=1 kernel bit for bit.
def check_mlp(m: int, k: int) -> None:  # noqa: C901, PLR0915 - the steps share their buffers
    u8: Json = {"device": device, "dtype": torch.uint8}
    weights = torch.randint(256, (m, k // 2), **u8)
    scales = torch.randint(20, 74, (m, k // 16), **u8)
    # Exercise a narrow 0-fallback row, a span-65 outlier row and an exact sentinel word.
    scales[0].fill_(92)
    scales[1] = torch.randint(80, 111, (k // 16,), **u8)
    scales[1, 4:8] = 111
    scales[2] = torch.randint(80, 108, (k // 16,), **u8)
    scales[2, 0] = 62
    scales[2, -1] = 126
    swizzled = torch.empty_like(scales)
    call("gl_swizzle", ptr(scales), ptr(swizzled), m, k // 16)
    packed_scales = torch.empty((m // 8) * (k // 64) * 20, **u8)
    scale_bases = torch.empty(m, **u8)
    call("gl_pack_scales5", ptr(scales), ptr(packed_scales), ptr(scale_bases), m, k)
    activations = torch.randn(32, k, device=device, dtype=dtype)
    packed = torch.empty(32, k // 2, **u8)
    xs = torch.zeros(128, k // 16, **u8)
    call("gl_quant4", ptr(activations), ptr(packed), ptr(xs), 32, k, C.c_float(0.125), None, None)

    for rows in (1, 16):
        short = torch.empty_like(packed[:rows])
        short_scales = torch.zeros_like(xs)
        call(
            "gl_quant4",
            ptr(activations),
            ptr(short),
            ptr(short_scales),
            rows,
            k,
            C.c_float(0.125),
            None,
            None,
        )
        assert torch.equal(short, packed[:rows])
        assert torch.equal(
            short_scales.view(-1, 32, 4, 4)[:, :rows], xs.view(-1, 32, 4, 4)[:, :rows]
        )

    blocks = activations.float().view(-1, 16)
    expected = (blocks.abs().amax(1) / 0.75).clamp(2**-9, 448).to(torch.float8_e4m3fn)
    # Invert the 128-row cuBLASLt scale packing for the first 32 rows.
    actual = xs.view(-1, 32, 4, 4)[:, :, 0, :].transpose(0, 1).reshape(-1)
    assert torch.equal(expected.view(torch.uint8), actual)
    values = blocks / (expected.float().unsqueeze(1) * 0.125)
    # E2M1 ties go to the even encoding.
    thresholds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=device)
    magnitudes = values.abs().unsqueeze(-1)
    codes = (
        (magnitudes > thresholds).sum(-1)
        + (magnitudes == thresholds[1::2]).sum(-1)
        + values.signbit() * 8
    )
    assert torch.equal(packed, (codes[:, ::2] | (codes[:, 1::2] << 4)).view_as(packed))

    ref = torch.empty(32, m, device=device, dtype=dtype)
    batch = torch.empty(16, m, device=device, dtype=dtype)
    single = torch.empty(m, device=device, dtype=dtype)
    for rows, out in [(32, ref), (16, batch), (1, single)]:
        call(
            "gl_matmul4",
            ctx,
            ptr(weights),
            ptr(swizzled),
            ptr(packed),
            ptr(xs),
            ptr(out),
            m,
            rows,
            k,
            C.c_float(0.013),
        )
    torch.testing.assert_close(batch, ref[:16], rtol=0.008, atol=0.001)
    torch.testing.assert_close(single, ref[0], rtol=0.008, atol=0.001)

    single_p5 = torch.empty(m, device=device, dtype=dtype)
    proj = PackedMlp(
        ptr(weights),
        ptr(packed_scales),
        ptr(scale_bases),
        ptr(swizzled),
        ptr(single_p5),
        C.c_float(0.013),
    )
    call("gl_matmul4_packed", C.byref(proj), ptr(packed), ptr(xs), m, k)
    assert torch.equal(single_p5, single), f"packed5 single differs for {m}x{k}"

    if (m, k) == (6656, 19968):
        tiled = torch.empty_like(weights)
        call("gl_tile_down", ptr(weights), ptr(tiled))
        tile_proj = PackedMlp(
            ptr(tiled),
            ptr(packed_scales),
            ptr(scale_bases),
            ptr(swizzled),
            ptr(single_p5),
            C.c_float(0.013),
        )
        # Keep the SwiGLU producer adjacent to its consumer. Precomputed inputs
        # hide stale activation reads during overlapping CUDA launches.
        for i, (gate, up) in enumerate(zip(activations[::2], activations[1::2], strict=True)):
            call(
                "gl_quant4",
                ptr(gate),
                ptr(packed),
                ptr(xs),
                1,
                k,
                C.c_float(0.125),
                ptr(up),
                ptr(tiled) if i % 2 else None,
            )
            call(
                "gl_tiled_down",
                C.byref(tile_proj),
                ptr(packed),
                ptr(xs),
                ptr(weights) if i % 2 else None,
            )
            call(
                "gl_matmul4",
                ctx,
                ptr(weights),
                ptr(swizzled),
                ptr(packed),
                ptr(xs),
                ptr(single),
                m,
                1,
                k,
                C.c_float(0.013),
            )
            assert torch.equal(single_p5, single), "tiled down differs after SwiGLU"

        gate, up = torch.randn(2, 48, k, device=device, dtype=dtype)
        packed48 = torch.empty(48, k // 2, **u8)
        call("gl_quant4", ptr(gate), ptr(packed48), ptr(xs), 48, k, C.c_float(0.125), ptr(up), None)
        batch = torch.empty(48, m, device=device, dtype=dtype)
        call(
            "gl_matmul4",
            ctx,
            ptr(weights),
            ptr(swizzled),
            ptr(packed48),
            ptr(xs),
            ptr(batch),
            m,
            48,
            k,
            C.c_float(0.013),
        )
        row_scales = xs.view(k // 64, 32, 4, 4).permute(2, 1, 0, 3).reshape(128, -1)[:48]
        exact = nvfp4(packed48, row_scales).double() @ nvfp4(weights, scales).double().T
        exact *= C.c_float(0.013).value

        def down(rows: int, *packed: C.c_void_p) -> Tensor:
            out = torch.empty(rows, m, device=device, dtype=dtype)
            call(
                "gl_quant4_tiled",
                ptr(gate),
                ptr(up),
                ptr(packed48),
                ptr(xs),
                rows,
                k,
                C.c_float(0.125),
            )
            call(
                "gl_mlp_down_rows",
                ptr(weights),
                ptr(swizzled),
                *(packed or (None, None)),
                ptr(packed48),
                ptr(xs),
                ptr(out),
                rows,
                C.c_float(0.013),
            )
            return out

        direct = down(48)
        check_rounding(direct, batch, exact, "tiled down")
        for rows in (16, 32):
            assert torch.equal(down(rows), direct[:rows]), f"down depends on having {rows} rows"
        for rows in (16, 32, 48):
            assert torch.equal(down(rows, ptr(packed_scales), ptr(scale_bases)), direct[:rows]), (
                f"down depends on how the scales are stored, {rows} rows"
            )

        stream = torch.empty(weights.numel() // 64 * 63, **u8)
        invalid = torch.zeros(1, device=device, dtype=torch.int32)
        call("gl_pack_down_radix15", ptr(weights), ptr(stream), ptr(invalid))
        assert invalid.item() == 1, "random down weights include negative zero"
        invalid.zero_()
        fill_radix_weights(weights)
        call("gl_pack_down_radix15", ptr(weights), ptr(stream), ptr(invalid))
        assert invalid.item() == 0, "valid radix-15 down weights rejected"
        tile_proj.w = ptr(stream)
        for i, (gate, up) in enumerate(zip(activations[::2], activations[1::2], strict=True)):
            packed.zero_()
            xs.zero_()
            call(
                "gl_swiglu_radix15",
                ptr(gate),
                ptr(up),
                ptr(packed),
                ptr(xs),
                C.c_float(0.125),
                ptr(stream),
            )
            call(
                "gl_down_radix15",
                C.byref(tile_proj),
                ptr(packed),
                ptr(xs),
                ptr(weights) if i % 2 else None,
            )
            call(
                "gl_matmul4",
                ctx,
                ptr(weights),
                ptr(swizzled),
                ptr(packed),
                ptr(xs),
                ptr(single),
                m,
                1,
                k,
                C.c_float(0.013),
            )
            assert torch.equal(single_p5.view(torch.int16), single.view(torch.int16)), (
                f"radix-15 down differs after SwiGLU at pair {i}"
            )

    if (m, k) == (19968, 6656):
        weights2 = torch.randint(256, (m, k // 2), **u8)
        scales2 = torch.randint(62, 127, (m, k // 16), **u8)
        swizzled2 = torch.empty_like(scales2)
        call("gl_swizzle", ptr(scales2), ptr(swizzled2), m, k // 16)
        packed_scales2 = torch.empty((m // 8) * (k // 64) * 20, **u8)
        scale_bases2 = torch.empty(m, **u8)
        call("gl_pack_scales5", ptr(scales2), ptr(packed_scales2), ptr(scale_bases2), m, k)
        ref2 = torch.empty(m, device=device, dtype=dtype)
        call(
            "gl_matmul4",
            ctx,
            ptr(weights2),
            ptr(swizzled2),
            ptr(packed),
            ptr(xs),
            ptr(ref2),
            m,
            1,
            k,
            C.c_float(0.019),
        )
        out0 = torch.empty(m, device=device, dtype=dtype)
        out1 = torch.empty(m, device=device, dtype=dtype)
        pair = (PackedMlp * 2)(
            PackedMlp(
                ptr(weights),
                ptr(packed_scales),
                ptr(scale_bases),
                ptr(swizzled),
                ptr(out0),
                C.c_float(0.013),
            ),
            PackedMlp(
                ptr(weights2),
                ptr(packed_scales2),
                ptr(scale_bases2),
                ptr(swizzled2),
                ptr(out1),
                C.c_float(0.019),
            ),
        )
        call("gl_mlp_gate_up_packed", pair, ptr(packed), ptr(xs), m, 1, k)
        assert torch.equal(out0, single), "packed5 fused gate/up[0] differs"
        assert torch.equal(out1, ref2), "packed5 fused gate/up[1] differs"

        more = torch.randn(48, k, device=device, dtype=dtype)
        packed48 = torch.empty(48, k // 2, **u8)
        call("gl_quant4", ptr(more), ptr(packed48), ptr(xs), 48, k, C.c_float(0.125), None, None)
        row_scales = xs.view(k // 64, 32, 4, 4).permute(2, 1, 0, 3).reshape(128, -1)[:48]
        x = nvfp4(packed48, row_scales).double()
        batch, exact = torch.empty(2, 48, m, device=device, dtype=dtype), []
        for w, s, swizzle, alpha, out in (
            (weights, scales, swizzled, 0.013, batch[0]),
            (weights2, scales2, swizzled2, 0.019, batch[1]),
        ):
            call(
                "gl_matmul4",
                ctx,
                ptr(w),
                ptr(swizzle),
                ptr(packed48),
                ptr(xs),
                ptr(out),
                m,
                48,
                k,
                C.c_float(alpha),
            )
            exact.append(x @ nvfp4(w, s).double().T * C.c_float(alpha).value)

        def gate_up(rows: int) -> Tensor:
            outs = torch.empty(2, rows, m, device=device, dtype=dtype)
            pair = (PackedMlp * 2)(
                PackedMlp(
                    ptr(weights),
                    ptr(packed_scales),
                    ptr(scale_bases),
                    ptr(swizzled),
                    ptr(outs[0]),
                    C.c_float(0.013),
                ),
                PackedMlp(
                    ptr(weights2),
                    ptr(packed_scales2),
                    ptr(scale_bases2),
                    ptr(swizzled2),
                    ptr(outs[1]),
                    C.c_float(0.019),
                ),
            )
            call(
                "gl_quant4_tiled",
                ptr(more),
                None,
                ptr(packed48),
                ptr(xs),
                rows,
                k,
                C.c_float(0.125),
            )
            call("gl_mlp_gate_up_packed", pair, ptr(packed48), ptr(xs), m, rows, k)
            return outs

        direct = gate_up(48)
        # Together, as each alone has only about ten misrounded outputs to compare.
        check_rounding(direct, batch, torch.stack(exact), "tiled gate and up")
        for rows in (16, 32):
            assert torch.equal(gate_up(rows), direct[:, :rows]), (
                f"gate/up depends on having {rows} rows"
            )


check_mlp(19968, 6656)
check_mlp(6656, 19968)


class NibbleMlp(C.Structure):
    _fields_ = [
        ("w", C.c_void_p),
        ("body", C.c_void_p),
        ("side", C.c_void_p),
        ("swizzled", C.c_void_p),
        ("out", C.c_void_p),
        ("alpha", C.c_float),
    ]


# Warp w of the gate/up kernel owns tiles w, w + 12, ..., and the side record
# lists escapes in that order.
NIBBLE_ORDER = sorted(range(104), key=lambda i: (i % 12, i // 12))


def nibble_reference(scales: Tensor) -> tuple[Tensor, Tensor, Json]:
    """Pack [rows, 416] scales into the nibble layout from its specification."""
    rows = scales.shape[0]
    blocks = rows // 8
    s = scales.long()
    counts = torch.zeros(rows, 257, dtype=torch.long, device=device)
    counts[:, 1:].scatter_add_(1, s, torch.ones_like(s))
    below = counts.cumsum(1)
    # Codes in [b, b + 15) for b in 0..240; argmax returns the lowest base.
    base = (below[:, 15:256] - below[:, :241]).argmax(1)
    d = s - base[:, None]
    escape = (d < 0) | (d >= 15)
    nibbles = torch.where(escape, 15, d).view(blocks, 8, 104, 4)
    body = (nibbles << torch.tensor([0, 4, 8, 12], device=device)).sum(-1).transpose(1, 2)
    x = torch.full_like(d, 15)
    low, high = (d >= -6) & (d < 0), (d >= 15) & (d < 24)
    x[low], x[high] = d[low] + 6, d[high] - 9

    def escape_order(t: Tensor) -> Tensor:
        return t.view(blocks, 8, 104, 4).transpose(1, 2)[:, NIBBLE_ORDER].reshape(blocks, -1)

    esc, x = escape_order(escape).long(), escape_order(x)
    index = esc.cumsum(1) - esc
    side = torch.zeros(blocks, 64, dtype=torch.long, device=device)
    side[:, :8] = base.view(blocks, 8)
    starts = index[:, [NIBBLE_ORDER.index(w) * 32 for w in range(12)]]
    side[:, 8:20] = starts.clamp(max=255)
    blk, pos = (esc.bool() & (index < 88)).nonzero(as_tuple=True)
    e = index[blk, pos]
    side.index_put_((blk, 20 + e // 2), x[blk, pos] << (4 * (e % 2)), accumulate=True)
    stats = {
        "escapes": esc.sum(1),
        "starts": starts,
        "base": base,
        "far": int((esc.bool() & (x == 15)).sum()),
    }
    return body, side, stats


def nibble_regimes(rows: int, blocks: int) -> Iterator[tuple[str, Tensor, Callable[[Json], bool]]]:
    u8: Json = {"device": device, "dtype": torch.uint8}
    shape = (rows, blocks)
    row = torch.arange(rows, device=device)[:, None]
    # Keeps window - 7 through window + 25 inside the finite codes 0..126.
    window = 7 + row % 95
    narrow = window + torch.randint(15, shape, device=device)

    def sprinkle(codes: Tensor, values: Tensor, rate: float) -> Tensor:
        return torch.where(torch.rand(shape, device=device) < rate, values, codes).to(torch.uint8)

    # Every boundary of the window and of both escape ranges.
    offsets = torch.tensor([-7, -6, -1, 14, 15, 23, 24, 25], device=device)
    edges = window + offsets[torch.randint(8, shape, device=device)]
    near = window + torch.randint(15, 24, shape, device=device)
    alternating = torch.tensor([20, 110], **u8).repeat(blocks // 2).expand(rows, -1)
    yield "narrow", narrow.to(torch.uint8), lambda s: not s["escapes"].any()
    yield (
        "outliers",
        sprinkle(narrow, torch.randint(127, shape, **u8), 0.01),
        lambda s: s["far"] > 0,
    )
    yield (
        "edges",
        sprinkle(narrow, edges, 0.015),
        lambda s: s["far"] > 0 and s["escapes"].max() <= 88,
    )
    yield "spill", sprinkle(narrow, near, 0.06), lambda s: (s["escapes"] > 88).any()
    yield "wide", torch.randint(127, shape, **u8), lambda s: (s["starts"] > 255).any()
    yield "tie", alternating.contiguous(), lambda s: (s["base"] == 6).all()
    # Codes past 126 are not finite E4M3 scales, so only bit patterns compare.
    yield "highbase", torch.randint(230, 256, shape, **u8), lambda s: (s["base"] == 240).any()


# The nibble gate/up kernel must reproduce the packed 5-bit and swizzled n=1
# kernels bit for bit, including escapes decoded from the side record, escapes
# spilled past its capacity, and far outliers read from the swizzled scales.
def check_nibble_gate_up(*, radix: bool = False) -> None:
    m, k = 19968, 6656
    u8: Json = {"device": device, "dtype": torch.uint8}
    alphas = (C.c_float(0.013), C.c_float(0.019))
    weights = [torch.randint(256, (m, k // 2), **u8) for _ in alphas]
    invalid = torch.zeros(1, dtype=torch.int32, device=device)
    streams: list[Tensor] = []
    if radix:
        for w in weights:
            fill_radix_weights(w)
            stream = torch.empty(w.numel() // 64 * 63, **u8)
            call("gl_pack_radix15", ptr(w), ptr(stream), ptr(invalid))
            streams.append(stream)
        assert invalid.item() == 0, "valid radix-15 weights rejected"
    activations = torch.randn(k, device=device, dtype=dtype)
    packed = torch.empty(k // 2, **u8)
    xs = torch.zeros(128, k // 16, **u8)

    def after_quant(name: str, *args: object) -> None:
        # Stale reads from before the dependency wait must differ from the current row.
        packed.zero_()
        xs.zero_()
        call(
            "gl_quant4", ptr(activations), ptr(packed), ptr(xs), 1, k, C.c_float(0.125), None, None
        )
        call(name, *args)

    class Matrix:
        """The buffers of one projection.

        Its scale layouts, its swizzled-scale reference output and the output
        slots of both packed kernels.
        """

        def __init__(self, name: str, w: Tensor, scales: Tensor, alpha: C.c_float) -> None:
            self.swizzled = torch.empty_like(scales)
            call("gl_swizzle", ptr(scales), ptr(self.swizzled), m, k // 16)
            self.p5 = torch.empty((m // 8) * (k // 64) * 20, **u8)
            self.bases = torch.empty(m, **u8)
            call("gl_pack_scales5", ptr(scales), ptr(self.p5), ptr(self.bases), m, k)
            self.body = torch.empty(m * (k // 64), device=device, dtype=torch.int16)
            self.side = torch.empty(m // 8 * 64, **u8)
            call("gl_pack_nibble_scales", ptr(self.swizzled), ptr(self.body), ptr(self.side), m)
            ref_body, ref_side, self.stats = nibble_reference(scales)
            assert torch.equal(self.body.view(-1, 104, 8).int() & 0xFFFF, ref_body.int()), (
                f"nibble body {name}"
            )
            assert torch.equal(self.side.view(-1, 64), ref_side.to(torch.uint8)), (
                f"nibble side {name}"
            )
            self.out = {
                kind: torch.full((m,), float("nan"), device=device, dtype=dtype)
                for kind in ("ref", "p5", "nibble")
            }
            after_quant(
                "gl_matmul4",
                ctx,
                ptr(w),
                ptr(self.swizzled),
                ptr(packed),
                ptr(xs),
                ptr(self.out["ref"]),
                m,
                1,
                k,
                alpha,
            )
            self.packed5 = PackedMlp(
                ptr(w),
                ptr(self.p5),
                ptr(self.bases),
                ptr(self.swizzled),
                ptr(self.out["p5"]),
                alpha,
            )
            self.nibble = NibbleMlp(
                ptr(w),
                ptr(self.body),
                ptr(self.side),
                ptr(self.swizzled),
                ptr(self.out["nibble"]),
                alpha,
            )

    regimes = list(nibble_regimes(m, k // 16))
    # Up takes each regime in turn and gate the next one.
    for (name, up_scales, expect), (_, gate_scales, _) in zip(
        regimes, regimes[1:] + regimes[:1], strict=True
    ):
        up, gate = (
            Matrix(name, w, s, a)
            for w, s, a in zip(weights, (up_scales, gate_scales), alphas, strict=True)
        )
        assert expect(up.stats), f"regime {name} misses its case"
        after_quant(
            "gl_mlp_gate_up_packed",
            (PackedMlp * 2)(up.packed5, gate.packed5),
            ptr(packed),
            ptr(xs),
            m,
            1,
            k,
        )
        if radix:
            for matrix, stream in zip((up, gate), streams, strict=True):
                matrix.nibble.w = ptr(stream)
            after_quant(
                "gl_mlp_gate_up_radix15",
                (NibbleMlp * 2)(up.nibble, gate.nibble),
                ptr(packed),
                ptr(xs),
            )
        else:
            after_quant(
                "gl_mlp_gate_up_nibble",
                (NibbleMlp * 2)(up.nibble, gate.nibble),
                ptr(packed),
                ptr(xs),
                m,
            )
        for matrix in (up, gate):
            ref = matrix.out["ref"].view(torch.int16)
            assert torch.equal(matrix.out["p5"].view(torch.int16), ref), (
                f"packed5 gate/up differs for {name}"
            )
            assert torch.equal(matrix.out["nibble"].view(torch.int16), ref), (
                f"nibble gate/up differs for {name}"
            )
    if radix:
        weights[0][0, 0] = 0x08
        call("gl_pack_radix15", ptr(weights[0]), ptr(streams[0]), ptr(invalid))
        assert invalid.item() == 1, "radix-15 must reject a non-round-tripping code"


check_nibble_gate_up()
check_nibble_gate_up(radix=True)
lib.gl_destroy(ctx)

for n in (1, 15, 16, 57, 64):
    m, k = 256, 6656
    codes = torch.randint(16, (m, k), device=device, dtype=torch.uint8)
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    scales = torch.randint(32, 65, (m, k // 16), dtype=torch.uint8, device=device)
    dense = (
        levels[codes.long()] * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1) / 8
    )
    x = torch.randn(n, k, device=device, dtype=dtype)
    expanded = torch.empty_like(dense, dtype=dtype)
    call(
        "gl_dequant",
        ptr(packed),
        ptr(scales),
        ptr(expanded),
        C.c_size_t(m * k),
        0,
        C.c_float(0.125),
    )
    assert torch.equal(expanded, dense.to(dtype)), "NVFP4 expansion differs from reference"
    out = torch.empty(n, m, device=device)
    call("dr_gemm4", ptr(packed), ptr(scales), C.c_float(0.125), ptr(x), ptr(out), m, n, k, 1)
    torch.testing.assert_close(out, x.float() @ dense.T, atol=0.0005, rtol=0.0001)

# Draft queries see future mask rows, but the left edge of the window moves
# with each query. Fill the ring with unrelated values to expose stale reads.
lib.dr_attention_workspace.restype = C.c_size_t
rows, qh, kh, dim, window = 16, 32, 8, 128, 2048
work = torch.empty(lib.dr_attention_workspace(kh, window, rows), device=device, dtype=torch.uint8)
for pos, first in [(0, 0), (2045, 0), (4123, 0), (4123, 4000), (4123, 4123)]:
    q = torch.randn(rows, qh, dim, device=device, dtype=dtype)
    k = torch.randn(rows, kh, dim, device=device, dtype=dtype)
    v = torch.randn_like(k)
    kc = torch.randn(window, kh, dim, device=device, dtype=dtype)
    vc = torch.randn_like(kc)
    out = torch.empty_like(q)
    call(
        "dr_attention",
        ptr(q),
        ptr(k),
        ptr(v),
        ptr(kc),
        ptr(vc),
        ptr(out),
        ptr(work),
        pos,
        rows,
        window,
        window,
        first,
        qh,
        kh,
        dim,
    )
    times = torch.arange(max(first, pos - window + 1), pos + rows, device=device)
    slots = times[:-rows] % window
    keys = torch.cat([kc[slots], k]).float().repeat_interleave(qh // kh, dim=1)
    vals = torch.cat([vc[slots], v]).float().repeat_interleave(qh // kh, dim=1)
    scores = torch.einsum("rhd,thd->rht", q.float(), keys) / dim**0.5
    scores.masked_fill_(times <= times[-rows:, None, None] - window, -torch.inf)
    expected = torch.einsum("rht,thd->rhd", scores.softmax(-1), vals).to(dtype)
    torch.testing.assert_close(out, expected, atol=0.001, rtol=0.015625)

for rows in [1, 7, 16, 32]:
    width, groups = 6656, 416
    x = torch.randn(rows, width, device=device, dtype=dtype)
    base = torch.randn(2, 2, width, device=device, dtype=dtype)
    delta = torch.randn(rows, 2, 2, groups, device=device, dtype=dtype)
    for side in [0, 1]:
        out = torch.randn_like(x)
        weights = base[side].float() + delta[:, side].float().repeat_interleave(16, dim=-1)
        acc = weights[:, 0] * x.float()
        # The first row of a block of 16 has none before it.
        inner = torch.arange(1, rows, device=device)
        inner = inner[inner % 16 != 0]
        acc[inner] += weights[inner, 1] * x[inner - 1].float()
        expected = acc.to(dtype)
        if side:
            expected = out + expected
        call("dr_conv", ptr(x), ptr(delta), ptr(base), ptr(out), rows, side)
        assert torch.equal(out, expected), f"draft convolution {rows=} {side=}"


class LowbitTerm(C.Structure):
    _fields_ = [("records", C.c_void_p), ("out", C.c_void_p), ("rows", C.c_int)]


def fit_lowbit(
    bits: int, dense: Tensor, packed: Tensor, scales: Tensor | None, scale: float
) -> tuple[Tensor, Tensor]:
    """Return a copy's records, and its weights decoded by the layout in lowbit.cuh."""
    rows, k = dense.shape
    records = torch.empty(lib.dr_lowbit_bytes(bits, rows, k), device=device, dtype=torch.uint8)
    call(
        "dr_lowbit_fit",
        bits,
        ptr(packed),
        None if scales is None else ptr(scales),
        C.c_float(scale),
        ptr(records),
        rows,
        k,
    )
    parts = records.view(rows // 16, k // 64, 128 * bits + 32)

    # Lane 4q + t, MMA, byte c, register j = h + 2 * half.
    def words(data: Tensor, count: int) -> Tensor:
        return data.reshape(rows // 16, k // 64, 8, 4, count, 4, 1)

    pairs = 2 * torch.arange(4, device=device)
    odd = torch.arange(8, device=device).view(2, 1, 4)
    if bits == 1:
        fitted = (words(parts[..., :128], 1) >> odd & 1).float() * 2 - 1
    else:
        fitted = words(parts[..., :256], 2) >> pairs & 3
        if bits == 3:
            fitted = fitted | (words(parts[..., 256:384], 1) >> odd & 1) << 2
        elif bits == 4:
            fitted = fitted | (words(parts[..., 256:512], 2) >> pairs & 3) << 2
        fitted = fitted.float() - 2 ** (bits - 1)
    fitted = fitted.view(rows // 16, k // 64, 8, 4, 2, 4, 2, 2)
    fitted = fitted.permute(0, 7, 2, 1, 4, 6, 3, 5)
    factors = parts[..., 128 * bits :].reshape(rows // 16, k // 64, 8, 2, 2).view(dtype).float()
    fitted = (fitted * factors.permute(0, 3, 2, 1, 4)[..., None, None, None]).reshape(rows, k)
    error = (fitted - dense).square().sum() / dense.square().sum()
    assert error < {1: 0.75, 2: 0.2, 3: 0.06, 4: 0.02}[bits], (
        f"{bits}-bit copy: squared error {error:.4f}"
    )
    torch.testing.assert_close(fitted.norm(dim=1), dense.norm(dim=1), atol=0, rtol=0.01)
    return records, fitted


def rounded_columns(x: Tensor) -> Tensor:
    # Torch divides a number by a tensor as a product with the reciprocal.
    groups = x.float().view(len(x), -1, 64)
    top = groups.abs().amax(2, keepdim=True)
    return (torch.round(groups * (torch.full_like(top, 127) / top)) * (top / 127)).flatten(1)


def random_nvfp4(rows: int, k: int) -> tuple[Tensor, Tensor, Tensor]:
    codes = torch.randint(16, (rows, k), device=device, dtype=torch.uint8)
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    scales = torch.randint(32, 65, (rows, k // 16), dtype=torch.uint8, device=device)
    dense = (
        levels[codes.long()] * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, 1) / 8
    )
    return packed, scales, dense


# The selector's scores for every pair of candidates of neighboring steps.
steps, top, rank, vocab = 15, 16, 256, 5000
tables = [torch.randn(vocab, rank, device=device).mul_(0.2).to(dtype) for _ in range(2)]
hidden = torch.randn(steps, rank, device=device, dtype=dtype)
picks = torch.randint(vocab + 40, (steps, top), device=device, dtype=torch.int32)
anchor = 17
out = torch.empty(steps, top, top, device=device)
call(
    "dr_transitions",
    *map(ptr, tables),
    vocab,
    rank,
    ptr(hidden),
    ptr(picks),
    top,
    steps,
    anchor,
    ptr(out),
)
rows = picks.long().clamp(max=vocab - 1)
before = torch.cat([torch.full((1, top), anchor, device=device), rows[:-1]])
gate = (tables[0][before].float() * hidden[:, None].float()).to(dtype).double()
expected = gate @ tables[1][rows].double().transpose(1, 2)
torch.testing.assert_close(out.double(), expected, rtol=0, atol=1e-5)
for name in [
    "dr_lowbit_bytes",
    "dr_lowbit_operand_bytes",
    "dr_screen_workspace",
    "gl_screen_workspace",
]:
    getattr(lib, name).restype = C.c_size_t
# One product takes copies of any heights; blocks of two runs of 16 rows and
# blocks of one share the last run differently.
for bits, k, heights, n in [
    (2, 6656, [1664], 16),
    (3, 6656, [4080, 48], 16),
    (3, 19968, [6656], 9),
    (4, 6656, [4096, 1024, 1024], 16),
    (4, 1024, [16], 1),
    (4, 4096, [6656], 16),
    (3, 19968, [6656], 32),
    (4, 6656, [4096, 1024, 1024], 25),
    (4, 6656, [1664], 48),
    (3, 19968, [6656], 41),
    (3, 6656, [4080, 48], 64),
    (4, 6656, [4096, 1024, 1024], 57),
]:
    x = torch.randn(n, k, device=device, dtype=dtype)
    copies = []
    for rows in heights:
        if rows == 1664:
            weights = torch.randn(rows, k, device=device, dtype=dtype)
            copies.append(fit_lowbit(bits, weights.float(), weights, None, 1))
        else:
            packed, scales, dense = random_nvfp4(rows, k)
            copies.append(fit_lowbit(bits, dense, packed, scales, 0.125))
    outs = [torch.empty(n, rows, device=device, dtype=dtype) for rows in heights]
    terms = (LowbitTerm * len(heights))(
        *[
            LowbitTerm(ptr(records), ptr(out), out.shape[1])
            for (records, _), out in zip(copies, outs, strict=True)
        ]
    )
    operands = torch.empty(lib.dr_lowbit_operand_bytes(n, k), device=device, dtype=torch.uint8)
    call("dr_lowbit_multiply", bits, terms, len(heights), ptr(x), ptr(operands), n, k)
    for (_, fitted), out in zip(copies, outs, strict=True):
        torch.testing.assert_close(
            out.float(), rounded_columns(x) @ fitted.T, atol=0.02, rtol=0.005
        )


# The screened head scores every row from a low-bit copy of the head and returns
# the best of the exact logits of the rows that score best there.
class ScreenedHead(C.Structure):
    _fields_ = [
        ("copy", C.c_void_p),
        ("bits", C.c_int),
        ("weight", C.c_void_p),
        ("scales", C.c_void_p),
        ("scale", C.c_float),
        ("rows", C.c_int),
        ("vocab", C.c_int),
    ]


rows, k, vocab = 8192, 6656, 8000
packed, scales, dense = random_nvfp4(rows, k)


def screened_head(copy: Tensor | None, bits: int) -> ScreenedHead:
    return ScreenedHead(ptr(copy), bits, ptr(packed), ptr(scales), 0.125, rows, vocab)


steps, top, listed = 15, 16, 256
x = torch.randn(steps, k, device=device, dtype=dtype)
scores = torch.empty(steps, rows, device=device)
work = torch.empty(lib.dr_screen_workspace(steps), device=device, dtype=torch.uint8)
values = torch.empty(steps, top, device=device)
ids = torch.empty_like(values, dtype=torch.int32)
copy, fitted = fit_lowbit(1, dense, packed, scales, 0.125)
head = screened_head(copy, 1)
call(
    "dr_screen_topk",
    C.byref(head),
    ptr(x),
    steps,
    top,
    ptr(scores),
    ptr(work),
    ptr(values),
    ptr(ids),
)
torch.testing.assert_close(scores, rounded_columns(x) @ fitted.T, atol=0.005, rtol=0.0001)
best = scores[:, :vocab].topk(listed).indices
exact = (x.float() @ dense.T).gather(1, best).topk(top)
torch.testing.assert_close(values, exact.values, atol=0.0005, rtol=0.0001)
assert torch.equal(ids.long(), best.gather(1, exact.indices)), "screened head candidates"
# Without a copy the head itself lists the rows.
head = screened_head(None, 1)
call(
    "dr_screen_topk",
    C.byref(head),
    ptr(x),
    steps,
    top,
    ptr(scores),
    ptr(work),
    ptr(values),
    ptr(ids),
)
exact = (x.float() @ dense.T)[:, :vocab].topk(top)
torch.testing.assert_close(values, exact.values, atol=0.0005, rtol=0.0001)
assert torch.equal(ids.long(), exact.indices), "full head candidates"

# For the target's draws it also bounds the logits of the rows it did not list.
# One of the passes takes more rows than one product.
copy, fitted = fit_lowbit(3, dense, packed, scales, 0.125)
head = screened_head(copy, 3)
scores = torch.empty(64, rows, device=device)
for n in (1, 16, 17, 32, 48, 64, 128):
    x = (
        torch.randn(n, k, device=device, dtype=dtype)
        * torch.logspace(-1, 1, n, device=device, dtype=dtype)[:, None]
    )
    exact = (x.double() @ dense.double().T).to(dtype).float()[:, :vocab]
    error = ((rounded_columns(x) @ fitted.T)[:, :vocab] - exact).abs().amax(1) / x.float().norm(
        dim=1
    )
    work = torch.empty(lib.gl_screen_workspace(n), device=device, dtype=torch.uint8)
    host = torch.empty(n * 129)
    call(
        "gl_screen_top64",
        C.byref(head),
        ptr(x),
        n,
        C.c_float(error.max().item()),
        ptr(scores),
        ptr(work),
        ptr(host),
    )
    logits, ids = (
        host[: n * 64].view(n, 64).to(device),
        host[n * 64 : n * 128].view(torch.int32).view(n, 64).to(device).long(),
    )
    limits = host[n * 128 :].to(device)
    assert (logits.diff(dim=1) <= 0).all()
    torch.testing.assert_close(logits, exact.gather(1, ids), atol=0, rtol=1 / 128)
    unlisted = exact.scatter(1, ids, -torch.inf)
    # The rows below the 64 best may still be listed ones.
    assert (unlisted.amax(1) <= torch.maximum(limits, logits[:, -1])).all(), (
        "a row exceeds its limit"
    )
    # A limit near the scores, not one that nothing could exceed.
    kth = (rounded_columns(x) @ fitted.T)[:, :vocab].topk(513).values[:, -1]
    assert (limits - kth <= 4 * error.max() * x.float().norm(dim=1)).all(), "loose limits"
print(
    "PASS: NVFP4 MLP, verification head, norms, sliding cache, split-KV decode, chunked prefill, "
    "vision, draft attention, low-bit copies and screened head"
)

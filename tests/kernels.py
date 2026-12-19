"""Compare the CUDA ABI against independent Torch calculations on the actual GPU."""
import ctypes as C
import pathlib
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
lib = C.CDLL(str(ROOT / "artifacts/libglimmer_cuda.so"))
lib.gl_error.restype = C.c_char_p

def call(name, *args):
    status = getattr(lib, name)(*args)
    if status:
        raise RuntimeError(lib.gl_error().decode())

def ptr(t):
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
    xf = x.float()
    if mode == 3:
        centered = xf - xf.mean(-1, keepdim=True)
        expected = centered * (centered.square().mean(-1, keepdim=True) + eps).rsqrt()
        expected = expected * w.float() + b.float()
    else:
        expected = xf * (xf.square().mean(-1, keepdim=True) + eps).rsqrt()
        expected = expected * (w.float() + (1 if mode == 1 else 0))
    torch.testing.assert_close(out, expected.to(dtype), atol=0.03125, rtol=0.008)

capacity, qh, kvh, dim = 5, 32, 2, 128
kc = torch.zeros(capacity, kvh, dim, device=device, dtype=dtype)
vc = torch.zeros_like(kc)
keys, values = [], []
for pos in range(12):
    k = torch.randn(kvh, dim, device=device, dtype=dtype)
    v = torch.randn_like(k)
    q = torch.randn(qh, dim, device=device, dtype=dtype)
    out = torch.empty_like(q)
    keys.append(k); values.append(v)
    call("gl_cache", ptr(k), ptr(v), ptr(kc), ptr(vc), pos, capacity, kvh * dim)
    call("gl_attention", ptr(q), ptr(kc), ptr(vc), ptr(out), pos, capacity, qh, kvh, dim)
    ks = torch.stack(keys[-capacity:]).float().repeat_interleave(qh // kvh, dim=1)
    vs = torch.stack(values[-capacity:]).float().repeat_interleave(qh // kvh, dim=1)
    scores = torch.einsum("hd,thd->ht", q.float(), ks) / dim**0.5
    expected = torch.einsum("ht,thd->hd", scores.softmax(-1), vs).to(dtype)
    torch.testing.assert_close(out, expected, atol=0.015625, rtol=0.015625)

ctx = C.c_void_p()
call("gl_init", C.byref(ctx))
for window in [0, 1]:
    # Cross both spatial window boundaries with a rectangular grid.
    height, width, heads, dim = 34, 34, 2, 96
    n = height * width
    q = torch.randn(n, heads, dim, device=device, dtype=dtype)
    k = torch.randn_like(q); v = torch.randn_like(q); out = torch.empty_like(q)
    scores = torch.empty(n, n, device=device, dtype=torch.float32)
    probs = torch.empty(n, n, device=device, dtype=dtype)
    call("gl_vision_attention", ctx, ptr(q), ptr(k), ptr(v), ptr(out), ptr(scores), ptr(probs), n, heads, dim, width, window)
    reference_scores = torch.einsum("qhd,khd->hqk", q.float(), k.float()) / dim**0.5
    if window:
        coords = torch.arange(n, device=device)
        y, x = coords // width // 32, coords % width // 32
        mask = (y[:, None] == y[None, :]) & (x[:, None] == x[None, :])
        reference_scores.masked_fill_(~mask, -torch.inf)
    probs_ref = reference_scores.softmax(-1).to(dtype)
    expected = torch.einsum("hqk,khd->qhd", probs_ref.float(), v.float()).to(dtype)
    torch.testing.assert_close(out, expected, atol=0.0078125, rtol=0.015625)
lib.gl_destroy(ctx)
print("PASS: centered RMSNorm, RMSNorm, LayerNorm, sliding-cache wraparound, full/window vision attention")

"""Independent eager Torch vision forward for the pinned ModelOpt checkpoint."""
import json
import pathlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT.parent / "Muse-Glimmer-1.5-30B-NVFP4"
index = json.loads((CHECKPOINT / "model.safetensors.index.json").read_text())["weight_map"]
config = json.loads((CHECKPOINT / "config.json").read_text())
device, dtype = "cuda", torch.bfloat16

def tensor(name):
    with safe_open(CHECKPOINT / index[name], framework="pt", device="cpu") as file:
        return file.get_tensor(name).to(device)

def weight(name):
    w = tensor(name + ".weight")
    if w.dtype == torch.uint8:
        lut = torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6], device=device)
        codes = torch.stack([w & 15, w >> 4], dim=-1).flatten(-2)
        s = tensor(name + ".weight_scale").float().repeat_interleave(16, dim=-1)
        return (lut[codes.long()] * s * tensor(name + ".weight_scale_2").float()).to(dtype)
    if w.dtype == torch.float8_e4m3fn:
        s = (tensor(name + ".weight_scale_inv").float() - 127).exp2().repeat_interleave(32, dim=-1)
        return (w.float() * s).to(dtype)
    return w

def linear(x, name):
    b = tensor(name + ".bias") if name + ".bias" in index else None
    return F.linear(x, weight(name), b)

def norm(x, name):
    return F.layer_norm(x, (x.shape[-1],), tensor(name + ".weight"), tensor(name + ".bias"), 1e-5)

def rope(x, gh, gw):
    dim = x.shape[-1]
    coords = torch.stack(torch.meshgrid(torch.arange(gh,device=device),torch.arange(gw,device=device),indexing="ij"),-1).reshape(-1,2).flip(-1)+1
    freq = 1 / (10000 ** (torch.arange(0,dim//2,2,device=device).float() / (dim//2)))
    angles = (coords[:,:,None] * freq).flatten(1).repeat(1,2)
    co, si = angles.cos().to(dtype).float()[:,None], angles.sin().to(dtype).float()[:,None]
    xf = x.float(); rotated = torch.cat([-xf[...,dim//2:],xf[...,:dim//2]],-1)
    return (xf*co+rotated*si).to(dtype)

with torch.no_grad():
    im = np.asarray(Image.open(ROOT / "artifacts/shapes.png").convert("RGB")).copy()
    h,w = im.shape[:2]
    assert h%28 == 0 and w%28 == 0
    gh,gw=h//14,w//14
    pixels = torch.from_numpy(im).to(device).float()/127.5-1
    patches = pixels.reshape(gh,14,gw,14,3).permute(0,2,4,1,3).reshape(gh*gw,1,3,14,14).expand(-1,2,-1,-1,-1).reshape(gh*gw,-1).to(dtype)
    prefix="model.vision_tower"
    x=linear(patches,prefix+".patch_embedder.patch_embedding")
    table=tensor(prefix+".patch_embedder.position_embedding_table.weight").float().reshape(32,32,1536).permute(2,0,1)[None]
    yy=(torch.arange(gw,device=device).float()+.5)/gw*2-1
    xx=(torch.arange(gh,device=device).float()+.5)/gh*2-1
    y,xgrid=torch.meshgrid(yy,xx,indexing="ij")
    grid=torch.stack([xgrid,y],-1)[None]
    positions=F.grid_sample(table,grid,mode="bilinear",padding_mode="zeros",align_corners=False).squeeze(0).permute(1,2,0).reshape(gh*gw,1536).to(dtype)
    x=norm(x+positions,prefix+".ln_pre")
    for i,kind in enumerate(config["vision_config"]["layer_types"]):
        p=f"{prefix}.layers.{i}"
        z=norm(x,p+".norm1")
        q=rope(linear(z,p+".attn.q_proj").reshape(-1,16,96),gh,gw)
        k=rope(linear(z,p+".attn.k_proj").reshape(-1,16,96),gh,gw)
        v=linear(z,p+".attn.v_proj").reshape(-1,16,96)
        scores=torch.einsum("qhd,khd->hqk",q.float(),k.float())/96**.5
        if kind=="window_attention":
            coords=torch.arange(gh*gw,device=device);yy=coords//gw//32;xx=coords%gw//32
            scores.masked_fill_(~((yy[:,None]==yy[None,:])&(xx[:,None]==xx[None,:])),-torch.inf)
        probs=scores.softmax(-1).to(dtype)
        a=torch.einsum("hqk,khd->qhd",probs.float(),v.float()).to(dtype).reshape(-1,1536)
        x=x+linear(a,p+".attn.proj")
        x=x+linear(F.gelu(linear(norm(x,p+".norm2"),p+".mlp.fc1")),p+".mlp.fc2")
    x=norm(x,prefix+".ln_post")
    x=x.reshape(gh//2,2,gw//2,2,1536).permute(0,2,4,1,3).reshape(-1,6144)
    x=F.gelu(linear(x,"model.vision_adapter.fc1"))
    x=F.gelu(linear(x,"model.vision_adapter.fc2"))
    x=linear(x,"model.vision_projection")
    xf=x.float();x=(xf*(xf.square().mean(-1,keepdim=True)+1e-5).pow(-.5)).to(dtype).float().cpu()
    native=torch.from_numpy(np.fromfile(ROOT/"artifacts/vision.f32",dtype="float32").copy()).reshape_as(x)
    similarity=F.cosine_similarity(native.flatten(),x.flatten(),dim=0).item()
    rms=(native-x).square().mean().sqrt().item()
    assert similarity>.995, (similarity,rms)
    print(json.dumps({"tokens":len(x),"cosine_similarity":similarity,"rms_error":rms}))

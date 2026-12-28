"""Generator conditioned on the DINOv3 embedding: latent DiT trained by flow matching.

Convention (rectified flow): x_t = (1 - t) * x0 + t * noise, t in [0, 1]; the network predicts the
velocity v = noise - x0. Generating = integrating the ODE from t = 1 to 0; inverting a real image =
integrating from t = 0 to 1 (deterministic). With `invert(..., fp_iters>0)`, each inversion step
is solved by fixed point so that it is the exact inverse of the generator's Euler step: regenerating
from the inverted noise then gives back the original image almost exactly.

Typical use (editing a real image along a direction):
    g = Generator.load("<run directory>")
    z = g.encode(images)                    # images: (B, 3, 256, 256) in [-1, 1]
    c = g.norm_cond(cls)                    # raw DINOv3 CLS (B, 1024)
    noise = g.invert(z, c)
    out = g.decode(g.sample(noise, g.norm_cond(cls + alpha * direction)))
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIGS = {  # width, depth, heads
    "S": (384, 12, 6),
    "B": (768, 12, 12),
    "L": (1024, 24, 16),
    "XL": (1152, 28, 16),
}


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def sincos_2d(dim, n):
    """Plongement de position 2D fixe (sin/cos), forme (n*n, dim)."""
    def one_d(d, pos):
        om = 1.0 / 10000 ** (np.arange(d // 2, dtype=np.float64) / (d / 2))
        out = np.einsum("m,d->md", pos.reshape(-1), om)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)
    gh, gw = np.meshgrid(np.arange(n, dtype=np.float64), np.arange(n, dtype=np.float64), indexing="ij")
    emb = np.concatenate([one_d(dim // 2, gh), one_d(dim // 2, gw)], axis=1)
    return torch.from_numpy(emb).float()


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden, freq=256):
        super().__init__()
        self.freq = freq
        self.mlp = nn.Sequential(nn.Linear(freq, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def forward(self, t):
        half = self.freq // 2
        f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        a = (t.float() * 1000)[:, None] * f[None]
        return self.mlp(torch.cat([torch.cos(a), torch.sin(a)], dim=-1))


class CondEmbedder(nn.Module):
    """Normalised DINOv3 embedding -> conditioning vector; learned null vector for classifier-free guidance."""

    def __init__(self, cond_dim, hidden):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(cond_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.null = nn.Parameter(torch.zeros(hidden))

    def forward(self, c, drop=None):
        h = self.mlp(c)
        if drop is not None:
            h = torch.where(drop[:, None], self.null.to(h.dtype).expand_as(h), h)
        return h


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.qn = nn.RMSNorm(dim // heads, eps=1e-6)  # QK-norm: stability in bf16
        self.kn = nn.RMSNorm(dim // heads, eps=1e-6)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(self.qn(q), self.kn(k), v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, h), nn.GELU(approximate="tanh"), nn.Linear(h, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x, c):
        s1, sc1, g1, s2, sc2, g2 = self.ada(c).chunk(6, dim=1)
        x = x + g1.unsqueeze(1) * self.attn(modulate(self.norm1(x), s1, sc1))
        x = x + g2.unsqueeze(1) * self.mlp(modulate(self.norm2(x), s2, sc2))
        return x


class DiT(nn.Module):
    def __init__(self, size="L", in_ch=4, img=32, patch=2, cond_dim=1024):
        super().__init__()
        dim, depth, heads = CONFIGS[size]
        self.in_ch, self.patch, self.n = in_ch, patch, img // patch
        self.x_emb = nn.Conv2d(in_ch, dim, patch, patch)
        self.register_buffer("pos", sincos_2d(dim, self.n)[None], persistent=False)
        self.t_emb = TimestepEmbedder(dim)
        self.c_emb = CondEmbedder(cond_dim, dim)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.out = nn.Linear(dim, patch * patch * in_ch)
        self.init_weights()

    def init_weights(self):
        def basic(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.apply(basic)
        w = self.x_emb.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.zeros_(self.x_emb.bias)
        for m in (self.t_emb.mlp, self.c_emb.mlp):
            nn.init.normal_(m[0].weight, std=0.02)
            nn.init.normal_(m[2].weight, std=0.02)
        for b in self.blocks:  # adaLN-Zero
            nn.init.zeros_(b.ada[-1].weight)
            nn.init.zeros_(b.ada[-1].bias)
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, t, c, drop=None):
        B = x.shape[0]
        h = self.x_emb(x).flatten(2).transpose(1, 2) + self.pos
        cond = self.t_emb(t) + self.c_emb(c, drop)
        for b in self.blocks:
            h = b(h, cond)
        shift, scale = self.ada(cond).chunk(2, dim=1)
        h = self.out(modulate(self.norm(h), shift, scale))
        p, n = self.patch, self.n
        h = h.view(B, n, n, p, p, self.in_ch).permute(0, 5, 1, 3, 2, 4)
        return h.reshape(B, self.in_ch, n * p, n * p)


# ----------------------------------------------------------------------------------------
# ODE: generation and inversion
# ----------------------------------------------------------------------------------------

def velocity(model, x, t, c, cfg=1.0):
    tt = torch.full((x.shape[0],), float(t), device=x.device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if cfg == 1.0:
            v = model(x, tt, c)
        else:
            drop = torch.cat([torch.zeros(len(x), dtype=torch.bool, device=x.device),
                              torch.ones(len(x), dtype=torch.bool, device=x.device)])
            vc, vu = model(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([c, c]), drop).chunk(2)
            v = vu + cfg * (vc - vu)
    return v.float()


def time_grid(steps, shift=1.0):
    """Grid of t from 1 (noise) to 0 (image). shift > 1 concentrates the steps near t = 0."""
    t = torch.linspace(1.0, 0.0, steps + 1)
    return (shift * t / (1 + (shift - 1) * t)).tolist()


@torch.no_grad()
def sample(model, noise, c, steps=50, cfg=1.0, solver="euler", shift=1.0):
    """Bruit (t = 1) -> latent (t = 0)."""
    ts = time_grid(steps, shift)
    x = noise.float()
    for i in range(steps):
        t0, t1 = ts[i], ts[i + 1]
        v = velocity(model, x, t0, c, cfg)
        if solver == "heun" and i < steps - 1:
            v = 0.5 * (v + velocity(model, x + (t1 - t0) * v, t1, c, cfg))
        x = x + (t1 - t0) * v
    return x


@torch.no_grad()
def invert(model, x0, c, steps=50, cfg=1.0, shift=1.0, fp_iters=3):
    """Real latent (t = 0) -> noise (t = 1), inverse of the generator `sample(solver="euler")`.

    Euler step of the generator: x_a = x_b + (t_a - t_b) v(x_b, t_b), with t_b > t_a.
    x_b is therefore found such that x_b = x_a + (t_b - t_a) v(x_b, t_b), by fixed-point
    iteration (fp_iters = 0: naive Euler inversion, as in DDIM).
    """
    ts = time_grid(steps, shift)[::-1]  # 0 -> 1
    x = x0.float()
    for i in range(steps):
        ta, tb = ts[i], ts[i + 1]
        xb = x + (tb - ta) * velocity(model, x, ta, c, cfg)
        for _ in range(fp_iters):
            xb = x + (tb - ta) * velocity(model, xb, tb, c, cfg)
        x = xb
    return x


# ----------------------------------------------------------------------------------------
# Loading a trained model (for inference)
# ----------------------------------------------------------------------------------------

class Generator:
    """EMA model + VAE + normalisations, ready to encode, invert, generate and decode."""

    def __init__(self, model, vae, norm, device):
        self.model, self.vae, self.dev = model, vae, device
        self.lat_mean = norm["lat_mean"].to(device).view(1, -1, 1, 1)
        self.lat_std = norm["lat_std"].to(device).view(1, -1, 1, 1)
        self.cond_mean = norm["cond_mean"].to(device)
        self.cond_std = norm["cond_std"].to(device)
        self.vae_scale = float(norm["vae_scale"])

    @classmethod
    def load(cls, run_dir_or_ckpt, device="cuda", which="ema"):
        import os
        from diffusers import AutoencoderKL
        p = run_dir_or_ckpt
        if os.path.isdir(p):
            p = os.path.join(p, "last.pt")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        a = ck["args"]
        model = DiT(a["model"], cond_dim=ck["norm"]["cond_mean"].numel())
        model.load_state_dict(ck[which] if which in ck else ck["ema"])
        model.to(device).eval()
        vae = AutoencoderKL.from_pretrained(a["vae"], subfolder="vae").to(device).eval()
        return cls(model, vae, ck["norm"], device)

    def norm_cond(self, cls_raw):
        return (cls_raw.to(self.dev).float() - self.cond_mean) / self.cond_std

    @torch.no_grad()
    def encode(self, img):
        """img: (B, 3, 256, 256) in [-1, 1] -> normalised latent."""
        z = self.vae.encode(img.to(self.dev).float()).latent_dist.mean * self.vae_scale
        return (z - self.lat_mean) / self.lat_std

    @torch.no_grad()
    def decode(self, z, bs=16):
        z = z * self.lat_std + self.lat_mean
        out = [self.vae.decode(z[i:i + bs].float() / self.vae_scale).sample for i in range(0, len(z), bs)]
        return ((torch.cat(out) + 1) / 2).clamp(0, 1)

    def invert(self, z, c, **kw):
        return invert(self.model, z, c, **kw)

    def sample(self, noise, c, **kw):
        return sample(self.model, noise, c, **kw)

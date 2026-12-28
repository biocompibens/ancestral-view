"""Generator: latent DiT (flow matching) on the cut-out objects, two backgrounds, two conditions.

Reuses the DiT architecture and the ODE of flow_model.py.

Inputs of the network for one cut-out object:
  mode   0 = white background (target lat_white), 1 = natural background (target lat_nat): learned embedding
  c_obj  cls_white (DINOv3 CLS of the object on a white background), always, whatever the background
  c_bg   cls_bg (DINOv3 CLS of the background alone) in natural mode; learned null vector in white mode
  orient (optional, birds) direction of the object: 0 unknown / dropped, 1 = s > 0, 2 = s < 0;
         embedding initialised at zero (added to an already trained model without disturbing it). cls_white is averaged
         over the mirror image and says nothing about direction: without this input, direction comes from the noise.
  cut    (optional, birds) SAM mask split or holed (e.g. a branch erased, leaving a white band): 0 unknown, 1 intact,
         2 cut; same principle; images are generated with 1.
  pose   (optional) pose vector WITHOUT SHAPE (visibilities, axes of the body and of the head, or axis and direction of a leaf;
         no length); small MLP whose last layer starts at zero; null vector = unknown or dropped pose.
Random dropout of c_obj and c_bg, independent, during training -> separate guidance:
  v = v(∅,∅) + s_obj [v(o,∅) − v(∅,∅)] + s_bg [v(o,b) − v(o,∅)]
"""
import os

import torch
AMP = torch.bfloat16   # float16 on V100 GPUs
import torch.nn as nn

from flow_model import DiT, CondEmbedder, time_grid  # noqa: F401


class DiTR(DiT):
    def __init__(self, size="L", cond_dim=1024, bg_dim=1024, orient=False, cut=False, pose_dim=0, kp_dim=0):
        super().__init__(size, cond_dim=cond_dim)
        dim = self.x_emb.out_channels
        self.b_emb = CondEmbedder(bg_dim, dim)
        self.m_emb = nn.Embedding(2, dim)
        nn.init.normal_(self.b_emb.mlp[0].weight, std=0.02); nn.init.zeros_(self.b_emb.mlp[0].bias)
        nn.init.normal_(self.b_emb.mlp[2].weight, std=0.02); nn.init.zeros_(self.b_emb.mlp[2].bias)
        nn.init.normal_(self.m_emb.weight, std=0.02)
        self.orient = orient
        if orient:
            self.o_emb = nn.Embedding(3, dim)
            nn.init.zeros_(self.o_emb.weight)
        self.cut = cut
        if cut:
            self.k_emb = nn.Embedding(3, dim)
            nn.init.zeros_(self.k_emb.weight)
        self.pose_dim = pose_dim
        if pose_dim:
            self.p_emb = nn.Sequential(nn.Linear(pose_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
            nn.init.zeros_(self.p_emb[2].weight); nn.init.zeros_(self.p_emb[2].bias)
        self.kp_dim = kp_dim   # positions and visibilities of the 15 key points (x, y, v), 0 = free (illustrations only)
        if kp_dim:
            self.kp_emb = nn.Sequential(nn.Linear(kp_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
            nn.init.zeros_(self.kp_emb[2].weight); nn.init.zeros_(self.kp_emb[2].bias)

    def forward(self, x, t, c, bg, mode, drop_c, drop_bg, orient=None, cut=None, pose=None, points=None):
        """mode: (B,) long; drop_c, drop_bg: (B,) bool. In white mode, c_bg is always dropped."""
        B = x.shape[0]
        drop_bg = drop_bg | (mode == 0)
        h = self.x_emb(x).flatten(2).transpose(1, 2) + self.pos
        cond = self.t_emb(t) + self.c_emb(c, drop_c) + self.b_emb(bg, drop_bg) + self.m_emb(mode)
        if self.orient:
            cond = cond + self.o_emb(orient if orient is not None else torch.zeros_like(mode))
        if self.cut:
            cond = cond + self.k_emb(cut if cut is not None else torch.zeros_like(mode))
        if self.pose_dim:
            p = pose if pose is not None else torch.zeros(B, self.pose_dim, device=x.device)
            cond = cond + self.p_emb(p.to(cond.dtype) if p.dtype != cond.dtype else p)
        if self.kp_dim:
            q = points if points is not None else torch.zeros(B, self.kp_dim, device=x.device)
            cond = cond + self.kp_emb(q.to(cond.dtype) if q.dtype != cond.dtype else q)
        for b in self.blocks:
            h = b(h, cond)
        shift, scale = self.ada(cond).chunk(2, dim=1)
        h = self.out(self.norm(h) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1))
        p, n = self.patch, self.n
        h = h.view(B, n, n, p, p, self.in_ch).permute(0, 5, 1, 3, 2, 4)
        return h.reshape(B, self.in_ch, n * p, n * p)


def velocity(model, x, t, c, bg, mode, s_obj=1.0, s_bg=1.0, orient=None, cut=None, pose=None, points=None):
    """Guided velocity. mode: int or tensor (B,). In white mode, only s_obj matters."""
    B, dev = x.shape[0], x.device
    tt = torch.full((B,), float(t), device=dev)
    mode = torch.full((B,), int(mode), device=dev, dtype=torch.long) if not torch.is_tensor(mode) else mode
    ex = {}
    for name, val in (("orient", orient), ("cut", cut)):
        if val is not None:
            ex[name] = torch.full((B,), int(val), device=dev, dtype=torch.long) if not torch.is_tensor(val) else val.to(dev).long()
    if pose is not None:   # (D,), (1, D) or (B, D), float
        p = torch.as_tensor(pose, dtype=torch.float32, device=dev)
        ex["pose"] = (p.view(1, -1) if p.dim() == 1 else p).expand(B, -1)
    if points is not None:   # (D,) or (B, D), float
        q = torch.as_tensor(points, dtype=torch.float32, device=dev)
        ex["points"] = (q.view(1, -1) if q.dim() == 1 else q).expand(B, -1)
    F_, T_ = torch.zeros(B, dtype=torch.bool, device=dev), torch.ones(B, dtype=torch.bool, device=dev)
    combos = [(F_, F_)]                                   # v(o, b)
    if s_obj != 1.0 or s_bg != 1.0:
        combos += [(F_, T_), (T_, T_)]                    # v(o, ∅), v(∅, ∅)
    k = len(combos)
    with torch.autocast("cuda", dtype=AMP):
        v = model(x.repeat(k, 1, 1, 1), tt.repeat(k), c.repeat(k, 1), bg.repeat(k, 1), mode.repeat(k),
                  torch.cat([a for a, _ in combos]), torch.cat([b for _, b in combos]),
                  **{n_: (v_.repeat(k, 1) if v_.dim() == 2 else v_.repeat(k)) for n_, v_ in ex.items()}).float()
    if k == 1:
        return v
    vob, vo, vu = v.chunk(3)
    return vu + s_obj * (vo - vu) + s_bg * (vob - vo)


@torch.no_grad()
def sample(model, noise, c, bg, mode, steps=50, s_obj=1.0, s_bg=1.0, shift=1.0, orient=None, cut=None, pose=None, points=None):
    ts = time_grid(steps, shift)
    x = noise.float()
    for i in range(steps):
        x = x + (ts[i + 1] - ts[i]) * velocity(model, x, ts[i], c, bg, mode, s_obj, s_bg, orient, cut, pose, points)
    return x


@torch.no_grad()
def invert(model, x0, c, bg, mode, steps=50, s_obj=1.0, s_bg=1.0, shift=1.0, fp_iters=3, orient=None, cut=None, pose=None, points=None):
    ts = time_grid(steps, shift)[::-1]
    x = x0.float()
    for i in range(steps):
        ta, tb = ts[i], ts[i + 1]
        xb = x + (tb - ta) * velocity(model, x, ta, c, bg, mode, s_obj, s_bg, orient, cut, pose, points)
        for _ in range(fp_iters):
            xb = x + (tb - ta) * velocity(model, xb, tb, c, bg, mode, s_obj, s_bg, orient, cut, pose, points)
        x = xb
    return x


class GeneratorR:
    """EMA model + VAE + normalisations (inference)."""

    def __init__(self, model, vae, norm, device):
        self.model, self.vae, self.dev, self.norm = model, vae, device, norm
        self.lm = norm["lat_mean"].to(device).view(1, -1, 1, 1)
        self.ls = norm["lat_std"].to(device).view(1, -1, 1, 1)

    @classmethod
    def load(cls, p, device="cuda", which="ema", vae=None):
        """p: checkpoint (.pt) ; vae: local folder of the SD 2.1 VAE (config.json + diffusion_pytorch_model.safetensors),
        shipped with the weights (the stabilityai/stable-diffusion-2-1 repository is no longer public on Hugging Face)."""
        from diffusers import AutoencoderKL
        if os.path.isdir(p):
            p = os.path.join(p, "last.pt")
        ck = torch.load(p, map_location="cpu", weights_only=False)
        model = DiTR(ck["args"]["model"], orient=bool(ck["args"].get("orient")), cut=bool(ck["args"].get("cut")),
                     pose_dim=int(ck["args"].get("pose_dim") or 0), kp_dim=int(ck["args"].get("kp_dim") or 0))
        model.load_state_dict(ck[which] if which in ck else ck["ema"])
        model.to(device).eval()
        vae = (AutoencoderKL.from_pretrained(vae) if vae else
               AutoencoderKL.from_pretrained(ck["args"]["vae"], subfolder="vae")).to(device).eval()
        return cls(model, vae, ck["norm"], device)

    def norm_c(self, x):
        return (x.to(self.dev).float() - self.norm["c_mean"].to(self.dev)) / self.norm["c_std"].to(self.dev)

    def norm_bg(self, x):
        return (x.to(self.dev).float() - self.norm["bg_mean"].to(self.dev)) / self.norm["bg_std"].to(self.dev)

    def lat_in(self, z_stored):
        """Stored latent (already × scaling_factor) -> normalised latent."""
        return (z_stored.to(self.dev).float() - self.lm) / self.ls

    @torch.no_grad()
    def decode(self, z, bs=16):
        z = z * self.ls + self.lm
        out = [self.vae.decode(z[i:i + bs].float() / self.norm["vae_scale"]).sample for i in range(0, len(z), bs)]
        return ((torch.cat(out) + 1) / 2).clamp(0, 1)

"""Shared pieces of the inference tools: trees and node vectors, node names, generator loading, rendering.

Data of one set (oiseaux = birds, fleurs = flowers, feuilles = leaves), in data/<set>/:
  arbre.json    the tree of the site: parent, age (Myr before present), nom (species, or taxon for named ancestors), rapport
                (uncertainty / distinctness ratio of each ancestor: > 1 = uncertain), famille, ordre, n (images) ...
  especes.npy   (n_species, 1024) float32: DINOv3 centre of each species (geometric median of the CLS of its images on white)
  ancetres.npy  (n_ancestors, 1024) float32: M0 posterior expectation of each ancestor (Brownian motion on the DINO space)
  tirages.npy   (n_ancestors, 4, 1024) float16: four posterior samples of each ancestor (fixed noise for the whole tree)
  index.npz     interne (node is an ancestor), m_img, r_img (mean and median radius of the CLS of real images: vectors are moved
                to that radius before generation, as for the figures and the site)
  reglages.json noise seed of the set and generator used
  fonds.npy     (n_species, 1024) float16: natural background of each species, the DINOv3 CLS of the setting alone (object masked)
                of one real image of the species (fonds.csv: its iNaturalist photo id); used by --fond
Node order = arbre.json order (pre-order); species and ancestors are stored in that order."""
import json, os
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
DATA = os.environ.get("AV_DATA", os.path.join(ROOT, "data")); WEIGHTS = os.environ.get("AV_WEIGHTS", os.path.join(ROOT, "weights"))
GEN = {"oiseaux": "oiseaux_allspecies_pas1000000_ema.pt", "fleurs": "plantes_allspecies_pas1115007_ema.pt",
       "feuilles": "plantes_allspecies_pas1115007_ema.pt"}
VAE = "sd21-vae"


class Tree:
    def __init__(self, jeu):
        D = f"{DATA}/{jeu}"; self.jeu = jeu
        self.d = json.load(open(f"{D}/arbre.json")); I = np.load(f"{D}/index.npz")
        self.parent = np.array(self.d["parent"]); self.age = np.array(self.d["age"], float); self.nom = self.d["nom"]
        self.rapport = np.array([np.nan if r is None else r for r in self.d["rapport"]], float)
        self.interne = I["interne"]; self.m_img = I["m_img"].astype(np.float64); self.r_img = float(I["r_img"])
        n = len(self.parent); self.Z = np.zeros((n, 1024), np.float32)
        self.Z[~self.interne] = np.load(f"{D}/especes.npy"); self.Z[self.interne] = np.load(f"{D}/ancetres.npy")
        self._tir = f"{D}/tirages.npy"; self.reg = json.load(open(f"{D}/reglages.json"))
        self.kids = [[] for _ in range(n)]
        for j, p in enumerate(self.parent):
            if p >= 0:
                self.kids[p].append(j)
        self.pos = {}
        for j, s in enumerate(self.nom):
            if s and not s.startswith("within "):     # "within <taxon>": unnamed ancestors inside a taxon (not unique)
                self.pos.setdefault(s.replace("_", " ").lower(), j)

    def fond(self, j):
        """natural background of node j (data/<set>/fonds.npy): the cls_bg of one real image of the species (the image whose setting
        is closest to the mean setting of the species); for an ancestor, that of its descendant species closest to it in DINO"""
        f = f"{DATA}/{self.jeu}/fonds.npy"
        if not os.path.exists(f):
            raise SystemExit(f"{f} missing: update the repository (git pull) for the natural backgrounds")
        if not hasattr(self, "_fonds"):
            self._fonds = np.load(f).astype(np.float32); self._esp = np.cumsum(~self.interne) - 1   # row of each species in fonds.npy
        if self.interne[j]:
            st, leaves = [j], []
            while st:
                x = st.pop(); st += self.kids[x]
                if not self.interne[x]:
                    leaves.append(x)
            j = leaves[int(np.argmin(((self.Z[leaves] - self.Z[j]) ** 2).sum(1)))]
        return self._fonds[self._esp[j]], j

    def tirages(self):
        """(n, 4, 1024): posterior samples for ancestors, the centre itself for species"""
        T = np.repeat(self.Z[:, None], 4, 1); T[self.interne] = np.load(self._tir).astype(np.float32); return T

    def node(self, names):
        """one name (species, or taxon of a named ancestor) or two species (their most recent common ancestor), or a node number"""
        js = []
        for s in names:
            if s.isdigit():
                js.append(int(s)); continue
            k = s.replace("_", " ").lower()
            if k not in self.pos:
                close = [x for x in self.pos if k.split()[0] in x][:8]
                raise SystemExit(f"{s!r} is not in the {self.jeu} tree" + (f" (close: {', '.join(close)})" if close else ""))
            js.append(self.pos[k])
        return js[0] if len(js) == 1 else self.mrca(js[0], js[1])

    def lineage(self, i):
        p = []
        while i >= 0:
            p.append(int(i)); i = self.parent[i]
        return p[::-1]

    def mrca(self, a, b):
        s = set(self.lineage(a)); i = b
        while i not in s:
            i = self.parent[i]
        return int(i)

    def path(self, a, b):
        m = self.mrca(a, b); up, dn = self.lineage(a), self.lineage(b)
        return up[up.index(m):][::-1] + dn[dn.index(m) + 1:]

    def trim(self, lin, thr=1.0):
        """keep the end of a root -> node lineage that lies within the confidence limit (as the site: every ancestor kept has
        an uncertainty / distinctness ratio <= thr)"""
        s = len(lin) - 1
        while s > 0 and (not self.kids[lin[s - 1]] or self.rapport[lin[s - 1]] <= thr):
            s -= 1
        return lin[s:]

    def label(self, j):
        if self.nom[j]:
            return self.nom[j].replace("_", " ")
        return f"ancestor {j} ({self.age[j]:.1f} Myr)"

    def rescale(self, Z):
        dZ = np.asarray(Z, np.float64) - self.m_img
        return (self.m_img + dZ * (self.r_img / np.maximum(np.linalg.norm(dZ, axis=-1, keepdims=True), 1e-9))).astype(np.float32)

    def slerp(self, a, b, ts):
        m, r = self.m_img, self.r_img
        ua = (a - m) / np.linalg.norm(a - m); ub = (b - m) / np.linalg.norm(b - m); om = np.arccos(np.clip(ua @ ub, -1, 1))
        if om < 1e-6:
            return np.stack([m + r * ua] * len(ts))
        return np.stack([m + r * (np.sin((1 - x) * om) * ua + np.sin(x * om) * ub) / np.sin(om) for x in ts])


class Renderer:
    """generator of one set; images 256 px, white background (or natural background from a cls_bg vector)"""

    def __init__(self, jeu, ckpt=None, steps=50, device="cuda"):
        import flow_recolte
        self.F = flow_recolte; self.jeu = jeu; self.steps = steps
        if device == "cuda" and torch.cuda.get_device_capability()[0] < 8:
            flow_recolte.AMP = torch.float16          # no hardware bfloat16 (V100, RTX 8000)
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
        ck = ckpt or f"{WEIGHTS}/{GEN[jeu]}"
        if not os.path.exists(ck):
            raise SystemExit(f"{ck} missing: run  python ancestralview/download.py")
        self.G = flow_recolte.GeneratorR.load(ck, device=device, vae=f"{WEIGHTS}/{VAE}")
        self.pose = torch.tensor(np.load(f"{HERE}/reference/pose_{jeu}.npy"), dtype=torch.float32, device=device).view(1, -1)
        mem = torch.cuda.get_device_properties(0).total_memory / 2 ** 30 if device == "cuda" else 8
        self.bs = 48 if mem > 60 else 32 if mem > 40 else 16 if mem > 20 else 8

    @torch.no_grad()
    def _flow(self, x, c, b, mode):
        ts = self.F.time_grid(self.steps, 1.0); G = self.G
        for k in range(self.steps):
            if self.jeu == "oiseaux":      # orientation guidance (w = 1): head to the left, as in the paper and the site
                v = self.F.velocity(G.model, x, ts[k], c, b, mode, orient=1, pose=self.pose)
                v = v + (v - self.F.velocity(G.model, x, ts[k], c, b, mode, orient=2, pose=self.pose))
            else:
                v = self.F.velocity(G.model, x, ts[k], c, b, mode, pose=self.pose)
            x = x + (ts[k + 1] - ts[k]) * v
        return x

    @torch.no_grad()
    def __call__(self, Z, seed, bg=None):
        """Z: (N, 1024) DINO vectors ALREADY rescaled; seed: noise seed (same noise for every vector: smooth films);
        bg: None (white) or a (1024,) cls_bg vector (natural-background mode) -> (N, 256, 256, 3) uint8"""
        G = self.G; out = []; mode = 0 if bg is None else 1
        b0 = G.norm_bg(torch.zeros(1, 1024) if bg is None else torch.as_tensor(np.asarray(bg), dtype=torch.float32).view(1, -1))
        nz = torch.randn(1, 4, 32, 32, generator=torch.Generator().manual_seed(int(seed))).to(G.dev)
        for i in range(0, len(Z), self.bs):
            c = G.norm_c(torch.as_tensor(np.asarray(Z[i:i + self.bs]))); b = b0.repeat(len(c), 1)
            x = self._flow(nz.repeat(len(c), 1, 1, 1).float(), c, b, mode)
            if not torch.isfinite(x).all():      # float16 overflows with some checkpoints: redo in float32, and stay there
                self.F.AMP = torch.float32; x = self._flow(nz.repeat(len(c), 1, 1, 1).float(), c, b, mode)
            out.append((G.decode(x, 8).permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8))
        return np.concatenate(out)

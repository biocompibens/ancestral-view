#!/usr/bin/env python3
"""High-definition film along a path of the tree of life (birds, flowers or leaves), generated on the fly.

The film follows the tree: on each branch the DINO vector moves from the parent to the child along the great circle of the sphere
of real image embeddings (slerp around their mean), and every frame is generated with the same noise, so the image changes only
because the ancestor changes. Time is proportional to the branch length: --step million years per frame (the site uses ~2, with refinements).

Nodes are named as on the site: one species (or the taxon of a named ancestor), or two species = their most recent common ancestor;
a node number of the site works too.

Examples
  # lineage of the large ground finch, from the oldest ancestor within the confidence limit (as the site's default film)
  python ancestralview/film.py birds --to "Geospiza magnirostris" --out finch
  # the same lineage from the root of the bird tree, 0.25 Myr per frame, posterior sample 2 instead of the expectation
  python ancestralview/film.py birds --to "Geospiza magnirostris" --root --step 0.25 --sample 2 --out finch_root
  # from one species to another through their common ancestor
  python ancestralview/film.py flowers --from "Rosa canina" --to "Prunus spinosa" --out rosaceae
  # from an ancestor (common ancestor of two species) to a species
  python ancestralview/film.py leaves --from "Quercus robur" "Fagus sylvatica" --to "Quercus ilex" --out oaks
  # white background by default; in a natural setting instead: the setting of a real image of the end species, fixed for the whole film
  python ancestralview/film.py birds --to "Geospiza magnirostris" --background --out finch_nature
  # the setting of another species, or any cls_bg vector saved as .npy
  python ancestralview/film.py birds --to "Geospiza magnirostris" --background "Phoenicopterus roseus" --out finch_lagoon
Outputs: <out>/frames/00000.png ... (lossless 256 px), <out>/film.mp4 if ffmpeg is installed (H.264, --fps), <out>/film.json (path,
node of each frame, age)."""
import argparse, json, os, shutil, subprocess, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Tree, Renderer   # noqa: E402
SETS = {"birds": "oiseaux", "flowers": "fleurs", "leaves": "feuilles", "oiseaux": "oiseaux", "fleurs": "fleurs", "feuilles": "feuilles"}   # English names; the French ones still work


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jeu", metavar="set", choices=list(SETS), help="birds, flowers or leaves")
    ap.add_argument("--to", "--vers", dest="vers", metavar="NODE", nargs="+", required=True, help="end node: one name or two species (their common ancestor)")
    ap.add_argument("--from", "--depuis", dest="depuis", metavar="NODE", nargs="+", help="start node; default: the oldest ancestor within the confidence limit")
    ap.add_argument("--root", "--racine", dest="racine", action="store_true", help="start at the root (ancestors beyond the confidence limit included)")
    ap.add_argument("--limit", "--seuil", dest="seuil", metavar="RATIO", type=float, default=1.0, help="confidence limit on the uncertainty / distinctness ratio (site: 1)")
    ap.add_argument("--step", "--pas", dest="pas", metavar="MYR", type=float, default=0.5, help="million years per frame (default 0.5; the site plays ~2)")
    ap.add_argument("--min-frames", "--min-branche", dest="min_branche", metavar="N", type=int, default=4, help="at least this many frames per branch")
    ap.add_argument("--sample", "--tirage", dest="tirage", metavar="K", type=int, choices=[0, 1, 2, 3], help="use posterior sample k of each ancestor (default: expectation)")
    ap.add_argument("--seed", "--graine", dest="graine", metavar="SEED", type=int, help="noise seed (default: the seed of the site for this set)")
    ap.add_argument("--steps", type=int, default=50, help="integration steps of the flow (default 50, as the paper)")
    ap.add_argument("--ckpt", help="generator checkpoint (default: weights/ of the repository)")
    ap.add_argument("--background", "--fond", dest="fond", nargs="*", metavar="SPECIES", help="background of the film: white if omitted (as "
                    "the site); --background alone = the natural setting of the end species (for an ancestor: of its closest descendant "
                    "species), from a real image, fixed for the whole film; or --background <species>, or a cls_bg vector (.npy)")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.jeu = SETS[a.jeu]; T = Tree(a.jeu); b = T.node(a.vers)
    if a.depuis:
        path = T.path(T.node(a.depuis), b)
    else:
        lin = T.lineage(b); path = lin if a.racine else T.trim(lin, a.seuil)
        if len(path) < 2:
            raise SystemExit(f"{T.label(b)}: no ancestor within the confidence limit (ratio of the parent "
                             f"{T.rapport[T.parent[b]]:.2f} > {a.seuil}); use --root to play the lineage anyway")
    V = T.tirages()[:, a.tirage] if a.tirage is not None else T.Z
    Zs, info = [], []
    for k, (u, v) in enumerate(zip(path[:-1], path[1:])):
        n = max(a.min_branche, int(round(abs(T.age[u] - T.age[v]) / a.pas)))
        ts = np.arange(0 if k == 0 else 1, n + 1) / n
        Zs.append(T.slerp(V[u].astype(np.float64), V[v].astype(np.float64), ts))
        info += [{"de": u, "vers": v, "t": float(t), "age": float(T.age[u] + t * (T.age[v] - T.age[u]))} for t in ts]
    Z = T.rescale(np.concatenate(Zs))
    print(f"{a.jeu}: {' -> '.join(T.label(j) for j in (path[0], path[-1]))}, {len(path) - 1} branches, {len(Z)} frames")
    bg = None
    if a.fond is not None:
        if len(a.fond) == 1 and a.fond[0].endswith(".npy"):
            bg = np.load(a.fond[0]).astype(np.float32).reshape(-1); src = a.fond[0]
        else:
            bg, jf = T.fond(T.node(a.fond) if a.fond else path[-1]); src = T.label(jf)
        print(f"natural background: setting of {src}")
    R = Renderer(a.jeu, a.ckpt, a.steps); seed = a.graine if a.graine is not None else T.reg["bruit"]
    os.makedirs(f"{a.out}/frames", exist_ok=True); k = 0
    for i in range(0, len(Z), 4 * R.bs):
        for im in R(Z[i:i + 4 * R.bs], seed, bg):
            Image.fromarray(im).save(f"{a.out}/frames/{k:05d}.png"); k += 1
        print(f"  {k}/{len(Z)}", flush=True)
    json.dump({"jeu": a.jeu, "chemin": [{"noeud": j, "nom": T.label(j), "age": float(T.age[j])} for j in path], "graine": seed,
               "tirage": a.tirage, "fond": a.fond, "pas_Ma": a.pas, "images": info}, open(f"{a.out}/film.json", "w"), indent=1)
    ff = shutil.which("ffmpeg")
    if ff:
        base = [ff, "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i", f"{a.out}/frames/%05d.png"]
        for codec in (["-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p"], ["-c:v", "mpeg4", "-q:v", "2", "-pix_fmt", "yuv420p"]):
            if subprocess.run(base + codec + [f"{a.out}/film.mp4"], capture_output=True).returncode == 0:
                break           # H.264 if this ffmpeg has it, else MPEG-4 part 2
    print(f"-> {a.out}/" + ("film.mp4 and frames/" if ff and os.path.exists(f"{a.out}/film.mp4") else "frames/"))
    if not ff:
        print("no ffmpeg found, so no film.mp4: install it with  conda install -c conda-forge ffmpeg  and run the command again")


if __name__ == "__main__":
    main()

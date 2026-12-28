#!/usr/bin/env python3
"""Images of nodes of the tree (species or ancestors), white background or natural background.

  python ancestralview/image.py birds "Geospiza magnirostris" --out g.png
  python ancestralview/image.py birds "Geospiza magnirostris" "Camarhynchus pallidus" --samples --out ancestor.png
    (common ancestor of two species: expectation and its four posterior samples)
  python ancestralview/image.py flowers "Rosa canina" --seeds 1 2 3 4 --out rosa.png
  python ancestralview/image.py birds "Geospiza magnirostris" --background --out g_bg.png   (setting of a real image of the species; or --background <species>, or --background bg.npy)
Each image is 256 px; several images are put side by side."""
import argparse, os, sys
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Tree, Renderer   # noqa: E402
SETS = {"birds": "oiseaux", "flowers": "fleurs", "leaves": "feuilles", "oiseaux": "oiseaux", "fleurs": "fleurs", "feuilles": "feuilles"}   # English names; the French ones still work


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jeu", metavar="set", choices=list(SETS), help="birds, flowers or leaves"); ap.add_argument("noeud", metavar="node", nargs="+")
    ap.add_argument("--samples", "--tirages", dest="tirages", action="store_true", help="also the four posterior samples (ancestors)")
    ap.add_argument("--seeds", "--graines", dest="graines", metavar="SEED", type=int, nargs="+", help="noise seeds (default: the seed of the site)")
    ap.add_argument("--background", "--fond", dest="fond", nargs="*", metavar="SPECIES", help="white background if omitted; --background alone = the setting of this node's species (closest "
                    "descendant species for an ancestor); or a species name, or a cls_bg vector (.npy)")
    ap.add_argument("--ckpt"); ap.add_argument("--steps", type=int, default=50); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.jeu = SETS[a.jeu]; T = Tree(a.jeu); j = T.node(a.noeud); Z = [T.Z[j]]
    if a.tirages and T.interne[j]:
        Z += list(T.tirages()[j])
    Z = T.rescale(np.stack(Z)); R = Renderer(a.jeu, a.ckpt, a.steps); bg = None
    if a.fond is not None:
        bg = np.load(a.fond[0]).astype(np.float32).reshape(-1) if len(a.fond) == 1 and a.fond[0].endswith(".npy") else T.fond(T.node(a.fond) if a.fond else j)[0]
    ims = np.concatenate([R(Z, s, bg) for s in (a.graines or [T.reg["bruit"]])])
    W = Image.new("RGB", (256 * len(ims), 256), "white")
    for i, im in enumerate(ims):
        W.paste(Image.fromarray(im), (256 * i, 0))
    W.save(a.out); print(f"{T.label(j)}: {len(ims)} image(s) -> {a.out}")


if __name__ == "__main__":
    main()

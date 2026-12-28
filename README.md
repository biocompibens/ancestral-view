# Ancestral View — generating ancestors along the tree of life

Inference code and data for *Seeing ancestral birds and plants*: images of ancestors of birds, flowers and leaves, generated from the
position of each ancestor in the DINOv3 embedding space of iNaturalist images, reconstructed along a dated, genetic tree of life.

This repository makes the films and images of the website (https://biocompibens.github.io/ancestral-view-site/), at any frame rate,
from any node to any node, and the posterior samples of every ancestor. It contains

| | |
|---|---|
| `ancestralview/` | the generator (rectified-flow DiT in the latent space of the SD 2.1 VAE, conditioned on DINOv3 ViT-L/16 CLS), `film.py`, `image.py`, `download.py` |
| `data/<set>/` | for birds (`oiseaux`), flowers (`fleurs`) and leaves (`feuilles`); on the command line the set is `birds`, `flowers` or `leaves`: the tree of the site, the DINO centre of each species, the M0 posterior expectation and four posterior samples of each ancestor, the noise seed of the site |
| `trees/article/` | the dated genetic trees of the analyses of the article (birds: Aves 1.7, species placed by a primary molecular study; plants: GBOTB, Smith & Brown 2018, genetic placements) |
| `trees/test_species/` | species never used to train the hold-out generators (900 000 steps) nor to estimate ancestors in the evaluations |
| release `generators-1M` | weights of the two generators at 1 000 000 steps (EMA, trained on all species), the hold-out generators at 900 000 steps (test species never trained; `download.py holdout`) and the SD 2.1 VAE |

## Install

Requirements: [conda](https://docs.conda.io/en/latest/miniconda.html) (Miniconda is enough), an NVIDIA GPU with a recent driver, and `git`.

### Linux

```bash
git clone https://github.com/biocompibens/ancestral-view.git && cd ancestral-view
conda create -n ancestralview python=3.10 && conda activate ancestralview
python -m pip install -r requirements.txt   # the default torch build includes CUDA
conda install -c conda-forge ffmpeg         # to write film.mp4 (else frames only)
python ancestralview/download.py           # ~4 GB into weights/
```

### Windows

Install Miniconda (installer from the link above, or `winget install Anaconda.Miniconda3`), then open **Anaconda Prompt**
from the Start menu (or run `conda init powershell` once and reopen PowerShell). On Windows, torch must be installed from the
PyTorch CUDA index first, otherwise pip installs a CPU-only build:

```bat
git clone https://github.com/biocompibens/ancestral-view.git
cd ancestral-view
conda create -n ancestralview python=3.10
conda activate ancestralview
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
conda install -c conda-forge ffmpeg
python ancestralview/download.py
```

The commands below are the same on both systems.

## Films along the tree

```bash
# lineage of the large ground finch, from the oldest ancestor within the confidence limit (the site's default film)
python ancestralview/film.py birds --to "Geospiza magnirostris" --out finch
# from the root, 0.25 million years per frame, posterior sample 2 instead of the expectation
python ancestralview/film.py birds --to "Geospiza magnirostris" --root --step 0.25 --sample 2 --out finch_root
# from one species to another, through their most recent common ancestor
python ancestralview/film.py flowers --from "Rosa canina" --to "Prunus spinosa" --out rosaceae
# the background is white unless --background is given; --background alone = the natural setting of the end species (from a real
# image, fixed for the whole film); --background "<species>" = the setting of another species
python ancestralview/film.py birds --to "Geospiza magnirostris" --background --out finch_nature
python ancestralview/film.py birds --to "Geospiza magnirostris" --background "Phoenicopterus roseus" --out finch_lagoon
```

Sets: `birds`, `flowers`, `leaves`. A node is named as on the website: one species (or the taxon of a named ancestor), or two species for their most recent common
ancestor, or the node number of the site. Frames are lossless 256 px PNG; `film.mp4` is written if `ffmpeg` is on the PATH.
On each branch the DINO vector moves from parent to child along the great circle of the sphere of real image embeddings; every frame
uses the same noise, so the image changes only because the ancestor changes. Ancestors whose uncertainty exceeds their distinctness
(ratio > 1, shown in red on the site) are skipped unless `--root` is given.
With `--background`, the generator draws the organism in a natural setting instead of on white: the setting is the DINOv3 CLS of the
background alone (object masked) of one real iNaturalist image of the species, the one whose setting is closest to the mean setting
of the species (`data/<set>/fonds.npy`; `fonds.csv` gives its iNaturalist photo id). For an ancestor, the setting of its descendant
species closest to it is used. Only DINOv3 vectors are distributed, no image.

## Images of nodes

```bash
python ancestralview/image.py birds "Geospiza magnirostris" "Camarhynchus pallidus" --samples --out ancestor.png
```

## Method in brief

Each species is the mean vector of the DINOv3 CLS of its images on a white background (iNaturalist research-grade
observations; object segmented with Grounding DINO and SAM 2.1, checked by Qwen2.5-VL). Ancestors are the posterior expectation
of a Brownian motion on the 1 024-dimensional DINO space along the dated tree (M0), with the posterior variance giving the
samples. The generator turns any DINO vector into an image. Full methods: the article.

Licences of the iNaturalist images used for the analyses are listed with the data release.

## Licence

Code: MIT License. Data (trees, ancestral profiles, node vectors, tables): CC BY 4.0. Model weights (generators): CC BY-NC 4.0, as many iNaturalist training images carry non-commercial licences. The SD 2.1 VAE: CreativeML Open RAIL++-M; DINOv3: DINOv3 License (Meta) (see the release).

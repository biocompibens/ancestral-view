#!/usr/bin/env python3
"""Downloads the generator weights and the SD 2.1 VAE from the GitHub release of this repository into weights/, and checks them.
  python ancestralview/download.py            (both generators, ~3.7 GB, and the VAE, ~0.3 GB)
  python ancestralview/download.py oiseaux    (birds only); plantes (flowers and leaves)
  python ancestralview/download.py holdout    (also the hold-out generators at 900 000 steps, test species never trained, ~3.7 GB)
GITHUB_TOKEN, if set, is used to authenticate the download (optional)."""
import hashlib, json, os, sys, tarfile, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
W = os.environ.get("AV_WEIGHTS", os.path.join(ROOT, "weights")); M = json.load(open(os.path.join(HERE, "weights.json")))


def get(name):
    a = M["assets"][name]; dst = os.path.join(W, name)
    if os.path.exists(dst) and os.path.getsize(dst) == a["size"]:
        print(f"{name}: present"); return dst
    tok = os.environ.get("GITHUB_TOKEN")
    if tok:   # authenticated download: the API url of the asset, with the token
        req = urllib.request.Request(f"https://api.github.com/repos/{M['repo']}/releases/tags/{M['tag']}",
                                     headers={"Authorization": f"Bearer {tok}"})
        url = {x["name"]: x["url"] for x in json.load(urllib.request.urlopen(req))["assets"]}[name]
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}", "Accept": "application/octet-stream"})
    else:
        req = urllib.request.Request(f"https://github.com/{M['repo']}/releases/download/{M['tag']}/{name}")
    os.makedirs(W, exist_ok=True); h = hashlib.sha256(); got = 0
    with urllib.request.urlopen(req) as r, open(dst + ".part", "wb") as f:
        while True:
            b = r.read(1 << 22)
            if not b:
                break
            f.write(b); h.update(b); got += len(b); print(f"\r{name}: {got / 1e9:.2f} / {a['size'] / 1e9:.2f} GB", end="", flush=True)
    print()
    if h.hexdigest() != a["sha256"]:
        raise SystemExit(f"{name}: checksum mismatch")
    os.replace(dst + ".part", dst); return dst


want = [w for w in sys.argv[1:] if w != "holdout"] or ["oiseaux", "plantes"]
for n in M["assets"]:
    if n.endswith(".pt") and (not any(n.startswith(w) for w in want) or ("holdout" in n and "holdout" not in sys.argv)):
        continue
    p = get(n)
    if n.endswith(".tar"):
        with tarfile.open(p) as t:
            t.extractall(W)
print(f"weights in {W}")

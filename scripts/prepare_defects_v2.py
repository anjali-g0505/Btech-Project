"""Merges your annotated close-ups with three public defect datasets into one YOLO dataset for DATRACS v2 Stage 4.

Sources (read straight from the zips, nothing is executed from them):
  own   data/defects_yolo.zip                                   62 phone close-ups incl. _h/_v flips (v1 dataset;
                                                                a photo and its flips share the original's v1 split,
                                                                fixing v1's flip leakage across train/val/test)
  dc    data/defect_sources/Defect-Clothes.v3i.yolov8.zip       1482 garment photos, CC BY 4.0 (hawadz, Roboflow)
  td    data/defect_sources/Textile Damage Identifier.v3i.yolov8.zip  183 photos x 3 augmented copies, CC BY 4.0
  tl    data/defect_sources/TILDA-OBB.zip                       1562 TILDA fabric images, oriented boxes, CC BY 4.0

Unified classes: 0 hole, 1 tear, 2 stain, 3 loose thread.
Leakage control: augmented copies (same Roboflow source name) and near-duplicate images (across all sources) are
grouped, and whole groups are assigned to one split (80/10/10 per source, seed 42). A near-duplicate needs both a
close 64-bit dHash (Hamming <= 5) and a near-identical 16x16 thumbnail (mean abs. difference < 6 grey levels): the
hash alone chains hundreds of plain, similar-looking TILDA fabrics into one group.

Output: data/defects_v2_yolo/ (+ .zip for Kaggle) with the same layout as data/defects_yolo.zip.
Usage: python scripts/prepare_defects_v2.py
"""
import collections
import io
import random
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "defect_sources"
OUT = ROOT / "data" / "defects_v2_yolo"
NAMES = ["hole", "tear", "stain", "loose thread"]
SPLITS = ("train", "val", "test")

SOURCES = {
    "own": dict(zip=ROOT / "data" / "defects_yolo.zip", prefix="",
                classes={0: "hole", 1: "loose thread", 2: "loose thread", 3: "loose thread"}),
    "dc": dict(zip=SRC / "Defect-Clothes.v3i.yolov8.zip", prefix="",
               classes={0: None, 1: "tear", 2: "hole", 3: "stain"}),  # 0 = 'clothes' (garment outline), dropped
    "td": dict(zip=SRC / "Textile Damage Identifier.v3i.yolov8.zip", prefix="",
               classes={0: "hole", 1: "loose thread", 2: "stain", 3: "tear"}),
    "tl": dict(zip=SRC / "TILDA-OBB.zip", prefix="TILDA-OBB/TILDA-OBB/TILDA-OBB-ALL/",
               classes={0: "tear", 1: "stain", 2: "hole", 3: "stain", 4: "loose thread"}),  # Cut, Foreign Object,
}                                                                                          # Hole, Stain, Thread Defect


def _boxes(text, cmap):
    """YOLO box or polygon/OBB lines -> [(class, xc, yc, w, h)] in the unified classes."""
    out = []
    for line in text.strip().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        name = cmap.get(int(p[0]))
        if name is None:
            continue
        v = np.array(p[1:], float)
        if len(v) == 4:
            xc, yc, w, h = v
            x0, y0, x1, y1 = xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2
        else:
            xs, ys = v[0::2], v[1::2]
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
        x0, y0, x1, y1 = np.clip([x0, y0, x1, y1], 0, 1)
        if x1 - x0 < 0.002 or y1 - y0 < 0.002:
            continue
        out.append((NAMES.index(name), (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))
    return out


def _dhash(img):
    g = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR), np.int16)
    return int("".join("1" if b else "0" for b in (g[:, 1:] > g[:, :-1]).ravel()), 2)


def _thumb(img):
    return np.asarray(img.convert("L").resize((16, 16), Image.BILINEAR), np.float32)


def collect():
    rows = []
    for src, cfg in SOURCES.items():
        zf = zipfile.ZipFile(cfg["zip"])
        names = set(zf.namelist())
        imgs = sorted(n for n in names if n.startswith(cfg["prefix"]) and ("/images/" in n or n.startswith("images/"))
                      and n.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
        for n in imgs:
            lab = ("labels/" + n[len("images/"):] if n.startswith("images/") else
                   n.replace("/images/", "/labels/")).rsplit(".", 1)[0] + ".txt"
            text = zf.read(lab).decode() if lab in names else ""
            if src == "own":  # v1 zip layout: images/<split>/x.jpg
                orig_split = n.split("/")[1]
            else:             # Roboflow layout: <split>/images/x.jpg
                orig_split = n[len(cfg["prefix"]):].split("/")[0]
            data = zf.read(n)
            img = Image.open(io.BytesIO(data))
            boxes = _boxes(text, cfg["classes"])
            fname = n.rsplit("/", 1)[1]
            rows.append(dict(source=src, member=n, file=fname, stem=fname.split(".rf.")[0],
                             orig_split="val" if orig_split == "valid" else orig_split, data=data,
                             boxes=boxes, dhash=_dhash(img), thumb=_thumb(img)))
        print(f"  {src}: {len(imgs)} images")
    return rows


def group(rows):
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    def union(i, j):
        parent[find(i)] = find(j)

    by_stem = collections.defaultdict(list)
    for i, r in enumerate(rows):  # own close-ups: 2.jpg, 2_h.jpg, 2_v.jpg are flips of one photo
        key = re.sub(r"_[hv]$", "", r["stem"].rsplit(".", 1)[0]) if r["source"] == "own" else r["stem"]
        by_stem[(r["source"], key)].append(i)
    for idx in by_stem.values():
        for j in idx[1:]:
            union(idx[0], j)
    h = np.array([r["dhash"] for r in rows], np.uint64)
    bits = np.unpackbits(h.view(np.uint8).reshape(-1, 8), axis=1)
    thumbs = np.stack([r["thumb"] for r in rows])
    for i in range(len(rows)):
        d = (bits[i + 1:] != bits[i]).sum(1)
        for j in np.where(d <= 5)[0]:
            j = i + 1 + int(j)
            if np.abs(thumbs[i] - thumbs[j]).mean() < 6:
                union(i, j)
    return [find(i) for i in range(len(rows))]


def assign_splits(rows, groups, seed=42):
    members = collections.defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    split_of = {}
    for g, idx in members.items():  # groups with your own images keep the v1 split of the un-flipped original
        own = sorted((bool(re.search(r"_[hv]\.", rows[i]["file"])), rows[i]["orig_split"])
                     for i in idx if rows[i]["source"] == "own")
        if own:
            split_of[g] = own[0][1]
    rng = random.Random(seed)
    for src in ("dc", "td", "tl"):
        gs = sorted({groups[i] for i, r in enumerate(rows) if r["source"] == src} - set(split_of))
        rng.shuffle(gs)
        n = len(gs)
        for k, g in enumerate(gs):
            split_of[g] = "train" if k < 0.8 * n else "val" if k < 0.9 * n else "test"
    return [split_of[g] for g in groups]


def main():
    print("reading sources ...")
    rows = collect()
    groups = group(rows)
    splits = assign_splits(rows, groups)
    if OUT.exists():
        shutil.rmtree(OUT)
    for s in SPLITS:
        (OUT / "images" / s).mkdir(parents=True); (OUT / "labels" / s).mkdir(parents=True)
    manifest = []
    for i, (r, s) in enumerate(zip(rows, splits)):
        ext = r["file"].rsplit(".", 1)[1].lower()
        name = f"{r['source']}_{i:05d}"
        (OUT / "images" / s / f"{name}.{ext}").write_bytes(r["data"])
        (OUT / "labels" / s / f"{name}.txt").write_text(
            "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in r["boxes"]))
        manifest.append(dict(name=name, source=r["source"], split=s, group=groups[i], original=r["member"],
                             n_boxes=len(r["boxes"]),
                             **{f"n_{c}": sum(b[0] == k for b in r["boxes"]) for k, c in enumerate(NAMES)}))
    (OUT / "data.yaml").write_text("path: .\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   f"names: {dict(enumerate(NAMES))}\n")
    m = pd.DataFrame(manifest)
    m.to_csv(OUT / "manifest.csv", index=False)
    (OUT / "SOURCES.txt").write_text(__doc__)
    shutil.make_archive(str(OUT), "zip", OUT)

    dup = m.groupby("group")["source"].agg(lambda s: "+".join(sorted(set(s))))
    print(f"\nimages per source/split:\n{pd.crosstab(m['source'], m['split'], margins=True)}")
    print(f"\nboxes per class/split:\n{m.groupby('split')[[f'n_{c}' for c in NAMES]].sum()}")
    print(f"\nimages without defect boxes (background): {(m['n_boxes'] == 0).sum()}")
    print(f"near-duplicate groups spanning sources: {dup[dup.str.contains('[+]', regex=True)].value_counts().to_dict()}")
    sizes = m["group"].value_counts()
    print(f"groups with >1 image: {(sizes > 1).sum()} | largest group: {sizes.max()} images")
    print(f"\nwrote {OUT} and {OUT}.zip ({Path(str(OUT) + '.zip').stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()

"""DATRACS v4 data preparation for Zenodo record 13788681 (clothing_v3.zip).

    python scripts/prepare_zenodo_v4.py extract     zip -> data/zenodo_v4/raw (labels, front, brand only; resumable)
    python scripts/prepare_zenodo_v4.py manifest    -> data/zenodo_v4/manifest.csv (labels, hashes, duplicate groups)
    python scripts/prepare_zenodo_v4.py split       -> data/zenodo_v4/split.csv (A 60 / B 25 / C 15, A has 10% val)
    python scripts/prepare_zenodo_v4.py cache       -> data/zenodo_v4/cache (garment 512 / 1024 / full, brand 1024)
    python scripts/prepare_zenodo_v4.py all

Every step skips work that is already on disk.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
import datracs_v4 as D  # noqa: E402

OUT = REPO / "data" / "zenodo_v4"
ZIP = OUT / "clothing_v3.zip"
RAW = OUT / "raw"
CACHE = OUT / "cache"
NAME_RE = re.compile(r"^(labels|front|brand)_(.+?)\.(json|jpg|jpeg)$", re.I)
LABEL_KEYS = ["material", "type", "trend", "usage", "condition", "pilling", "stains", "holes", "brand", "category",
              "size", "season", "colors", "cut", "pattern", "price", "smell", "damageimage", "damageloc", "damage"]
SEED = 42


def log(msg):
    print(f"{time.strftime('%H:%M:%S')}  {msg}", flush=True)


# ---------------------------------------------------------------------------------------------- extract
def rel_path(member):
    """Zip member -> path below raw/ (<station>/<month>/<file>), or None if it is not a wanted file."""
    parts = member.split("/")
    if not NAME_RE.match(parts[-1]):
        return None
    for i, p in enumerate(parts[:-1]):
        if re.fullmatch(r"station\d+|test100", p, re.I):
            return "/".join(parts[i:])
    return None


def extract():
    n_new = n_old = 0
    with zipfile.ZipFile(ZIP) as z:
        infos = [(i, rel_path(i.filename)) for i in z.infolist() if not i.is_dir()]
        want = [(i, r) for i, r in infos if r]
        log(f"{len(infos)} files in the zip, {len(want)} wanted ({sum(i.file_size for i, _ in want) / 1e9:.1f} GB)")
        for k, (i, r) in enumerate(want):
            dst = (RAW / r).resolve()
            if not dst.is_relative_to(RAW.resolve()):
                raise ValueError(f"unsafe path in zip: {i.filename}")
            if dst.exists() and dst.stat().st_size == i.file_size:
                n_old += 1
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".tmp")
            tmp.write_bytes(z.read(i))
            os.replace(tmp, dst)
            n_new += 1
            if (k + 1) % 5000 == 0:
                log(f"  {k + 1}/{len(want)}")
    log(f"extracted {n_new} files, {n_old} already there")


# ---------------------------------------------------------------------------------------------- manifest
def read_json(p):
    raw = p.read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            d = json.loads(raw.decode(enc))
            return d if isinstance(d, dict) else None
        except ValueError:
            continue
    return None


def flat(v):
    if isinstance(v, (list, tuple)):
        return "; ".join(str(x) for x in v)
    if isinstance(v, dict):
        return json.dumps(v, ensure_ascii=False)
    return "" if v is None else str(v).strip()


def front_hashes(p):
    """md5 of the file + a 256-bit difference hash (hex); ('', '') if unreadable."""
    try:
        md5 = hashlib.md5(p.read_bytes()).hexdigest()
        with Image.open(p) as im:
            im.draft("L", (256, 256))
            g = np.asarray(im.convert("L").resize((17, 16), Image.Resampling.BOX), np.int16)
        return md5, np.packbits(g[:, 1:] > g[:, :-1]).tobytes().hex()
    except Exception:
        return "", ""


def duplicate_groups(md5s, dhashes, thr=8):
    """Union-find over equal md5 or dhash distance <= thr (of 256 bits). Returns (group ids, number of near pairs)."""
    n = len(md5s)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    first = {}
    for i, m in enumerate(md5s):
        if m:
            parent[find(i)] = find(first.setdefault(m, i))
    ok = np.array([i for i, h in enumerate(dhashes) if h], dtype=np.int64)
    pairs = 0
    if len(ok):
        H = np.frombuffer(b"".join(bytes.fromhex(dhashes[i]) for i in ok), np.uint64).reshape(len(ok), 4)
        for a in range(len(ok) - 1):
            d = np.bitwise_count(H[a + 1:] ^ H[a]).sum(1)
            for b in np.nonzero(d <= thr)[0]:
                pairs += 1
                parent[find(int(ok[a + 1 + b]))] = find(int(ok[a]))
    return [find(i) for i in range(n)], pairs


def manifest():
    files = {}
    for p in RAW.rglob("*"):
        m = NAME_RE.match(p.name)
        if m and p.is_file():
            files.setdefault((p.parent, m.group(2)), {})[m.group(1).lower()] = p
    log(f"{len(files)} garments (folder + timestamp) found in raw/")
    rows, bad_json, no_json, no_front, keys = [], 0, 0, 0, {}
    for (folder, ts), f in sorted(files.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        rel = folder.relative_to(RAW)
        if "front" not in f:
            no_front += 1
            continue
        lab = read_json(f["labels"]) if "labels" in f else {}
        if "labels" not in f:
            no_json += 1
        elif lab is None:
            bad_json += 1
            lab = {}
        for k in lab:
            keys[k] = keys.get(k, 0) + 1
        low = {str(k).lower(): v for k, v in lab.items()}
        rows.append({"item_id": f"{'_'.join(rel.parts)}_{ts}", "station": rel.parts[0], "folder": rel.as_posix(),
                     "timestamp": ts, "front": f["front"].relative_to(OUT).as_posix(),
                     "brand_img": f["brand"].relative_to(OUT).as_posix() if "brand" in f else "",
                     "has_brand": int("brand" in f), **{f"lab_{k}": flat(low.get(k)) for k in LABEL_KEYS},
                     "has_holes_key": int("holes" in low)})
    df = pd.DataFrame(rows)
    log(f"rows {len(df)}; no front image {no_front}; no label file {no_json}; unreadable label json {bad_json}")
    log("label keys seen: " + json.dumps(dict(sorted(keys.items(), key=lambda kv: -kv[1])), ensure_ascii=False))
    df["fabric"] = [D.fabric_label(m, t, r) or "" for m, t, r in zip(df.lab_material, df.lab_type, df.lab_trend)]
    soft = [D.soft_fabric_target(m, t, r) for m, t, r in zip(df.lab_material, df.lab_type, df.lab_trend)]
    for j, c in enumerate(D.FIBRE_CLASSES):
        df[f"soft_{c}"] = [np.nan if s is None else round(float(s[j]), 4) for s in soft]
    df["stain_lvl"] = [D.stain_level_v4(v or None) for v in df.lab_stains]
    df["hole_lvl"] = [D.hole_level_v4(v or None) for v in df.lab_holes]
    df["pill_lvl"] = [D.pilling_level(float(v)) if re.fullmatch(r"\d+(\.0+)?", v) else -1 for v in df.lab_pilling]
    df["cond_lvl"] = [D.condition_level_v4(v) for v in df.lab_condition]
    log(f"material text present but not parsed: {int(((df.lab_material != '') & (df.fabric == '')).sum())}, "
        f"material empty: {int((df.lab_material == '').sum())}")
    bad = df[(df.lab_material != "") & (df.fabric == "")].lab_material.value_counts().head(25)
    log("most common unparsed materials: " + json.dumps(bad.to_dict(), ensure_ascii=False))
    for c in ["station", "has_brand", "fabric", "stain_lvl", "hole_lvl", "pill_lvl", "cond_lvl"]:
        log(f"{c}: " + json.dumps({str(k): int(v) for k, v in df[c].value_counts().items()}))
    for c, lv in [("lab_stains", "stain_lvl"), ("lab_holes", "hole_lvl"), ("lab_pilling", "pill_lvl"),
                  ("lab_condition", "cond_lvl")]:
        fail = df[(df[c] != "") & (df[lv] < 0)][c].value_counts().head(10).to_dict()
        log(f"{c}: values not parsed: {json.dumps(fail, ensure_ascii=False)}")
    log("hashing front images")
    with ThreadPoolExecutor(16) as ex:
        hs = list(ex.map(front_hashes, [OUT / p for p in df.front]))
    df["front_md5"], df["front_dhash"] = [h[0] for h in hs], [h[1] for h in hs]
    log(f"unreadable front images: {sum(1 for h in hs if not h[1])}")
    df["dup_group"], pairs = duplicate_groups(df.front_md5.tolist(), df.front_dhash.tolist())
    sz = df.groupby("dup_group").size()
    log(f"exact duplicate fronts: {len(df) - df.front_md5.nunique()}; near pairs: {pairs}; groups with >1 item: "
        f"{int((sz > 1).sum())}; largest group: {int(sz.max())}")
    df.to_csv(OUT / "manifest.csv", index=False)
    log(f"wrote manifest.csv ({len(df)} rows)")


# ---------------------------------------------------------------------------------------------- split
def split():
    """Group split stratified by the hard fabric label of the group's first garment, so that the rare classes
    (silk, linen) keep the 60/25/15 proportions."""
    df = pd.read_csv(OUT / "manifest.csv", dtype={"lab_holes": str}, keep_default_na=False)
    df = df[(df.station.str.lower() != "test100") & (df.front_dhash != "")].copy()
    rng = np.random.default_rng(SEED)
    g = df.groupby("dup_group", sort=True).agg(fabric=("fabric", "first"), n=("item_id", "size")).reset_index()
    assign = {}
    for _, gg in g.groupby("fabric", sort=True):
        gg = gg.iloc[rng.permutation(len(gg))]
        mid = (gg.n.cumsum() - gg.n / 2) / gg.n.sum()
        for grp, m in zip(gg.dup_group, mid):
            # A 0-0.60 (its last tenth is validation), B 0.60-0.85, C 0.85-1
            assign[grp] = "A_train" if m < 0.54 else "A_val" if m < 0.60 else "B" if m < 0.85 else "C"
    df["part"] = df.dup_group.map(assign)
    df["split"] = df.part.str[0]
    df[["item_id", "dup_group", "split", "part"]].to_csv(OUT / "split.csv", index=False)
    log("split: " + json.dumps(df.part.value_counts().to_dict()))
    print(pd.crosstab(df.fabric, df.part).to_string(), flush=True)


# ---------------------------------------------------------------------------------------------- cache
def save_jpg(arr, dst):
    tmp = dst.with_name(dst.name + ".tmp")
    Image.fromarray(arr).save(tmp, format="JPEG", quality=95)
    os.replace(tmp, dst)


def garment_paths(item):
    return {k: CACHE / k / f"{item}.jpg" for k in ("g512", "g1024", "gfull")}


def u2net_session():
    import torch  # noqa: F401  (loads the CUDA DLLs that onnxruntime needs)
    import onnxruntime as ort
    os.environ.setdefault("U2NET_HOME", str(REPO / "runs" / "u2net"))
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    from rembg import new_session
    prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    s = new_session("u2net", providers=prov)
    log(f"U2-Net providers: {s.inner_session.get_providers()}")
    return s


def cache(limit=None, workers=12):
    sp = pd.read_csv(OUT / "split.csv")
    df = pd.read_csv(OUT / "manifest.csv", keep_default_na=False)
    df = df[df.item_id.isin(set(sp.item_id))]
    if limit:
        df = df.sample(min(limit, len(df)), random_state=SEED)
    for k in ("g512", "g1024", "gfull", "brand"):
        (CACHE / k).mkdir(parents=True, exist_ok=True)
    sess = u2net_session()
    no_mask, failed, t0 = [], [], time.time()

    def one(r):
        try:
            out = garment_paths(r.item_id)
            if not all(p.exists() for p in out.values()):
                img = D.to_rgb_array(OUT / r.front, max_side=2400)
                mask = np.array(sess.predict(Image.fromarray(img))[0]) > 127
                crop, frac = D.garment_crop(img, mask)
                if crop is None:  # unusable mask: keep the whole photo
                    no_mask.append(r.item_id)
                    crop = D.resize_long(img, D.V4_FULL_MAX)
                save_jpg(D.letterbox(crop, 512, False), out["g512"])
                save_jpg(D.letterbox(crop, 1024, False), out["g1024"])
                save_jpg(crop, out["gfull"])
            b = CACHE / "brand" / f"{r.item_id}.jpg"
            if r.brand_img and not b.exists():
                save_jpg(D.resize_long(D.to_rgb_array(OUT / r.brand_img, max_side=10000), D.BRAND_CACHE_SIDE), b)
        except Exception as e:
            failed.append((r.item_id, repr(e)))

    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(one, list(df.itertuples())), start=1):
            if i % 1000 == 0:
                log(f"  {i}/{len(df)} ({i / (time.time() - t0):.1f}/s), no usable mask {len(no_mask)}, "
                    f"failed {len(failed)}")
    log(f"cached {len(df)} garments; no usable mask this run: {len(no_mask)}; failed: {len(failed)}")
    for f in failed[:20]:
        log(f"  failed {f}")
    if len(failed) > 0.02 * len(df):
        raise SystemExit("more than 2% of the garments failed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["extract", "manifest", "split", "cache", "all"])
    ap.add_argument("--limit", type=int, default=None, help="cache only this many garments")
    a = ap.parse_args()
    if a.step in ("extract", "all"):
        extract()
    if a.step in ("manifest", "all"):
        manifest()
    if a.step in ("split", "all"):
        split()
    if a.step in ("cache", "all"):
        cache(a.limit)

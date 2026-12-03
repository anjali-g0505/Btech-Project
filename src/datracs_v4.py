"""DATRACS v4 — seven-stage cascaded inference pipeline for textile waste sorting.

v4 starts from src/datracs_v3.py (kept unchanged). v4 only changes Stage 2 (see the "STAGE 2 v4" section at the end of
this file; the v3 Stage-2 code above it is kept so the rest of the pipeline still runs):
  * data: the original Zenodo 13788681 release (clothing_v3.zip), front view + brand-label close-up per garment
  * two views through one shared EfficientNet-B3: garment (front, U2-Net background removal, bbox crop) and texture
    (brand-label close-up); fabric head on both pooled features + a has-brand flag, condition heads on the garment
    view only; 30% branch dropout of the brand view in training
  * heads: fabric, stain, hole, pilling, condition (1-5); no usage head
  * soft fabric targets from the composition (soft-target cross-entropy over 7 fibre classes); "Mixed Fabric" is
    predicted when no fibre reaches 0.80; evaluated against the v3 hard labels (`fabric_label`)
  * class-weighted fabric loss + sqrt-inverse-frequency sampling on the dominant fibre
  * garment-view resolution ablation (512 / 1024 / native crop), resumable training with per-epoch checkpoints

v3 header follows.

DATRACS v3 — seven-stage cascaded inference pipeline for textile waste sorting.

v3 starts from src/datracs_v2.py (kept unchanged so the first Kaggle run stays reproducible). Changes in v3:
  * Stage 2 at 512 px (v2: 300) to keep pilling / small holes / stains visible
  * Stage 2 training draws garments with sqrt class-balanced sampling and gives the poorly-performing classes
    (Upcycle, Downcycle, Energy Recovery) extra geometric augmentation; the usage loss is then unweighted
  * Stage 1 enhancement ablation: Stage 2 can be trained on enhanced (Retinex+CLAHE+Gabor) or plain inputs
    (`enhance_cnn`); the cache stores both, the notebook trains both and keeps the better one on validation
  * Stage 4 detector trained on the merged 3,655-image defect dataset (hole / tear / stain / loose thread, see
    scripts/prepare_defects_v2.py); on whole garments it now keeps holes, tears and stains (v2: confident small
    holes only), and the CAM-localised condition heads only fill in defect types the detector did not find
  * per-source defect test scores

v2 changes over src/datracs.py (v1):
  * data: full 31.6k-item, 1080x1920 front-view release (fnauman/fashion-second-hand-front-only-rgb, white
    background) instead of the 21.5k 224-px mirror; Stage 1 has a fast path for white cut-out backgrounds
  * Stage 2 at 300 px (EfficientNet-B3 native) with two extra heads trained on set A: usage (sorting category,
    class-weighted) and condition (1-5)
  * Stage 7 gets those head outputs + the raw stain/hole/pilling probabilities (24 features instead of 16);
    XGBoost uses sqrt class weights, 5-fold CV to pick the number of trees, and per-class score multipliers tuned
    on out-of-fold predictions for macro-F1 (v1 early-stopped at a single tree)

S1 Preprocessing -> S2 Fabric CNN -> S3 Component detection -> S4 Defect YOLO
-> S5 FCCM -> S6 Severity scoring -> S7 Decision engine (XGBoost + SHAP)

Every stage returns an artefact plus a confidence that is propagated to Stage 7.
The Stage-2 fabric prediction is fed forward as context to Stages 4 and 5.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import scipy.fft as sfft
from PIL import Image

# ----------------------------------------------------------------------------------------------
# Taxonomies and domain constants (Section IV of the paper)
# ----------------------------------------------------------------------------------------------
FABRIC_CLASSES = ["Cotton", "Denim", "Silk", "Wool", "Polyester", "Linen", "Mixed Fabric", "Other"]
CATEGORIES = ["Reuse", "Upcycle", "Downcycle", "Energy Recovery", "Reject"]
XGB_CLASSES = CATEGORIES[:4]  # Reject has no ground-truth examples; it is produced by the severity/TPF gate
CATEGORY_MEANING = {
    "Reuse": "resell / redistribute as a garment (includes export-grade reuse)",
    "Upcycle": "repair or remake into a new product",
    "Downcycle": "mechanical / chemical fibre recycling",
    "Energy Recovery": "not recyclable as fibre - incinerate with energy recovery",
    "Reject": "unprocessable or contaminated - manual disposal",
}
# Wargön usage labels -> DATRACS categories
USAGE_TO_CATEGORY = {
    "reuse": "Reuse", "export": "Reuse",
    "remake": "Upcycle", "repair": "Upcycle",
    "recycle": "Downcycle", "rcycle": "Downcycle",
    "energy recovery": "Energy Recovery",
}

# Stage 3 — Textile Purity Factor weights and open-vocabulary prompts
TPF_WEIGHTS = {"metallic accessory": 0.35, "zipper": 0.30, "sequins": 0.25, "button": 0.20,
               "patch": 0.15, "embroidery": 0.10, "logo": 0.05}
COMPONENT_MAX_SHARE = {"sequins": 0.60}  # max garment share of a single component box (default 0.25)
COMPONENT_PROMPTS = {
    "metallic accessory": ["metal buckle", "metal rivet", "metal stud", "metal chain"],
    "zipper": ["zipper"],
    "sequins": ["sequins"],
    "button": ["button"],
    "patch": ["sewn-on patch"],
    "embroidery": ["embroidery"],
    "logo": ["printed logo"],
}

# Stage 4 — defect classes. v3: YOLO classes come from the merged defect dataset (your close-ups + Defect-Clothes +
# Textile Damage Identifier + TILDA-OBB); the v1/v2 close-up classes stay mapped for older weights.
YOLO_DEFECTS = {"hole": "Hole", "tear": "Tear", "stain": "Stain", "loose thread": "Line / loose thread",
                "horizontal": "Weft line (loose thread)", "vertical": "Warp line (loose thread)",
                "line": "Line / loose thread"}
DEFECT_TYPE_WEIGHT = {"Hole": 0.9, "Tear": 0.8, "Burn Mark": 1.0, "Stain": 0.6, "Discoloration": 0.6,
                      "Fraying": 0.4, "Weft line (loose thread)": 0.4, "Warp line (loose thread)": 0.4,
                      "Line / loose thread": 0.4, "Pilling": 0.2}
COND_HEADS = {"stain": "Stain", "hole": "Hole", "pilling": "Pilling"}
# on whole garments the detector (now trained on garment photos too) keeps holes, tears and stains; loose-thread boxes
# are close-up only, since stripes and seams on a whole garment look like them
GARMENT_YOLO_CLASSES = {"hole", "tear", "stain"}
GARMENT_DEFECT_MIN_CONF, GARMENT_DEFECT_MAX_AREA = 0.50, 0.30
CLOSEUP_COND_THR = 0.75  # garment-trained condition heads applied to fabric close-ups
RARE_USAGE = {"Upcycle", "Downcycle", "Energy Recovery"}  # poorly-performing classes: extra augmentation in Stage 2

# Stage 6 — severity constants
MATERIAL_SENSITIVITY = {"Silk": 1.0, "Wool": 0.8, "Cotton": 0.5, "Denim": 0.3, "Polyester": 0.4,
                        "Linen": 0.6, "Mixed Fabric": 0.5, "Other": 0.5}
SEVERITY_W = dict(area=0.30, type=0.25, count=0.15, material=0.20, position=0.10)
SEVERITY_TIERS = [(0.15, "Reuse"), (0.35, "Upcycle"), (0.60, "Downcycle"), (0.80, "Energy Recovery"),
                  (9.99, "Reject")]
ZONE_FACTOR = {"collar/neckline": 1.0, "chest/front panel": 0.9, "back panel": 0.7,
               "sleeves/legs": 0.5, "hem/cuffs": 0.4, "unknown (close-up)": 0.7}

# Stage 5 — FCCM
FCCM = dict(base_conf=0.45, base_iou=0.45, denim_conf=0.75, denim_iou=0.65, denim_gate=0.80,
            cond_thr=0.50, cond_thr_denim=0.75, seam_mm=15.0, fray_std_mm=3.0,
            wash_area=0.30, sym_dx_px=50, sym_width_ratio=0.20)

# Stage 2 input size (v1: 224, v2: 300 = EfficientNet-B3's native resolution, v3: 512 to keep wear details visible)
CNN_SIZE = 512
CONDITION_LEVELS = 5  # dataset `condition` 1 (worst) .. 5 (best)

# Stage 7
FEATURE_NAMES = [f"P({c})" for c in FABRIC_CLASSES] + [
    "TPF", "defect_count", "bbox_coverage", "severity", "fccm_flag",
    "conf_fabric", "conf_components", "conf_defects"] + [
    f"P_usage({c})" for c in XGB_CLASSES] + ["condition_pred", "p_stain", "p_hole", "p_pilling"]
TEMPERATURE = 1.3
REVIEW_THRESHOLD = 0.60

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_everything(seed=42):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------------------------
# Label parsing for the Second-Hand Fashion dataset
# ----------------------------------------------------------------------------------------------
# (alias, fibre, exact-match-only). Order matters: polyamide must win over "poly".
_FIBRE_ALIASES = [
    ("polyamid", "nylon", False), ("nylon", "nylon", False), ("pa", "nylon", True),
    ("polyester", "polyester", False), ("poly", "polyester", False), ("pes", "polyester", True),
    ("bomull", "cotton", False), ("cotton", "cotton", False), ("cott", "cotton", False), ("coton", "cotton", False),
    ("wool", "wool", False), ("ull", "wool", True), ("merino", "wool", False), ("cashmere", "wool", False),
    ("kashmir", "wool", False), ("alpaca", "wool", False), ("mohair", "wool", False), ("angora", "wool", False),
    ("silk", "silk", False), ("siden", "silk", False), ("silke", "silk", False),
    ("linen", "linen", False), ("linne", "linen", False), ("lin", "linen", True), ("flax", "linen", False),
    ("visc", "viscose", False), ("visk", "viscose", False), ("rayon", "viscose", False), ("modal", "viscose", False),
    ("lyocell", "viscose", False), ("tencel", "viscose", False),
    ("acry", "acrylic", False), ("akryl", "acrylic", False), ("nylo", "nylon", False), ("cont", "cotton", True),
    ("leather", "leather", False), ("pu", "leather", True),
    ("elast", "elastane", False), ("spandex", "elastane", False), ("lycra", "elastane", False),
]


def _fibre_of(word):
    word = word.lower()
    for alias, fibre, exact in _FIBRE_ALIASES:
        if (word == alias) if exact else word.startswith(alias):
            return fibre
    return None


def parse_material(text):
    """'58% polyester, 42% bomull' -> {'polyester': .58, 'cotton': .42} (elastane dropped)."""
    if not isinstance(text, str) or not text.strip():
        return {}
    t = text.lower().replace(",", " ").replace("/", " ")
    comp = {}
    pairs = re.findall(r"(\d+(?:\.\d+)?)\s*%\s*([a-zåäöé]+)", t) + \
        [(p, w) for w, p in re.findall(r"([a-zåäöé]+)\s*(\d+(?:\.\d+)?)\s*%", t)]
    for pct, word in pairs:
        f = _fibre_of(word)
        if f:
            comp[f] = comp.get(f, 0) + float(pct)
    if not comp:  # e.g. "cotton" without a percentage
        words = [_fibre_of(w) for w in re.findall(r"[a-zåäöé]+", t)]
        words = [w for w in words if w]
        if len(set(words)) == 1:
            comp = {words[0]: 100.0}
    comp.pop("elastane", None)
    tot = sum(comp.values())
    return {k: v / tot for k, v in comp.items()} if tot > 0 else {}


def fabric_label(material, garment_type="", trend=""):
    if str(garment_type).strip().lower() in {"jeans", "denim jacket"} or str(trend).strip().lower() == "denim":
        return "Denim"
    comp = parse_material(material)
    if not comp:
        return None
    fibre, share = max(comp.items(), key=lambda kv: kv[1])
    if share >= 0.80:
        return {"cotton": "Cotton", "polyester": "Polyester", "wool": "Wool", "silk": "Silk",
                "linen": "Linen"}.get(fibre, "Other")
    return "Mixed Fabric"


def _level3(v, mapping):
    return mapping.get(str(v).strip().lower(), -1) if v is not None else -1


STAIN_MAP = {"": 0, "none": 0, "no": 0, "minor": 1, "yes": 1, "major": 2}
HOLE_MAP = {"": 0, "none": 0, "minor": 1, "major": 2}


def pilling_level(p):
    try:
        p = int(p)
    except (TypeError, ValueError):
        return -1
    return 0 if p >= 5 else 1 if p >= 3 else 2 if p >= 1 else -1


# ----------------------------------------------------------------------------------------------
# Dataset download (Hugging Face mirror of Zenodo 13788681)
# ----------------------------------------------------------------------------------------------
HF_REPO = "wargoninnovation/clothingdatasetsecondhand"
META_COLS = ["filename", "image_type", "material", "usage", "stains", "holes", "pilling", "condition",
             "trend", "type", "pattern", "styleholes"]
_FALLBACK_NAMES = {
    "usage": ["Export", "Reuse", "Recycle", "Energy recovery", "Remake", "Repair", "export", "recycle",
              "reuse", "Rcycle"],
    "stains": ["Minor", "", "Major", "major", "minor", "none", "Yes", "No", "no"],
    "holes": ["", "Major", "Minor", "none"],
    "trend": ["", "Sports", "Denim", "90s", "80s", "Leather", "70s", "none", "denim", "sports", "No trend"],
    "pattern": ["Floral print", "Geometric print", "Striped", "Lace", "", "Other", "Logo print",
                "Animal print", "Checkered print", "Transparent", "Dots", "Glitter", "Embroidered", "Metallic",
                "Plain", "none"],
}


def _classlabel_names(pf):
    names = dict(_FALLBACK_NAMES)
    try:
        meta = json.loads(pf.schema_arrow.metadata[b"huggingface"])
        feats = meta.get("info", {}).get("features", {})
        for k, v in feats.items():
            if isinstance(v, dict) and v.get("_type") == "ClassLabel":
                names[k] = v["names"]
    except Exception:
        pass
    return names


def _decode(v, names):
    if isinstance(v, (int, np.integer)) and names is not None and 0 <= v < len(names):
        return names[v]
    return v


def load_secondhand(out_dir, max_items=None, splits=("train", "test"), seed=42, max_files=None, log=print):
    """Download the front-view images + labels; returns a DataFrame with one row per garment."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    out_dir = Path(out_dir); raw_dir = out_dir / "raw"; raw_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in HfApi().list_repo_files(HF_REPO, repo_type="dataset")
                   if f.endswith(".parquet") and any(f"/{s}-" in f for s in splits))[:max_files]
    # pass 1: metadata only (fast column projection) -> choose rows
    metas = []
    for f in files:
        p = hf_hub_download(HF_REPO, f, repo_type="dataset")
        pf = pq.ParquetFile(p); names = _classlabel_names(pf)
        tb = pf.read(columns=META_COLS).to_pandas()
        for c in tb.columns:
            if c in names:
                tb[c] = [_decode(v, names[c]) for v in tb[c]]
        tb["_file"], tb["_row"] = p, np.arange(len(tb))
        metas.append(tb)
        log(f"  metadata {Path(f).name}: {len(tb)} rows")
    meta = pd.concat(metas, ignore_index=True)
    is_front = meta["image_type"].astype(str).str.lower().eq("front") | meta["filename"].str.startswith("front_")
    meta = meta[is_front].drop_duplicates("filename").reset_index(drop=True)
    meta["category"] = meta["usage"].astype(str).str.strip().str.lower().map(USAGE_TO_CATEGORY)
    meta["fabric"] = [fabric_label(m, t, tr) for m, t, tr in zip(meta["material"], meta["type"], meta["trend"])]
    meta["stain_lvl"] = [_level3(v, STAIN_MAP) for v in meta["stains"]]
    meta["hole_lvl"] = [_level3(v, HOLE_MAP) for v in meta["holes"]]
    meta["pill_lvl"] = [pilling_level(v) for v in meta["pilling"]]
    if max_items and len(meta) > max_items:  # keep every rare-class item, sample the rest
        rare = meta["category"].isin(["Upcycle", "Energy Recovery"])
        rest = meta[~rare].sample(max(0, max_items - int(rare.sum())), random_state=seed)
        meta = pd.concat([meta[rare], rest]).reset_index(drop=True)
    # pass 2: images for the chosen rows only
    meta["path"] = [str(raw_dir / (Path(fn).stem + ".png")) for fn in meta["filename"]]
    for fpath, grp in meta.groupby("_file"):
        todo = grp[[not Path(p).exists() for p in grp["path"]]]
        if len(todo):
            imgs = pq.ParquetFile(fpath).read(columns=["image"]).column("image")
            for r, path in zip(todo["_row"], todo["path"]):
                cell = imgs[int(r)].as_py()
                Path(path).write_bytes(cell["bytes"])
        log(f"  images {Path(fpath).name}: {len(grp)} front views")
    return meta.drop(columns=["_file", "_row"])


# v2 data: full Zenodo v3 release, front views only, background removed (white), 720-1080 x 1280-1920 px, CC-BY 4.0
HF_REPO_V2 = "fnauman/fashion-second-hand-front-only-rgb"
META_COLS_V2 = ["usage", "condition", "type", "trend", "pattern", "material", "stains", "holes", "pilling", "brand"]


def _condition_level(c):
    try:
        c = int(c)
    except (TypeError, ValueError):
        return -1
    return c - 1 if 1 <= c <= CONDITION_LEVELS else -1


def load_secondhand_v2(out_dir, max_items=None, seed=42, max_files=None, log=print):
    """Download the high-resolution front views + labels; returns a DataFrame with one row per garment.
    Missing stain / hole values count as 'none', as in v1 (holes were only recorded after Nov 2022)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    out_dir = Path(out_dir); raw_dir = out_dir / "raw"; raw_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in HfApi().list_repo_files(HF_REPO_V2, repo_type="dataset")
                   if f.endswith(".parquet"))[:max_files]
    metas = []
    for f in files:
        p = hf_hub_download(HF_REPO_V2, f, repo_type="dataset")
        tb = pq.ParquetFile(p).read(columns=META_COLS_V2).to_pandas()
        tb["_file"], tb["_row"] = p, np.arange(len(tb))
        tb["item_id"] = [f"{Path(f).stem.split('-')[0]}_{Path(f).stem.split('-')[1]}_{r}" for r in tb["_row"]]
        metas.append(tb)
        log(f"  metadata {Path(f).name}: {len(tb)} rows")
    meta = pd.concat(metas, ignore_index=True)
    meta["category"] = meta["usage"].astype(str).str.strip().str.lower().map(USAGE_TO_CATEGORY)
    meta["fabric"] = [fabric_label(m, t, tr) for m, t, tr in zip(meta["material"], meta["type"], meta["trend"])]
    meta["stain_lvl"] = [_level3("" if v is None else v, STAIN_MAP) for v in meta["stains"]]
    meta["hole_lvl"] = [_level3("" if v is None else v, HOLE_MAP) for v in meta["holes"]]
    meta["pill_lvl"] = [pilling_level(v) for v in meta["pilling"]]
    meta["cond_lvl"] = [_condition_level(v) for v in meta["condition"]]
    if max_items and len(meta) > max_items:  # keep every rare-class item, sample the rest
        rare = meta["category"].isin(["Upcycle", "Energy Recovery"])
        rest = meta[~rare].sample(max(0, max_items - int(rare.sum())), random_state=seed)
        meta = pd.concat([meta[rare], rest]).reset_index(drop=True)
    meta["path"] = [str(raw_dir / f"{i}.jpg") for i in meta["item_id"]]
    for fpath, grp in meta.groupby("_file"):
        todo = grp[[not Path(p).exists() for p in grp["path"]]]
        if len(todo):
            imgs = pq.ParquetFile(fpath).read(columns=["image"]).column("image")
            for r, path in zip(todo["_row"], todo["path"]):
                Path(path).write_bytes(imgs[int(r)].as_py()["bytes"])
            del imgs
        log(f"  images {Path(fpath).name}: {len(grp)} garments")
    return meta.drop(columns=["_file", "_row"])


# ----------------------------------------------------------------------------------------------
# STAGE 1 — preprocessing
# ----------------------------------------------------------------------------------------------
_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
_GABOR = {}
_U2 = {"session": None, "failed": False}


def _fill_largest(mask):
    m = mask.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return mask.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    m = np.isin(lab, 1 + np.where(areas >= 0.1 * areas.max())[0]).astype(np.uint8) * 255
    padded = cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ff = padded.copy()
    cv2.floodFill(ff, np.zeros((ff.shape[0] + 2, ff.shape[1] + 2), np.uint8), (0, 0), 255)
    holes = cv2.bitwise_not(ff)[1:-1, 1:-1]
    return (m | holes) > 0


def _is_background_removed(img):
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    return (border.max(1) <= 8).mean() > 0.6


def _is_white_cutout(img):
    """Background already removed and filled with white (the v2 dataset's BiRefNet cut-outs)."""
    border = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    return (border.min(1) >= 245).mean() > 0.9


def _white_cutout_mask(img):
    fg = (255 - img.astype(np.int16)).max(2) > 12
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return _fill_largest(fg)  # also drops small leftovers such as the measuring tape


def _grabcut(img):
    h, w = img.shape[:2]
    rect = (int(0.05 * w), int(0.05 * h), int(0.90 * w), int(0.90 * h))
    m = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), m, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return np.ones((h, w), bool)
    return (m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)


def _u2net(img):
    if _U2["failed"]:
        return None
    try:
        from rembg import new_session, remove
        if _U2["session"] is None:
            _U2["session"] = new_session("u2net")
        a = np.array(remove(Image.fromarray(img), session=_U2["session"], only_mask=True))
        return a > 127
    except Exception as e:  # rembg missing / offline -> GrabCut only
        print(f"[stage1] U2-Net unavailable ({type(e).__name__}); using GrabCut only")
        _U2["failed"] = True
        return None


def segment(img, mode="auto", use_u2net=True):
    """Returns (mask, is_closeup, method). mode: auto | garment | closeup."""
    h, w = img.shape[:2]
    if mode == "closeup":
        return np.ones((h, w), bool), True, "close-up (full frame)"
    if _is_background_removed(img):
        m = cv2.morphologyEx((img.max(2) > 8).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return _fill_largest(m), False, "pre-segmented (black background)"
    if mode != "closeup" and _is_white_cutout(img):
        m = _white_cutout_mask(img)
        if 0.03 < m.mean() < 0.97:
            return m, False, "pre-segmented (white background)"
    gc = _grabcut(img)
    mask, method = gc, "GrabCut"
    u2 = _u2net(img) if use_u2net else None
    if u2 is not None and 0.03 < u2.mean() < 0.97:
        near_gc = cv2.dilate(gc.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        refined = u2 & near_gc
        mask, method = (refined if refined.sum() > 0.7 * u2.sum() else u2), "GrabCut + U2-Net"
    mask = _fill_largest(mask)
    if mode == "garment":
        return mask, False, method
    # auto: decide close-up vs. garment
    fg = mask.mean()
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    b = max(4, int(0.08 * min(h, w)))
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    center = lab[h // 4: 3 * h // 4, w // 4: 3 * w // 4].reshape(-1, 3)
    same_surface = np.linalg.norm(border.mean(0) - center.mean(0)) < 12
    if fg > 0.85 or fg < 0.05 or same_surface:
        return np.ones((h, w), bool), True, f"close-up (auto: fg={fg:.2f})"
    return mask, False, method


def _blur(x, sigma):
    """Gaussian blur; large sigmas are computed on a downsampled copy (same result, ~50x faster)."""
    if sigma <= 6:
        return cv2.GaussianBlur(x, (0, 0), sigma)
    f = sigma / 3.0
    h, w = x.shape
    small = cv2.resize(x, (max(1, round(w / f)), max(1, round(h / f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), 3.0), (w, h), interpolation=cv2.INTER_LINEAR)


def _msrcp(img, mask, sigmas=(15, 80, 250)):
    """Multi-Scale Retinex with chromaticity preservation (colour-constancy correction)."""
    f = img.astype(np.float32) + 1.0
    inten = f.mean(2)
    s = max(img.shape[:2]) / 512.0
    msr = np.zeros_like(inten)
    for sg in sigmas:
        msr += np.log(inten) - np.log(_blur(inten, max(1.0, sg * s)) + 1e-6)
    msr /= len(sigmas)
    vals = msr[mask] if mask.any() else msr.ravel()
    lo, hi = np.quantile(vals, [0.01, 0.99])
    int1 = np.clip((msr - lo) / (hi - lo + 1e-6), 0, 1) * 254 + 1
    amp = np.minimum(255.0 / f.max(2), int1 / inten)
    return np.clip(f * amp[..., None] - 1, 0, 255).astype(np.uint8)


_GABOR_PAD = 24


def _gabor_bank_fft(shape):
    """8 orientations x 5 scales, as frequency responses for a padded image of `shape`."""
    if shape not in _GABOR:
        bank = []
        for lam in (3, 5, 7, 10, 14):             # 5 scales (wavelength in px at 224-px resolution)
            sigma = 0.56 * lam
            k = min(int(2 * round(3 * sigma) + 1), 2 * _GABOR_PAD + 1)
            for i in range(8):                     # 8 orientations
                kern = cv2.getGaborKernel((k, k), sigma, i * np.pi / 8, lam, 0.5, 0, ktype=cv2.CV_32F)
                kern -= kern.mean(); kern /= np.abs(kern).sum() + 1e-6
                full = np.zeros(shape, np.float32)
                full[:k, :k] = kern
                full = np.roll(full, (-(k // 2), -(k // 2)), axis=(0, 1))  # centre the kernel at the origin
                bank.append(full)
        _GABOR[shape] = sfft.rfft2(np.stack(bank))
    return _GABOR[shape]


def _gabor_enhance(L, strength=0.30):
    h, w = L.shape
    s = min(1.0, 224 / max(h, w))  # texture energy is computed at the 224-px scale the bank is tuned for
    Ls = cv2.resize(L, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA).astype(np.float32)
    P = _GABOR_PAD
    hp, wp = sfft.next_fast_len(Ls.shape[0] + 2 * P, real=True), sfft.next_fast_len(Ls.shape[1] + 2 * P, real=True)
    Lp = cv2.copyMakeBorder(Ls, P, hp - Ls.shape[0] - P, P, wp - Ls.shape[1] - P, cv2.BORDER_REFLECT_101)
    resp = sfft.irfft2(sfft.rfft2(Lp)[None] * _gabor_bank_fft(Lp.shape), s=Lp.shape)
    energy = np.abs(resp).max(0)[P:P + Ls.shape[0], P:P + Ls.shape[1]]
    energy = cv2.resize(energy, (w, h), interpolation=cv2.INTER_LINEAR)
    detail = np.clip(energy / (np.percentile(energy, 99) + 1e-6), 0, 1)
    out = L.astype(np.float32) * (1 + strength * (detail - detail.mean()))
    return np.clip(out, 0, 255).astype(np.uint8)


def enhance(img, mask):
    """Retinex colour constancy -> CLAHE (clip 2.0, 8x8) -> Gabor texture enhancement."""
    r = _msrcp(img, mask)
    out = cv2.addWeighted(img, 0.5, r, 0.5, 0)
    lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    lab[..., 0] = _gabor_enhance(_CLAHE.apply(lab[..., 0]))
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    out[~mask] = 0
    return out


def letterbox(img, size, reflect):
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    interp = cv2.INTER_NEAREST if img.dtype == bool else (cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    src = img.astype(np.uint8) if img.dtype == bool else img
    r = cv2.resize(src, (nw, nh), interpolation=interp)
    top, left = (size - nh) // 2, (size - nw) // 2
    bottom, right = size - nh - top, size - nw - left
    border = cv2.BORDER_REFLECT_101 if reflect and max(top, bottom) < nh - 1 and max(left, right) < nw - 1 \
        else cv2.BORDER_CONSTANT
    out = cv2.copyMakeBorder(r, top, bottom, left, right, border, value=0)
    return out.astype(bool) if img.dtype == bool else out


def to_rgb_array(img, max_side=1024):
    from PIL import ImageOps
    if isinstance(img, (str, Path)):
        img = Image.open(img)
    if isinstance(img, Image.Image):
        img = np.array(ImageOps.exif_transpose(img).convert("RGB"))
    img = np.ascontiguousarray(img[..., :3]).astype(np.uint8)
    s = max_side / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    return img


def preprocess(img, mode="auto", use_u2net=True, sizes=(CNN_SIZE, 640)):
    """STAGE 1. Returns dict with enhanced model inputs, display image and garment masks.
    v3: also returns the un-enhanced (segmented, letterboxed) CNN input as `plain{CNN_SIZE}` for the ablation."""
    img = to_rgb_array(img)
    mask, closeup, method = segment(img, mode, use_u2net)
    if not closeup:
        ys, xs = np.where(mask)
        m = int(0.04 * max(img.shape[:2]))
        y0, y1 = max(0, ys.min() - m), min(img.shape[0], ys.max() + m + 1)
        x0, x1 = max(0, xs.min() - m), min(img.shape[1], xs.max() + m + 1)
        img, mask = img[y0:y1, x0:x1].copy(), mask[y0:y1, x0:x1]
        img[~mask] = 0
    out = {"closeup": closeup, "seg_method": method,
           "garment_px_width": int(np.ptp(np.where(mask.any(0))[0]) + 1) if mask.any() else img.shape[1]}
    for s in sizes:
        raw = letterbox(img, s, reflect=closeup)
        msk = letterbox(mask, s, reflect=closeup)
        out[f"img{s}"] = enhance(raw, msk)
        out[f"mask{s}"] = msk
        if s == CNN_SIZE:
            out[f"plain{s}"] = raw
        if s == max(sizes):
            out["display"] = raw
    return out


def _cache_one(args):
    src, dst, dst_plain = args
    cv2.setNumThreads(1)
    if not Path(dst).exists() or (dst_plain and not Path(dst_plain).exists()):
        p = preprocess(src, mode="auto", use_u2net=False, sizes=(CNN_SIZE,))
        Image.fromarray(p[f"img{CNN_SIZE}"]).save(dst, quality=95)
        if dst_plain:
            Image.fromarray(p[f"plain{CNN_SIZE}"]).save(dst_plain, quality=95)
    return dst


def cache_stage1(paths, cache_dir, workers=None, log=print, plain_dir=None):
    """Apply Stage 1 once to every training image (CNN_SIZE px, what Stage 2 sees). With `plain_dir`, the
    un-enhanced version is cached there too (same file names); returns the enhanced paths."""
    cache_dir = Path(cache_dir); cache_dir.mkdir(parents=True, exist_ok=True)
    dsts = [str(cache_dir / (Path(p).stem + ".jpg")) for p in paths]
    if plain_dir is not None:
        Path(plain_dir).mkdir(parents=True, exist_ok=True)
    plains = [str(Path(plain_dir) / Path(d).name) if plain_dir is not None else None for d in dsts]
    jobs = list(zip(paths, dsts, plains))
    t = time.time()
    workers = workers if workers is not None else max(1, (os.cpu_count() or 2))
    if workers <= 1:
        for j in jobs:
            _cache_one(j)
    else:
        with _pool(workers) as ex:
            for i, _ in enumerate(ex.map(_cache_one, jobs, chunksize=64)):
                if (i + 1) % 2000 == 0:
                    log(f"  stage-1 cached {i + 1}/{len(jobs)}")
    log(f"  stage-1 cache ready: {len(jobs)} images in {time.time() - t:.0f}s")
    return dsts


def _pre_one(args):
    path, mode = args
    cv2.setNumThreads(1)
    return preprocess(path, mode=mode, use_u2net=False)


def _pool(workers):
    """Spawned (not forked) workers: safe after CUDA / threads are initialised in the notebook process."""
    import multiprocessing as mp
    return ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"))


def preprocess_many(paths, mode="auto", workers=None, executor=None):
    jobs = [(p, mode) for p in paths]
    if executor is not None:
        return list(executor.map(_pre_one, jobs, chunksize=16))
    workers = workers if workers is not None else max(1, (os.cpu_count() or 2))
    if workers <= 1:
        return [_pre_one(j) for j in jobs]
    with _pool(workers) as ex:
        return list(ex.map(_pre_one, jobs, chunksize=16))


# ----------------------------------------------------------------------------------------------
# STAGE 2 — EfficientNet-B3 fabric classifier (+ garment-level condition heads for Stage 4)
# ----------------------------------------------------------------------------------------------
def build_fabric_net(pretrained=True):
    import timm
    import torch.nn as nn

    class FabricNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = timm.create_model("efficientnet_b3", pretrained=pretrained, num_classes=0,
                                              global_pool="")
            c = self.backbone.num_features
            self.pool, self.drop = nn.AdaptiveAvgPool2d(1), nn.Dropout(0.3)
            self.fabric = nn.Linear(c, len(FABRIC_CLASSES))
            self.cond = nn.ModuleDict({k: nn.Linear(c, 3) for k in COND_HEADS})
            self.usage = nn.Linear(c, len(XGB_CLASSES))        # v2: direct sorting-category head
            self.condition = nn.Linear(c, CONDITION_LEVELS)    # v2: overall condition 1-5

        def forward(self, x, return_fmap=False):
            f = self.backbone(x)
            p = self.drop(self.pool(f).flatten(1))
            out = {"fabric": self.fabric(p), **{k: h(p) for k, h in self.cond.items()},
                   "usage": self.usage(p), "condition": self.condition(p)}
            if return_fmap:
                out["fmap"] = f
            return out

    return FabricNet()


class FocalLoss:
    def __init__(self, gamma=2.0, alpha=0.25):
        self.gamma, self.alpha = gamma, alpha

    def __call__(self, logits, target):
        import torch.nn.functional as F
        valid = target >= 0
        if not valid.any():
            return logits.sum() * 0
        logp = F.log_softmax(logits[valid].float(), 1).gather(1, target[valid][:, None]).squeeze(1)
        return (-self.alpha * (1 - logp.exp()) ** self.gamma * logp).mean()


class StainCutPaste:
    """CutPaste + synthetic stain injection. Sets the stain target when a stain is painted."""

    def __init__(self, p_cutpaste=0.2, p_stain=0.25):
        self.p_cp, self.p_st = p_cutpaste, p_stain
        self.colors = [(92, 64, 51), (140, 110, 60), (60, 50, 45), (180, 160, 90), (120, 30, 30), (200, 200, 170)]

    def __call__(self, img, stain_lbl):
        a = np.array(img)
        h, w = a.shape[:2]
        fg = np.argwhere(a.max(2) > 8)
        if len(fg) < 50:
            return img, stain_lbl
        if random.random() < self.p_cp:
            ph, pw = random.randint(h // 12, h // 5), random.randint(w // 12, w // 5)
            sy, sx = fg[random.randrange(len(fg))]
            ty, tx = fg[random.randrange(len(fg))]
            sy, sx = min(sy, h - ph), min(sx, w - pw)
            ty, tx = min(ty, h - ph), min(tx, w - pw)
            a[ty:ty + ph, tx:tx + pw] = a[sy:sy + ph, sx:sx + pw].copy()
        if random.random() < self.p_st:
            cy, cx = fg[random.randrange(len(fg))]
            m = np.zeros((h, w), np.float32)
            cv2.ellipse(m, (int(cx), int(cy)), (random.randint(4, w // 9), random.randint(4, h // 9)),
                        random.uniform(0, 180), 0, 360, 1.0, -1)
            m = cv2.GaussianBlur(m, (0, 0), random.uniform(1.5, 4.0)) * random.uniform(0.35, 0.7)
            m *= (a.max(2) > 8)
            col = np.array(random.choice(self.colors), np.float32)
            a = (a * (1 - m[..., None]) + col * m[..., None]).astype(np.uint8)
            stain_lbl = max(stain_lbl, 1)
        return Image.fromarray(a), stain_lbl


class FabricDataset:
    """Stage-1-cached images -> (tensor, [fabric, stain, hole, pilling, usage, condition]) targets (-1 = unknown)."""

    def __init__(self, paths, labels, train):
        from torchvision import transforms as T
        self.paths, self.labels, self.train = list(paths), list(labels), train
        base = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
        self.aug = T.Compose([T.RandomHorizontalFlip(), T.RandAugment(num_ops=2, magnitude=9),
                              T.ColorJitter(0.2, 0.2, 0.1)] + base)
        self.plain = T.Compose(base)
        self.cps = StainCutPaste()
        # v3: extra geometric variation for the poorly-performing (oversampled) classes, so repeated draws of the
        # same garment do not look identical
        rare = {XGB_CLASSES.index(c) for c in RARE_USAGE}
        self.is_rare = [l["usage"] in rare for l in self.labels]
        self.rare_aug = T.Compose([T.RandomRotation(15, fill=0),
                                   T.RandomResizedCrop(CNN_SIZE, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
                                   T.RandomVerticalFlip(0.2)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import torch
        img = Image.open(self.paths[i]).convert("RGB")
        y = dict(self.labels[i])
        if self.train:
            img, y["stain"] = self.cps(img, y["stain"])
            if self.is_rare[i]:
                img = self.rare_aug(img)
            x = self.aug(img)
        else:
            x = self.plain(img)
        return x, torch.tensor([y["fabric"], y["stain"], y["hole"], y["pilling"], y["usage"], y["condition"]])


def _torch_dataset(paths, labels, train):
    return FabricDataset(paths, labels, train)


def _labels_from_df(df):
    fi = {c: i for i, c in enumerate(FABRIC_CLASSES)}
    ui = {c: i for i, c in enumerate(XGB_CLASSES)}
    usage = df["category"] if "category" in df else [None] * len(df)
    cond = df["cond_lvl"] if "cond_lvl" in df else [-1] * len(df)
    return [{"fabric": fi.get(f, -1) if isinstance(f, str) else -1, "stain": int(s), "hole": int(h),
             "pilling": int(p), "usage": ui.get(u, -1) if isinstance(u, str) else -1, "condition": int(c)}
            for f, s, h, p, u, c in zip(df["fabric"], df["stain_lvl"], df["hole_lvl"], df["pill_lvl"], usage, cond)]


USAGE_COL, CONDITION_COL = 1 + len(COND_HEADS), 2 + len(COND_HEADS)  # target columns of the new heads


def _set_trainable(model, phase):
    for p in model.parameters():
        p.requires_grad = True
    if phase in (1, 2):
        for p in model.backbone.parameters():
            p.requires_grad = False
    if phase == 2:  # paper: unfreeze blocks 6 and 7 (+ the final conv head)
        for m in [model.backbone.blocks[5], model.backbone.blocks[6], model.backbone.conv_head, model.backbone.bn2]:
            for p in m.parameters():
                p.requires_grad = True


def _freeze_bn_stats(model):
    import torch.nn as nn
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


def evaluate_fabric_net(model, loader, device):
    import torch
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
    model.eval()
    P = {k: [] for k in ["fabric"] + list(COND_HEADS) + ["usage", "condition"]}
    Y = []
    with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
        for x, y in loader:
            out = model(x.to(device))
            for k in P:
                P[k].append(out[k].float().softmax(1).cpu())
            Y.append(y)
    P = {k: torch.cat(v).numpy() for k, v in P.items()}
    Y = torch.cat(Y).numpy()
    res = {}
    v = Y[:, 0] >= 0
    if v.any():
        pred = P["fabric"][v].argmax(1)
        res["fabric_acc"] = accuracy_score(Y[v, 0], pred)
        res["fabric_macro_f1"] = f1_score(Y[v, 0], pred, average="macro",
                                         labels=sorted(set(Y[v, 0])), zero_division=0)
    for j, k in enumerate(COND_HEADS, start=1):
        v = Y[:, j] >= 0
        yb = (Y[v, j] > 0).astype(int)
        if v.any() and 0 < yb.sum() < len(yb):
            res[f"{k}_auc"] = roc_auc_score(yb, 1 - P[k][v, 0])
    v = Y[:, USAGE_COL] >= 0
    if v.any():
        pred = P["usage"][v].argmax(1)
        res["usage_bal_acc"] = balanced_accuracy_score(Y[v, USAGE_COL], pred)
        res["usage_macro_f1"] = f1_score(Y[v, USAGE_COL], pred, average="macro",
                                        labels=sorted(set(Y[v, USAGE_COL])), zero_division=0)
    v = Y[:, CONDITION_COL] >= 0
    if v.any():
        res["condition_mae"] = float(np.abs(P["condition"][v] @ np.arange(CONDITION_LEVELS) - Y[v, CONDITION_COL]).mean())
    return res, P, Y


def train_fabric_net(train_df, val_df, cache_map, out_path, phases=(3, 8, 4), batch_size=64,
                     workers=2, device=None, pretrained=True, log=print):
    """Three-phase schedule from the paper: head (1e-3) -> blocks 6-7 (1e-4, cosine) -> full (5e-5)."""
    import torch
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_fabric_net(pretrained).to(device)
    tr = _torch_dataset([cache_map[p] for p in train_df["path"]], _labels_from_df(train_df), True)
    va = _torch_dataset([cache_map[p] for p in val_df["path"]], _labels_from_df(val_df), False)
    dl = dict(batch_size=batch_size, num_workers=workers, pin_memory=device.type == "cuda",
              persistent_workers=workers > 0)
    # v3: sqrt class-balanced sampling on the usage label (each epoch still draws len(train) garments). Every class
    # is drawn in proportion to sqrt(its count), so rare garments recur ~5-15x per epoch, each time with different
    # augmentation (FabricDataset.rare_aug); the usage loss is then unweighted.
    yu_all = np.array([l["usage"] for l in tr.labels])
    cnt = np.bincount(yu_all[yu_all >= 0], minlength=len(XGB_CLASSES)).astype(float)
    w_cls = 1 / np.sqrt(np.maximum(cnt, 1))
    w = np.where(yu_all >= 0, w_cls[np.maximum(yu_all, 0)], w_cls[int(cnt.argmax())])
    sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=len(tr),
                                                     replacement=True)
    share = cnt * w_cls / (cnt * w_cls).sum()
    log("  usage sampling share per epoch: " + ", ".join(f"{c} {s:.1%} (~{s * len(tr) / max(n, 1):.1f}x each)"
                                                          for c, s, n in zip(XGB_CLASSES, share, cnt)))
    tl = torch.utils.data.DataLoader(tr, sampler=sampler, drop_last=len(tr) > batch_size, **dl)
    vl = torch.utils.data.DataLoader(va, shuffle=False, **dl)
    focal, ce = FocalLoss(2.0, 0.25), torch.nn.CrossEntropyLoss(ignore_index=-1)
    ce_usage = ce
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    history, best = [], -1.0
    for phase, (epochs, lr) in enumerate(zip(phases, (1e-3, 1e-4, 5e-5)), start=1):
        if epochs <= 0:
            continue
        _set_trainable(model, phase)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(tl))
        for ep in range(epochs):
            model.train(); _freeze_bn_stats(model)
            t, tot, n = time.time(), 0.0, 0
            for x, y in tl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    out = model(x)
                    loss = focal(out["fabric"], y[:, 0]) * 4.0  # focal loss is ~4x smaller than CE at alpha=.25
                    for j, k in enumerate(COND_HEADS, start=1):
                        if (y[:, j] >= 0).any():
                            loss = loss + 0.5 * ce(out[k].float(), y[:, j])
                    if (y[:, USAGE_COL] >= 0).any():
                        loss = loss + ce_usage(out["usage"].float(), y[:, USAGE_COL])
                    if (y[:, CONDITION_COL] >= 0).any():
                        loss = loss + 0.5 * ce(out["condition"].float(), y[:, CONDITION_COL])
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
                tot += loss.item() * len(x); n += len(x)
            metrics, _, _ = evaluate_fabric_net(model, vl, device)
            score = metrics.get("fabric_macro_f1", 0) + metrics.get("usage_macro_f1", 0) + 0.25 * np.mean(
                [metrics.get(f"{k}_auc", 0.5) for k in COND_HEADS])
            history.append({"phase": phase, "epoch": len(history) + 1, "loss": tot / max(n, 1), **metrics})
            flag = ""
            if score > best:
                best = score; torch.save(model.state_dict(), out_path); flag = "  * saved"
            log(f"  [phase {phase}] ep {ep + 1}/{epochs} loss={tot / max(n, 1):.4f} "
                + " ".join(f"{k}={v:.3f}" for k, v in metrics.items()) + f" ({time.time() - t:.0f}s){flag}")
    model.load_state_dict(torch.load(out_path, map_location=device))
    return model, pd.DataFrame(history)


# ----------------------------------------------------------------------------------------------
# STAGE 4 (training) — YOLOv8 defect detector on the annotated close-up dataset
# ----------------------------------------------------------------------------------------------
_IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def _enhance_file(p):
    cv2.setNumThreads(1)
    a = to_rgb_array(p, max_side=640)
    a = enhance(a, np.ones(a.shape[:2], bool))
    Image.fromarray(a).save(p, quality=95)
    return p


def prepare_defect_dataset(zip_path, out_dir, workers=None, log=print):
    """Unzip the YOLO dataset and apply the same Stage-1 enhancement the pipeline uses at inference
    (v3: in parallel, all image types; the merged dataset has ~3.7k images)."""
    import shutil
    import zipfile
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(out_dir)
    paths = [str(p) for p in (out_dir / "images").rglob("*") if p.suffix.lower() in _IMG_EXT]
    t = time.time()
    workers = workers if workers is not None else max(1, (os.cpu_count() or 2))
    if workers <= 1:
        for p in paths:
            _enhance_file(p)
    else:
        with _pool(workers) as ex:
            list(ex.map(_enhance_file, paths, chunksize=32))
    y = (out_dir / "data.yaml").read_text().replace("path: .", f"path: {out_dir.as_posix()}")
    (out_dir / "data.yaml").write_text(y)
    log(f"  defect dataset ready: {len(paths)} images (stage-1 enhanced, {time.time() - t:.0f}s) -> {out_dir}")
    return out_dir / "data.yaml"


def _per_source_yamls(data_yaml):
    """One data yaml per source prefix (own_, dc_, td_, tl_) whose test split lists only that source's images."""
    data_yaml = Path(data_yaml)
    root = data_yaml.parent
    text = data_yaml.read_text()
    out = {}
    imgs = sorted(p for p in (root / "images" / "test").glob("*") if p.suffix.lower() in _IMG_EXT)
    for src in sorted({p.name.split("_")[0] for p in imgs if "_" in p.name}):
        lst = root / f"test_{src}.txt"
        lst.write_text("".join(f"{p.as_posix()}\n" for p in imgs if p.name.startswith(src + "_")))
        y = root / f"data_test_{src}.yaml"
        y.write_text("\n".join(f"test: {lst.as_posix()}" if l.startswith("test:") else l for l in text.splitlines()))
        out[src] = y
    return out


def _box_metrics(m):
    return {"mAP50": float(m.box.map50), "mAP50-95": float(m.box.map), "precision": float(m.box.mp),
            "recall": float(m.box.mr),
            "per_class_mAP50": {m.names[i]: float(v) for i, v in zip(m.box.ap_class_index, m.box.ap50)}}


def train_defect_yolo(data_yaml, out_dir, weights="yolov8s.pt", epochs=80, batch=16, device=None, log=print):
    """v3 defaults: YOLOv8-s (v2: -m) on the merged dataset; also reports test metrics per source."""
    from ultralytics import YOLO
    import torch
    device = device if device is not None else (0 if torch.cuda.is_available() else "cpu")
    model = YOLO(weights)
    model.train(data=str(data_yaml), imgsz=640, epochs=epochs, batch=batch, patience=max(20, epochs // 4),
                project=str(out_dir), name="defects", exist_ok=True, device=device, workers=4, seed=42,
                fliplr=0.5, flipud=0.5, degrees=10, scale=0.5, mosaic=1.0, close_mosaic=10, verbose=False,
                plots=True)
    best = Path(out_dir) / "defects" / "weights" / "best.pt"
    res = {}
    for split in ("val", "test"):
        m = YOLO(str(best)).val(data=str(data_yaml), split=split, imgsz=640, device=device, verbose=False,
                                plots=False, project=str(out_dir), name=f"eval_{split}", exist_ok=True)
        res[split] = _box_metrics(m)
    for src, y in _per_source_yamls(data_yaml).items():
        m = YOLO(str(best)).val(data=str(y), split="test", imgsz=640, device=device, verbose=False, plots=False,
                                project=str(out_dir), name=f"eval_test_{src}", exist_ok=True)
        res[f"test:{src}"] = _box_metrics(m)
    log(f"  defect YOLO -> {best}\n  " + json.dumps(res, indent=1))
    return best, res


# ----------------------------------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------------------------------
def _bgr(rgb):
    """Ultralytics treats numpy inputs as BGR (OpenCV order)."""
    return np.ascontiguousarray(rgb[..., ::-1])


def _box_mask(shape, boxes):
    m = np.zeros(shape, bool)
    for b in boxes:
        x0, y0, x1, y1 = [int(round(v)) for v in b]
        m[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    return m


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def zone_of(box, mask, closeup):
    if closeup or not mask.any():
        return "unknown (close-up)"
    ys, xs = np.where(mask)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    u = ((box[0] + box[2]) / 2 - x0) / max(1, x1 - x0)
    v = ((box[1] + box[3]) / 2 - y0) / max(1, y1 - y0)
    if v > 0.88:
        return "hem/cuffs"
    if u < 0.22 or u > 0.78:
        return "sleeves/legs"
    if v < 0.18:
        return "collar/neckline"
    return "chest/front panel"


# ----------------------------------------------------------------------------------------------
# Stage 7 helpers
# ----------------------------------------------------------------------------------------------
def _temper(p, T=TEMPERATURE):
    logits = np.log(np.clip(p, 1e-9, 1)) / T
    p = np.exp(logits - logits.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def _tune_multipliers(P, y, passes=3):
    """Per-class score multipliers (class 0 fixed at 1) maximising macro-F1 of argmax(P * m), coordinate ascent."""
    from sklearn.metrics import f1_score
    K = P.shape[1]
    labels = list(range(K))
    m = np.ones(K)
    grid = np.exp(np.linspace(-1.5, 3.0, 31))  # 0.22x .. 20x
    f1 = lambda mm: f1_score(y, (P * mm).argmax(1), average="macro", labels=labels, zero_division=0)
    best = f1(m)
    for _ in range(passes):
        for k in range(1, K):
            for g in grid:
                cand = m.copy(); cand[k] = g
                s = f1(cand)
                if s > best + 1e-6:
                    best, m = s, cand
    return m


# ----------------------------------------------------------------------------------------------
# The full pipeline
# ----------------------------------------------------------------------------------------------
class DATRACS:
    def __init__(self, fabric_ckpt, defect_weights=None, world_weights="yolov8s-worldv2.pt", xgb_path=None,
                 device=None, use_components=True, use_u2net=True, enhance_cnn=True):
        import torch
        self.torch = torch
        self.cnn_key = f"img{CNN_SIZE}" if enhance_cnn else f"plain{CNN_SIZE}"  # v3: Stage-1 enhancement ablation
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.ul_device = (self.device.index or 0) if self.device.type == "cuda" else "cpu"  # for Ultralytics
        self.fabric = build_fabric_net(pretrained=False).to(self.device).eval()
        self.fabric.load_state_dict(torch.load(fabric_ckpt, map_location=self.device))
        self.use_u2net = use_u2net
        from ultralytics import YOLO
        self.defect = YOLO(str(defect_weights)) if defect_weights else None
        self.world, self.world_names = None, []
        if use_components:
            self.world = YOLO(world_weights)
            self.world_names = [(comp, p) for comp, ps in COMPONENT_PROMPTS.items() for p in ps]
            self.world.set_classes([p for _, p in self.world_names])
        self.xgb, self.xgb_classes, self.class_mult = None, None, None
        if xgb_path:
            self.load_decision_engine(xgb_path)

    # ---------------- Stage 2
    def stage2(self, pres):
        torch = self.torch
        x = torch.stack([torch.from_numpy(p[self.cnn_key]).permute(2, 0, 1).float() / 255 for p in pres])
        mean = torch.tensor(IMAGENET_MEAN)[:, None, None]; std = torch.tensor(IMAGENET_STD)[:, None, None]
        x = ((x - mean) / std).to(self.device)
        with torch.no_grad(), torch.autocast(self.device.type, enabled=self.device.type == "cuda"):
            out = self.fabric(x, return_fmap=True)
        fmap = out["fmap"].float()
        res = []
        for i in range(len(pres)):
            probs = out["fabric"][i].float().softmax(0).cpu().numpy()
            cond = {}
            for k in COND_HEADS:
                pk = out[k][i].float().softmax(0).cpu().numpy()
                cls = 1 + int(pk[1:].argmax())
                w = self.fabric.cond[k].weight.detach().float()
                cam = torch.einsum("c,chw->hw", w[cls] - w[0], fmap[i]).cpu().numpy()
                cond[k] = {"p_defect": float(1 - pk[0]), "level": ["none", "minor", "major"][int(pk.argmax())],
                           "cam": cam}
            usage = out["usage"][i].float().softmax(0).cpu().numpy()
            pc = out["condition"][i].float().softmax(0).cpu().numpy()
            res.append({"probs": probs, "cond": cond, "usage": usage,
                        "condition": float(pc @ np.arange(1, CONDITION_LEVELS + 1))})  # expected score 1-5
        return res

    # ---------------- Stage 3
    def stage3(self, pres):
        out = []
        if self.world is None:
            return [{"tpf": 1.0, "components": [], "coverage": {}, "conf": 1.0} for _ in pres]
        preds = self.world.predict([_bgr(p["img640"]) for p in pres], imgsz=640, conf=0.15, iou=0.5,
                                   verbose=False, device=self.ul_device)
        for p, r in zip(pres, preds):
            mask = p["mask640"]; area = max(1, mask.sum())
            comps = []
            for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int),
                               r.boxes.conf.cpu().numpy()):
                comp, prompt = self.world_names[c]
                # a trim component cannot be the garment itself: open-vocabulary boxes that swallow most of
                # the garment (e.g. a whole close-up labelled "embroidery") are discarded
                share = (_box_mask(mask.shape, [b]) & mask).sum() / area
                if share > COMPONENT_MAX_SHARE.get(comp, 0.25):
                    continue
                comps.append({"type": comp, "prompt": prompt, "box": b.tolist(), "conf": float(s)})
            cov = {}
            for comp in TPF_WEIGHTS:
                bx = [c["box"] for c in comps if c["type"] == comp]
                if bx:
                    cov[comp] = float((_box_mask(mask.shape, bx) & mask).sum() / area)
            tpf = float(np.clip(1 - sum(TPF_WEIGHTS[k] * v for k, v in cov.items()), 0, 1))
            conf = float(np.mean([c["conf"] for c in comps])) if comps else 1.0
            out.append({"tpf": tpf, "components": comps, "coverage": cov, "conf": conf})
        return out

    # ---------------- Stage 4 (+ Stage-5 Strategy A thresholds chosen from Stage-2 context)
    def stage4(self, pres, s2):
        ctx = []
        for r in s2:
            p_denim = float(r["probs"][FABRIC_CLASSES.index("Denim")])
            strat_a = FABRIC_CLASSES[int(r["probs"].argmax())] == "Denim" and p_denim > FCCM["denim_gate"]
            ctx.append({"strategy_a": strat_a, "p_denim": p_denim,
                        "conf": FCCM["denim_conf"] if strat_a else FCCM["base_conf"],
                        "iou": FCCM["denim_iou"] if strat_a else FCCM["base_iou"],
                        "cond_thr": FCCM["cond_thr_denim"] if strat_a else FCCM["cond_thr"]})
        raw = [[] for _ in pres]
        if self.defect is not None:
            dev = self.ul_device
            for key in {(c["conf"], c["iou"]) for c in ctx}:  # group by threshold setting
                idx = [i for i, c in enumerate(ctx) if (c["conf"], c["iou"]) == key]
                preds = self.defect.predict([_bgr(pres[i]["img640"]) for i in idx], imgsz=640, conf=key[0], iou=key[1],
                                            max_det=30, verbose=False, device=dev)
                for i, r in zip(idx, preds):
                    garment_area = max(1, pres[i]["mask640"].sum())
                    for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int),
                                       r.boxes.conf.cpu().numpy()):
                        name = r.names[c]
                        if not pres[i]["closeup"]:
                            # domain routing (v3): the merged training set has whole-garment photos, so holes,
                            # tears and stains are kept on garments when confident and not implausibly large;
                            # loose-thread boxes stay close-up only (stripes and seams look like them)
                            share = (b[2] - b[0]) * (b[3] - b[1]) / garment_area
                            if name not in GARMENT_YOLO_CLASSES or s < max(key[0], GARMENT_DEFECT_MIN_CONF) \
                                    or share > GARMENT_DEFECT_MAX_AREA:
                                continue
                        raw[i].append({"type": YOLO_DEFECTS.get(name, name), "box": b.tolist(),
                                       "conf": float(s), "source": "YOLOv8 (merged defect model)"})
        # garment-level evidence from the Stage-2 condition heads, localised with CAM — v3: only as a fallback for
        # defect types the detector did not find on this image (v2's CAM regions inflated the damaged area)
        for i, (p, r) in enumerate(zip(pres, s2)):
            mask = p["mask640"]
            # the heads were trained on whole garments; on close-ups they are out of domain, so they need
            # stronger evidence and a tighter CAM region (the YOLO model covers holes there)
            closeup = p["closeup"]
            found = {d["type"] for d in raw[i]}
            for k, name in COND_HEADS.items():
                c = r["cond"][k]
                thr = max(ctx[i]["cond_thr"], CLOSEUP_COND_THR) if closeup else ctx[i]["cond_thr"]
                if c["p_defect"] < thr or (closeup and k == "hole") or name in found:
                    continue
                cam = cv2.resize(c["cam"], (640, 640), interpolation=cv2.INTER_CUBIC)
                cam[~mask] = cam.min()
                frac = 0.8 if closeup else 0.6
                region = (cam >= cam.min() + frac * (cam.max() - cam.min())) & mask
                n, lab, stats, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8), 8)
                if n <= 1:
                    continue
                j = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
                x, y, w, h = stats[j, :4]
                box = [float(x), float(y), float(x + w), float(y + h)]
                if any(d["type"] == name and _iou(d["box"], box) > 0.3 for d in raw[i]):
                    continue
                raw[i].append({"type": name if k != "stain" else "Stain", "box": box, "conf": c["p_defect"],
                               "source": f"Stage-2 condition head ({c['level']}), CAM-localised",
                               "region": lab == j})
        return raw, ctx

    # ---------------- Stage 5 — FCCM Strategy D rule overrides
    def stage5(self, pres, s2, s4, ctx):
        out = []
        for p, r, dets, c in zip(pres, s2, s4, ctx):
            kept, supp, rules = list(dets), [], []
            fabric = FABRIC_CLASSES[int(r["probs"].argmax())]
            if fabric == "Denim" or c["p_denim"] >= 0.5:
                mask, img = p["mask640"], p["img640"]
                width_mm = 150.0 if p["closeup"] else 500.0  # assumed physical width of the frame / garment
                gw = np.where(mask.any(0))[0]
                px_per_mm = (np.ptp(gw) + 1 if len(gw) else 640) / width_mm
                dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
                gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                # (i) seam-margin tears with uniform fraying width
                for d in list(kept):
                    if d["type"] not in ("Hole", "Tear") or p["closeup"]:
                        continue
                    x0, y0, x1, y1 = [int(v) for v in d["box"]]
                    if dist[y0:y1 + 1, x0:x1 + 1].size == 0:
                        continue
                    near_seam = dist[y0:y1 + 1, x0:x1 + 1].min() / px_per_mm <= FCCM["seam_mm"]
                    patch = gray[y0:y1 + 1, x0:x1 + 1]
                    if not near_seam or patch.size < 16:
                        continue
                    _, th = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    anomaly = th > 0 if (th > 0).mean() < 0.5 else th == 0
                    axis = 0 if (x1 - x0) >= (y1 - y0) else 1
                    widths = anomaly.sum(axis=axis)
                    widths = widths[widths > 0]
                    if len(widths) > 3 and widths.std() / px_per_mm < FCCM["fray_std_mm"]:
                        kept.remove(d); supp.append({**d, "rule": "D(i) seam-margin distressing"})
                        rules.append("D(i): tear within 15 mm of a seam with uniform fraying -> fashion distressing")
                # (ii) large, smoothly-graded discolouration -> intentional wash
                for d in list(kept):
                    if d["type"] not in ("Stain", "Discoloration") or "region" not in d:
                        continue
                    frac = (d["region"] & mask).sum() / max(1, mask.sum())
                    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
                    grad = np.hypot(cv2.Sobel(lab[..., 0], cv2.CV_32F, 1, 0), cv2.Sobel(lab[..., 0], cv2.CV_32F, 0, 1))
                    edge = cv2.morphologyEx(d["region"].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 0
                    smooth = grad[edge & mask].mean() < 40 if (edge & mask).any() else True
                    if frac > FCCM["wash_area"] and smooth:
                        kept.remove(d); supp.append({**d, "rule": "D(ii) wash treatment"})
                        rules.append(f"D(ii): discolouration covers {frac:.0%} with smooth transitions -> wash treatment")
                # (iii) bilateral symmetric rip pairs -> fashion cuts
                holes = [d for d in kept if d["type"] in ("Hole", "Tear")]
                if mask.any():
                    axis_x = (np.where(mask.any(0))[0].min() + np.where(mask.any(0))[0].max()) / 2
                    done = set()
                    for a in range(len(holes)):
                        for b in range(a + 1, len(holes)):
                            A, B = holes[a]["box"], holes[b]["box"]
                            ca, cb = (A[0] + A[2]) / 2, (B[0] + B[2]) / 2
                            wa, wb = A[2] - A[0], B[2] - B[0]
                            mirrored = abs((ca - axis_x) + (cb - axis_x)) < FCCM["sym_dx_px"] and (ca - axis_x) * (cb - axis_x) < 0
                            if mirrored and abs(wa - wb) / max(wa, wb) <= FCCM["sym_width_ratio"]:
                                done |= {a, b}
                    for k in sorted(done, reverse=True):
                        d = holes[k]
                        if d in kept:
                            kept.remove(d); supp.append({**d, "rule": "D(iii) symmetric fashion cut"})
                    if done:
                        rules.append(f"D(iii): {len(done)} rips in bilateral symmetric pairs -> fashion cuts")
            flag = int(c["strategy_a"] or bool(supp))
            out.append({"kept": kept, "suppressed": supp, "rules": rules, "flag": flag,
                        "strategy_a": c["strategy_a"], "thresholds": c})
        return out

    # ---------------- Stage 6
    @staticmethod
    def stage6(pre, s2, s5):
        mask, dets = pre["mask640"], s5["kept"]
        n = len(dets)
        mu = float(sum(p * MATERIAL_SENSITIVITY[c] for c, p in zip(FABRIC_CLASSES, s2["probs"])))
        for d in dets:
            d["zone"] = zone_of(d["box"], mask, pre["closeup"])
        if n == 0:
            terms = dict(area=0.0, type=0.0, count=0.0, material=mu, position=0.0)
            return {"S": 0.0, "terms": terms, "coverage": 0.0, "tier": "Reuse", "n": 0, "mu": mu}
        union = np.zeros(mask.shape, bool)
        for d in dets:
            union |= d["region"] if "region" in d else _box_mask(mask.shape, [d["box"]])
        cov = float((union & mask).sum() / max(1, mask.sum()))
        terms = dict(area=cov,
                     type=max(DEFECT_TYPE_WEIGHT.get(d["type"], 0.5) for d in dets),
                     count=min(1.0, math.log(1 + n) / math.log(11)),
                     material=mu,
                     position=max(ZONE_FACTOR[d["zone"]] for d in dets))
        S = float(np.clip(sum(SEVERITY_W[k] * v for k, v in terms.items()), 0, 1))
        tier = next(name for thr, name in SEVERITY_TIERS if S < thr)
        return {"S": S, "terms": terms, "coverage": cov, "tier": tier, "n": n, "mu": mu}

    # ---------------- Stages 1-6 -> 16-d feature vectors
    def features(self, pres):
        s2 = self.stage2(pres)
        s3 = self.stage3(pres)
        s4, ctx = self.stage4(pres, s2)
        s5 = self.stage5(pres, s2, s4, ctx)
        s6 = [self.stage6(p, a, b) for p, a, b in zip(pres, s2, s5)]
        X = []
        for a, b, c, d in zip(s2, s3, s5, s6):
            X.append(list(a["probs"]) + [b["tpf"], d["n"], d["coverage"], d["S"], c["flag"],
                                         float(a["probs"].max()), b["conf"],
                                         float(np.mean([k["conf"] for k in c["kept"]])) if c["kept"] else 1.0]
                     + list(a["usage"]) + [a["condition"]] + [a["cond"][k]["p_defect"] for k in COND_HEADS])
        return np.array(X, np.float32), dict(s2=s2, s3=s3, s5=s5, s6=s6)

    def features_for_paths(self, paths, batch=32, workers=None, log=print):
        X = []
        t = time.time()
        workers = workers if workers is not None else max(1, (os.cpu_count() or 2))
        ex = _pool(workers) if workers > 1 else None
        try:
            for i in range(0, len(paths), batch * 8):
                pres = preprocess_many(paths[i:i + batch * 8], mode="auto", workers=1, executor=ex)
                for j in range(0, len(pres), batch):
                    X.append(self.features(pres[j:j + batch])[0])
                if (i // (batch * 8)) % 4 == 0 or i + batch * 8 >= len(paths):
                    log(f"  features {min(i + batch * 8, len(paths))}/{len(paths)} ({time.time() - t:.0f}s)")
        finally:
            if ex is not None:
                ex.shutdown()
        return np.concatenate(X)

    # ---------------- Stage 7
    def fit_decision_engine(self, X, y_cat, seed=42, folds=5, log=print):
        """XGBoost with sqrt class weights; the tree count comes from k-fold early stopping (with a floor), and
        per-class score multipliers are tuned on the out-of-fold predictions for macro-F1. Returns OOF scores."""
        import xgboost as xgb
        from sklearn.model_selection import StratifiedKFold
        present = [c for c in XGB_CLASSES if c in set(y_cat)]
        y = np.array([present.index(c) for c in y_cat])
        K = len(present)
        cnt = np.bincount(y, minlength=K)
        w = np.sqrt(len(y) / (K * np.maximum(cnt, 1)))[y]
        params = dict(learning_rate=0.05, max_depth=4, subsample=0.9, colsample_bytree=0.8, min_child_weight=2,
                      reg_lambda=1.0, objective="multi:softprob", eval_metric="mlogloss", random_state=seed, n_jobs=-1)
        skf = StratifiedKFold(int(min(folds, max(2, cnt.min()))), shuffle=True, random_state=seed)
        oof, best = np.zeros((len(y), K)), []
        for tr, va in skf.split(X, y):
            m = xgb.XGBClassifier(n_estimators=1500, early_stopping_rounds=100, **params)
            m.fit(X[tr], y[tr], sample_weight=w[tr], eval_set=[(X[va], y[va])], sample_weight_eval_set=[w[va]],
                  verbose=False)
            oof[va] = m.predict_proba(X[va]); best.append(m.best_iteration + 1)
        n_trees = int(np.clip(np.median(best), 50, 1500))
        self.xgb = xgb.XGBClassifier(n_estimators=n_trees, **params)
        self.xgb.fit(X, y, sample_weight=w, verbose=False)
        self.xgb_classes = present
        oof = _temper(oof)
        self.class_mult = _tune_multipliers(oof, y)
        log(f"  XGBoost: {n_trees} trees (fold best {best}), classes={present}, counts={cnt.tolist()}, "
            f"score multipliers={np.round(self.class_mult, 2).tolist()}")
        return oof * self.class_mult / (oof * self.class_mult).sum(1, keepdims=True)

    def save_decision_engine(self, path):
        self.xgb.save_model(str(path))
        Path(str(path) + ".classes.json").write_text(json.dumps(
            {"classes": self.xgb_classes, "mult": np.asarray(self.class_mult).tolist()}))

    def load_decision_engine(self, path):
        import xgboost as xgb
        self.xgb = xgb.XGBClassifier(); self.xgb.load_model(str(path))
        meta = json.loads(Path(str(path) + ".classes.json").read_text())
        if isinstance(meta, list):  # v1 format
            meta = {"classes": meta, "mult": [1.0] * len(meta)}
        self.xgb_classes, self.class_mult = meta["classes"], np.array(meta["mult"])

    def decide(self, X):
        """Temperature-scaled XGBoost probabilities x tuned class multipliers + severity/TPF reject gate
        -> 5 category scores."""
        X = np.atleast_2d(X)
        p = _temper(self.xgb.predict_proba(X)) * self.class_mult
        p /= p.sum(1, keepdims=True)
        full = np.zeros((len(X), len(CATEGORIES)))
        for j, c in enumerate(self.xgb_classes):
            full[:, CATEGORIES.index(c)] = p[:, j]
        S, tpf = X[:, FEATURE_NAMES.index("severity")], X[:, FEATURE_NAMES.index("TPF")]
        sig = lambda z: 1 / (1 + np.exp(-z))
        reject = np.maximum(sig((S - 0.80) / 0.03), sig((0.50 - tpf) / 0.05))
        full[:, :4] *= (1 - reject)[:, None]
        full[:, 4] = reject
        return full

    def shap_values(self, x, cls):
        import xgboost as xgb
        contrib = self.xgb.get_booster().predict(xgb.DMatrix(np.atleast_2d(x), feature_names=None),
                                                 pred_contribs=True)
        contrib = np.asarray(contrib)
        if contrib.ndim == 3:
            contrib = contrib[0, self.xgb_classes.index(cls)] if cls in self.xgb_classes else contrib[0, 0]
        else:
            contrib = contrib[0]
        return dict(zip(FEATURE_NAMES, contrib[:-1].tolist()))

    # ---------------- End-to-end single image
    def analyze(self, image, mode="auto"):
        t0 = time.time()
        pre = preprocess(image, mode=mode, use_u2net=self.use_u2net)
        X, st = self.features([pre])
        s2, s3, s5, s6 = st["s2"][0], st["s3"][0], st["s5"][0], st["s6"][0]
        scores = self.decide(X)[0]
        order = np.argsort(-scores)
        cat = CATEGORIES[order[0]]
        shap = self.shap_values(X[0], cat if cat in (self.xgb_classes or []) else
                                CATEGORIES[[i for i in order if CATEGORIES[i] in self.xgb_classes][0]])
        review = scores.max() < REVIEW_THRESHOLD
        res = {
            "category": cat, "scores": {c: float(s) for c, s in zip(CATEGORIES, scores)},
            "review": bool(review), "fabric": {c: float(p) for c, p in zip(FABRIC_CLASSES, s2["probs"])},
            "stage1": {"closeup": pre["closeup"], "segmentation": pre["seg_method"]},
            "stage3": s3, "stage5": s5, "stage6": s6, "features": dict(zip(FEATURE_NAMES, X[0].tolist())),
            "shap": shap, "latency_s": time.time() - t0,
            "condition_heads": {k: {kk: vv for kk, vv in v.items() if kk != "cam"} for k, v in s2["cond"].items()},
            "usage_head": {c: float(p) for c, p in zip(XGB_CLASSES, s2["usage"])},
            "condition_pred": s2["condition"],
        }
        res["reasoning"] = explain(res)
        res["annotated"] = draw(pre, s3, s5)
        return res


# ----------------------------------------------------------------------------------------------
# Preflight: run every stage once on synthetic data so environment problems surface in minutes
# ----------------------------------------------------------------------------------------------
def preflight(work_dir, log=print):
    import shutil
    import torch
    t0 = time.time()
    d = Path(work_dir) / "_preflight"
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    paths = []
    for i in range(8):  # synthetic "garments" on black / white cut-out backgrounds + fabric close-ups
        img = np.full((400, 240, 3), 255 if i % 4 == 2 else 0, np.uint8)
        if i % 2 == 0:
            cv2.rectangle(img, (40, 60), (200, 340), tuple(int(v) for v in rng.integers(40, 220, 3)), -1)
            cv2.circle(img, (120, 200), 8, (0, 0, 0), -1)
        else:
            img[:] = rng.integers(60, 200, img.shape, dtype=np.uint8)
        p = d / f"img{i}.jpg"; Image.fromarray(img).save(p, quality=95); paths.append(str(p))
    assert segment(to_rgb_array(paths[2]))[2] == "pre-segmented (white background)"
    df = pd.DataFrame({"path": paths, "fabric": ["Cotton", "Denim", None, "Silk"] * 2,
                       "stain_lvl": [0, 1, 2, -1] * 2, "hole_lvl": [0, 2, 1, 0] * 2, "pill_lvl": [1, 0, -1, 2] * 2,
                       "category": ["Reuse", "Downcycle", None, "Upcycle"] * 2, "cond_lvl": [4, 0, 2, -1] * 2})
    cache = dict(zip(paths, cache_stage1(paths, d / "cache", workers=2, log=lambda *_: None, plain_dir=d / "plain")))
    assert all((d / "plain" / Path(v).name).exists() for v in cache.values())
    log("  stage 1 (black + white cut-outs, enhanced + plain cache) + spawn worker pool: ok")
    _, hist = train_fabric_net(df, df, cache, d / "fabric.pt", phases=(1, 1, 1), batch_size=4, workers=2,
                               log=lambda *_: None)
    log(f"  stage 2 training loop ({'GPU + AMP' if torch.cuda.is_available() else 'CPU'}): ok")
    pipe = DATRACS(d / "fabric.pt", "yolov8m.pt")  # COCO weights stand in for the defect model here
    log("  stage 3 YOLO-World + CLIP text prompts: ok")
    X = pipe.features_for_paths(paths, batch=4, workers=2, log=lambda *_: None)
    assert X.shape == (8, len(FEATURE_NAMES)), X.shape
    log("  stages 2-6 feature extraction: ok")
    pipe.fit_decision_engine(np.tile(X, (6, 1)) + rng.normal(0, 0.01, (48, X.shape[1])),
                             (["Reuse", "Downcycle", "Upcycle", "Energy Recovery"] * 12), log=lambda *_: None)
    pipe.save_decision_engine(d / "xgb.json"); pipe.load_decision_engine(d / "xgb.json")
    for p, mode in [(paths[0], "auto"), (paths[1], "closeup"), (paths[2], "garment")]:
        r = pipe.analyze(Image.open(p), mode=mode)
        assert abs(sum(r["scores"].values()) - 1) < 1e-4 and r["reasoning"] and r["annotated"] is not None
        shap_figure(r)
    pipe.cnn_key = f"plain{CNN_SIZE}"  # the no-enhancement Stage-2 variant
    assert abs(sum(pipe.analyze(Image.open(paths[0]))["scores"].values()) - 1) < 1e-4
    log("  stage 7 XGBoost + SHAP + analyze() (enhanced + plain Stage-2 input): ok")
    del pipe
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    shutil.rmtree(d, ignore_errors=True)
    log(f"PREFLIGHT PASSED in {time.time() - t0:.0f}s")


# ----------------------------------------------------------------------------------------------
# Explanations and visualisation
# ----------------------------------------------------------------------------------------------
def explain(r):
    sc, cat = r["scores"], r["category"]
    fab = sorted(r["fabric"].items(), key=lambda kv: -kv[1])
    s3, s5, s6 = r["stage3"], r["stage5"], r["stage6"]
    L = [f"### Decision: **{cat}** — {CATEGORY_MEANING[cat]}",
         f"Score {sc[cat]:.2f}. " + ("⚠️ **Below the 0.60 confidence threshold, so it goes to human review** "
                                    "(the explanation below is pre-generated for the operator)."
                                    if r["review"] else "Confidence is above 0.60, so it is sorted automatically."), ""]
    L.append(f"**Stage 1 — Preprocessing.** "
             f"{'Treated as a fabric close-up' if r['stage1']['closeup'] else 'Garment segmented'} "
             f"({r['stage1']['segmentation']}); Retinex colour constancy, CLAHE (2.0, 8×8) and "
             f"8×5 Gabor texture enhancement applied.")
    L.append(f"**Stage 2 — Fabric.** {fab[0][0]} ({fab[0][1]:.2f}); runner-up {fab[1][0]} ({fab[1][1]:.2f}).")
    if "usage_head" in r:
        uh = max(r["usage_head"], key=r["usage_head"].get)
        L.append(f"**Stage 2 — Garment condition.** Predicted condition **{r['condition_pred']:.1f} / 5**; "
                 f"the image-level sorting head leans to {uh} ({r['usage_head'][uh]:.2f}).")
    if s3["components"]:
        comp = ", ".join(f"{k} {v:.1%}" for k, v in sorted(s3["coverage"].items(), key=lambda kv: -kv[1]))
        L.append(f"**Stage 3 — Non-textile components.** {len(s3['components'])} detected (coverage: {comp}) "
                 f"→ Textile Purity Factor **{s3['tpf']:.2f}**.")
    else:
        L.append("**Stage 3 — Non-textile components.** None detected → TPF **1.00**.")
    if s5["kept"]:
        top = sorted(s5["kept"], key=lambda d: -d["conf"])
        items = "; ".join(f"{d['type']} ({d['conf']:.2f}, {d.get('zone', '?')})" for d in top[:6])
        more = f"; … and {len(top) - 6} more" if len(top) > 6 else ""
        L.append(f"**Stage 4 — Defects.** {len(s5['kept'])} kept: {items}{more}.")
    else:
        L.append("**Stage 4 — Defects.** No defects above threshold.")
    th = s5["thresholds"]
    fccm = (f"Denim context active (P(denim)={th['p_denim']:.2f}) → Strategy A raised detection confidence to "
            f"{th['conf']:.2f} and NMS IoU to {th['iou']:.2f}." if s5["strategy_a"]
            else f"Denim context not active (P(denim)={th['p_denim']:.2f}); standard thresholds "
                 f"(conf {th['conf']:.2f}, IoU {th['iou']:.2f}).")
    if s5["rules"]:
        fccm += " Strategy D: " + " ".join(s5["rules"])
    L.append(f"**Stage 5 — FCCM.** {fccm}")
    t = s6["terms"]
    if s6["n"]:
        L.append(f"**Stage 6 — Severity.** S = 0.30·area({t['area']:.3f}) + 0.25·type({t['type']:.2f}) + "
                 f"0.15·log-count({t['count']:.2f}) + 0.20·material({t['material']:.2f}) + "
                 f"0.10·position({t['position']:.2f}) = **{s6['S']:.3f}** → severity tier **{s6['tier']}**. "
                 f"Recycling confidence (1−S)×TPF = {(1 - s6['S']) * s3['tpf']:.2f}.")
    else:
        L.append(f"**Stage 6 — Severity.** No defects, so S = **0.000** → severity tier **Reuse**. "
                 f"Recycling confidence (1−S)×TPF = {s3['tpf']:.2f}.")
    top = sorted(r["shap"].items(), key=lambda kv: -abs(kv[1]))[:4]
    drivers = ", ".join(f"{k}={r['features'][k]:.2f} ({'+' if v >= 0 else '−'}{abs(v):.2f})" for k, v in top)
    L.append(f"**Stage 7 — Decision engine.** XGBoost (T = {TEMPERATURE}); strongest SHAP drivers: {drivers}.")
    if cat == "Reject":
        L.append("Reject comes from the safety gate (severity ≥ 0.80 or TPF < 0.50), not from the XGBoost classes.")
    elif s6["tier"] != cat:
        L.append(f"The severity tier alone suggests **{s6['tier']}**; the decision engine chose **{cat}**, "
                 f"weighing fabric type, purity and garment-level condition learnt from expert sorting labels.")
    runner = sorted(sc.items(), key=lambda kv: -kv[1])[1]
    L.append(f"Runner-up: {runner[0]} ({runner[1]:.2f}).")
    return "\n\n".join(L)


def draw(pre, s3, s5):
    img = pre["display"].copy()
    cnts, _ = cv2.findContours(pre["mask640"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not pre["closeup"]:
        cv2.drawContours(img, cnts, -1, (60, 200, 60), 2)

    def box(b, col, text, dashed=False):
        x0, y0, x1, y1 = [int(v) for v in b]
        if dashed:
            for x in range(x0, x1, 10):
                cv2.line(img, (x, y0), (min(x + 5, x1), y0), col, 2); cv2.line(img, (x, y1), (min(x + 5, x1), y1), col, 2)
            for y in range(y0, y1, 10):
                cv2.line(img, (x0, y), (x0, min(y + 5, y1)), col, 2); cv2.line(img, (x1, y), (x1, min(y + 5, y1)), col, 2)
        else:
            cv2.rectangle(img, (x0, y0), (x1, y1), col, 2)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(img, (x0, max(0, y0 - th - 6)), (x0 + tw + 4, max(th + 6, y0)), col, -1)
        cv2.putText(img, text, (x0 + 2, max(th + 2, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    for c in s3["components"]:
        box(c["box"], (40, 110, 230), f"{c['type']} {c['conf']:.2f}")
    for d in s5["kept"]:
        box(d["box"], (220, 40, 40), f"{d['type']} {d['conf']:.2f}")
    for d in s5["suppressed"]:
        box(d["box"], (150, 150, 150), f"suppressed: {d['type']}", dashed=True)
    return Image.fromarray(img)


def shap_figure(res, top=8):
    from matplotlib.figure import Figure  # standalone figure: does not touch the notebook's pyplot backend
    items = sorted(res["shap"].items(), key=lambda kv: abs(kv[1]))[-top:]
    fig = Figure(figsize=(6, 3.4))
    ax = fig.subplots()
    ax.barh([f"{k} = {res['features'][k]:.2f}" for k, _ in items], [v for _, v in items],
            color=["#c0392b" if v > 0 else "#2e86c1" for _, v in items])
    ax.axvline(0, color="#444", lw=0.8)
    ax.set_title(f"SHAP contributions toward '{res['category']}'", fontsize=10)
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    return fig


# ==============================================================================================
# STAGE 2 v4 — two-view (garment + brand-label close-up) fabric / condition network
# ==============================================================================================
FIBRE_CLASSES = ["Cotton", "Denim", "Silk", "Wool", "Polyester", "Linen", "Other"]  # soft-target classes (no Mixed)
FIBRE_TO_FABRIC = [FABRIC_CLASSES.index(c) for c in FIBRE_CLASSES]
MIXED_IDX = FABRIC_CLASSES.index("Mixed Fabric")
MIXED_THR = 0.80
_FIBRE_MAP = {"cotton": "Cotton", "polyester": "Polyester", "wool": "Wool", "silk": "Silk", "linen": "Linen"}
V4_COND = ["stain", "hole", "pilling"]          # 3-level heads (none / minor / major)
V4_FULL_MAX = 1920                              # long side cap of the "full" (native bbox crop) garment view
BRAND_CACHE_SIDE = 1024
BRAND_CROP = 512
BRANCH_DROPOUT = 0.30


def is_denim(garment_type="", trend=""):
    return str(garment_type).strip().lower() in {"jeans", "denim jacket"} or str(trend).strip().lower() == "denim"


def soft_fabric_target(material, garment_type="", trend=""):
    """Composition -> soft target over FIBRE_CLASSES (sums to 1), or None when nothing can be parsed.
    Fibres are mapped as `fabric_label` maps them (viscose / nylon / acrylic / leather -> Other); denim -> Denim 1.0."""
    t = np.zeros(len(FIBRE_CLASSES), np.float32)
    if is_denim(garment_type, trend):
        t[FIBRE_CLASSES.index("Denim")] = 1.0
        return t
    comp = parse_material(material)
    if not comp:
        return None
    for fibre, share in comp.items():
        t[FIBRE_CLASSES.index(_FIBRE_MAP.get(fibre, "Other"))] += share
    return t / t.sum()


def fibre_probs_to_fabric(p, thr=MIXED_THR):
    """(N, 7) fibre probabilities -> (N,) indices into FABRIC_CLASSES: Mixed when no fibre reaches `thr`."""
    p = np.asarray(p)
    out = np.array(FIBRE_TO_FABRIC)[p.argmax(1)]
    out[p.max(1) < thr] = MIXED_IDX
    return out


def stain_level_v4(v):
    """stains: Yes/No (before Nov 2022) or None/Minor/Major (after). Yes -> minor (1)."""
    return _level3(v, STAIN_MAP) if v is not None and str(v).strip() != "" else -1


def hole_level_v4(v):
    return _level3(v, HOLE_MAP) if v is not None and str(v).strip() != "" else -1


def condition_level_v4(v):
    try:
        c = int(float(v))
    except (TypeError, ValueError):
        return -1
    return c - 1 if 1 <= c <= 5 else -1


# ---- preprocessing (garment view) ------------------------------------------------------------
def garment_crop(img, u2_mask, margin=0.04, max_side=V4_FULL_MAX):
    """U2-Net mask -> largest component(s) with holes filled -> bbox crop (+4% margin), background set to black,
    long side capped at `max_side`. Returns (crop, mask_fraction); crop is None when the mask looks unusable."""
    mask = _fill_largest(u2_mask)
    frac = float(mask.mean())
    if not 0.02 < frac < 0.98:
        return None, frac
    ys, xs = np.where(mask)
    m = int(margin * max(img.shape[:2]))
    y0, y1 = max(0, ys.min() - m), min(img.shape[0], ys.max() + m + 1)
    x0, x1 = max(0, xs.min() - m), min(img.shape[1], xs.max() + m + 1)
    crop, cm = img[y0:y1, x0:x1].copy(), mask[y0:y1, x0:x1]
    crop[~cm] = 0
    return resize_long(crop, max_side), frac


def resize_long(img, side):
    s = side / max(img.shape[:2])
    if s >= 1:
        return img
    return cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)


def blank_text_regions(img, boxes, pad=4, ring=6):
    """Fill each text box (x0, y0, x1, y1) with the median colour of a ring of pixels just outside it."""
    out = img.copy()
    h, w = img.shape[:2]
    for x0, y0, x1, y1 in boxes:
        x0, y0 = max(0, int(x0) - pad), max(0, int(y0) - pad)
        x1, y1 = min(w, int(x1) + pad), min(h, int(y1) + pad)
        if x1 <= x0 or y1 <= y0:
            continue
        X0, Y0, X1, Y1 = max(0, x0 - ring), max(0, y0 - ring), min(w, x1 + ring), min(h, y1 + ring)
        region = img[Y0:Y1, X0:X1].reshape(-1, 3)
        inner = np.zeros((Y1 - Y0, X1 - X0), bool)
        inner[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = True
        ringpx = region[~inner.reshape(-1)]
        col = np.median(ringpx if len(ringpx) else region, 0)
        out[y0:y1, x0:x1] = col.astype(np.uint8)
    return out


# ---- dataset ---------------------------------------------------------------------------------
class TwoViewDataset:
    """rows: list of dicts with garment, brand ('' if none), soft (7 floats or None), hard (FABRIC index or -1),
    stain, hole, pilling, condition (-1 = unknown). The garment file is used as cached (letterboxed square for
    512 / 1024, native crop for "full").
    brand_mode: 'train' (random 512 crop), 'five' (centre + 4 corners), 'none' (brand view never used)."""

    def __init__(self, rows, train, brand_mode):
        from torchvision import transforms as T
        self.rows, self.train, self.brand_mode = rows, train, brand_mode
        self.norm = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
        self.g_aug = T.Compose([T.RandomHorizontalFlip(), T.RandAugment(num_ops=2, magnitude=9),
                                T.ColorJitter(0.2, 0.2, 0.1)])
        self.b_aug = T.Compose([T.RandomCrop(BRAND_CROP, pad_if_needed=True), T.RandomHorizontalFlip(),
                                T.RandAugment(num_ops=2, magnitude=9), T.ColorJitter(0.2, 0.2, 0.05)])
        self.five = T.FiveCrop(BRAND_CROP)
        self.cps = StainCutPaste()

    def __len__(self):
        return len(self.rows)

    @staticmethod
    def _pad_min(img):
        w, h = img.size
        if w >= BRAND_CROP and h >= BRAND_CROP:
            return img
        canvas = Image.new("RGB", (max(w, BRAND_CROP), max(h, BRAND_CROP)))
        canvas.paste(img, ((canvas.width - w) // 2, (canvas.height - h) // 2))
        return canvas

    def __getitem__(self, i):
        import torch
        r = self.rows[i]
        g = Image.open(r["garment"]).convert("RGB")
        stain = r["stain"]
        if self.train:
            g, stain = self.cps(g, stain)
            g = self.g_aug(g)
        gx = self.norm(g)
        has_b = bool(r["brand"]) and self.brand_mode != "none"
        if has_b:
            b = self._pad_min(Image.open(r["brand"]).convert("RGB"))
            if self.brand_mode == "train":
                bx = self.norm(self.b_aug(b))
            else:
                bx = torch.stack([self.norm(c) for c in self.five(b)])
        else:
            shape = (3, BRAND_CROP, BRAND_CROP) if self.brand_mode == "train" else (5, 3, BRAND_CROP, BRAND_CROP)
            bx = torch.zeros(shape)
        soft = r["soft"]
        return {"g": gx, "b": bx, "has_b": torch.tensor(float(has_b)),
                "soft": torch.as_tensor(np.asarray(soft if soft is not None else np.zeros(len(FIBRE_CLASSES)),
                                                   np.float32)),
                "soft_ok": torch.tensor(soft is not None),
                "y": torch.tensor([r["hard"], stain, r["hole"], r["pilling"], r["condition"]])}


def collate_two_view(batch):
    """Stacks samples; variable-size garment views (native resolution) are padded to the batch maximum (multiple of
    32) with normalised black, the value the letterbox borders and the removed background have."""
    import torch
    gs = [b["g"] for b in batch]
    H = -(-max(g.shape[1] for g in gs) // 32) * 32
    W = -(-max(g.shape[2] for g in gs) // 32) * 32
    fill = torch.tensor([-m / s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)]).view(1, 3, 1, 1)
    G = fill.expand(len(gs), 3, H, W).clone()
    for k, g in enumerate(gs):
        h, w = g.shape[1:]
        t, l = (H - h) // 2, (W - w) // 2
        G[k, :, t:t + h, l:l + w] = g
    out = {"g": G}
    for key in ("b", "has_b", "soft", "soft_ok", "y"):
        out[key] = torch.stack([b[key] for b in batch])
    return out


# ---- model -----------------------------------------------------------------------------------
def build_fabric_net_v4(pretrained=True, grad_ckpt=False):
    import timm
    import torch
    import torch.nn as nn

    class FabricNetV4(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = timm.create_model("efficientnet_b3", pretrained=pretrained, num_classes=0)
            if grad_ckpt:
                self.backbone.set_grad_checkpointing(True)
            c = self.c = self.backbone.num_features
            self.drop = nn.Dropout(0.3)
            self.fabric = nn.Linear(2 * c + 1, len(FIBRE_CLASSES))
            self.cond = nn.ModuleDict({k: nn.Linear(c, 3) for k in V4_COND})
            self.condition = nn.Linear(c, CONDITION_LEVELS)

        def brand_features(self, b, has_b):
            """b: (B, 3, H, W); backbone only runs on rows with has_b > 0, zeros elsewhere."""
            fb = torch.zeros(b.shape[0], self.c, device=b.device, dtype=torch.float32)
            idx = torch.nonzero(has_b > 0).flatten()
            if len(idx):
                fb[idx] = self.backbone(b[idx]).float()
            return fb

        def fabric_logits(self, fg, fb, has_b):
            return self.fabric(self.drop(torch.cat([fg, fb * has_b[:, None], has_b[:, None]], 1)))

        def forward(self, g, b, has_b):
            fg = self.backbone(g).float()
            heads = {k: h(self.drop(fg)) for k, h in self.cond.items()}
            heads["condition"] = self.condition(self.drop(fg))
            if b.dim() == 5:  # (B, 5, 3, H, W): average fabric probabilities over the five crops
                B, K = b.shape[:2]
                hb = has_b.repeat_interleave(K)
                fb = self.brand_features(b.flatten(0, 1), hb)
                lg = self.fabric_logits(fg.repeat_interleave(K, 0), fb, hb)
                heads["fabric_prob"] = lg.float().softmax(1).view(B, K, -1).mean(1)
            else:
                heads["fabric"] = self.fabric_logits(fg, self.brand_features(b, has_b), has_b)
            return heads

    return FabricNetV4()


def set_trainable_v4(model, phase):
    """v3 schedule: 1 = heads only, 2 = + blocks 6-7 and the conv head, 3 = everything."""
    for p in model.parameters():
        p.requires_grad = True
    if phase in (1, 2):
        for p in model.backbone.parameters():
            p.requires_grad = False
    if phase == 2:
        for m in [model.backbone.blocks[5], model.backbone.blocks[6], model.backbone.conv_head, model.backbone.bn2]:
            for p in m.parameters():
                p.requires_grad = True


def bn_eval_v4(model, all_bn=True):
    """Keeps BatchNorm on its running statistics. v4 uses all_bn=True for every run: the shared backbone sees garment
    photos and label close-ups in separate passes, and train-mode BatchNorm would normalise each with its own batch
    statistics while the running statistics mix both. It also makes gradient accumulation exact."""
    import torch.nn as nn
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d) and (all_bn or not any(p.requires_grad for p in m.parameters())):
            m.eval()


def soft_ce(logits, target, ok, class_w):
    """Class-weighted soft-target cross-entropy: mean over rows with a target of -sum_c w_c t_c log p_c."""
    import torch
    if not ok.any():
        return logits.sum() * 0
    logp = torch.log_softmax(logits[ok].float(), 1)
    return -(target[ok] * class_w[None] * logp).sum(1).mean()


# ---- evaluation ------------------------------------------------------------------------------
def predict_v4(model, loader, device, log=None):
    """Returns dict: fabric_prob (N,7), stain/hole/pilling (N,3), condition (N,5), y (N,5), has_b (N,)."""
    import torch
    model.eval()
    P = {k: [] for k in ["fabric_prob"] + V4_COND + ["condition"]}
    Y, HB = [], []
    t = time.time()
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for i, bt in enumerate(loader):
            out = model(bt["g"].to(device, non_blocking=True), bt["b"].to(device, non_blocking=True),
                        bt["has_b"].to(device))
            fp = out["fabric_prob"] if "fabric_prob" in out else out["fabric"].float().softmax(1)
            P["fabric_prob"].append(fp.float().cpu())
            for k in V4_COND + ["condition"]:
                P[k].append(out[k].float().softmax(1).cpu())
            Y.append(bt["y"]); HB.append(bt["has_b"])
            if log and (i + 1) % 200 == 0:
                log(f"    predict {i + 1}/{len(loader)} batches ({time.time() - t:.0f}s)")
    res = {k: torch.cat(v).numpy() for k, v in P.items()}
    res["y"] = torch.cat(Y).numpy(); res["has_b"] = torch.cat(HB).numpy()
    return res


def metrics_v4(pred, thr=MIXED_THR, mask=None):
    """Fabric metrics against the v3 hard labels (8 classes; Mixed when no fibre >= thr), condition AUCs / MAE."""
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score
    Y = pred["y"]
    sel = np.ones(len(Y), bool) if mask is None else np.asarray(mask, bool)
    res, extra = {}, {}
    v = (Y[:, 0] >= 0) & sel
    if v.any():
        yp = fibre_probs_to_fabric(pred["fabric_prob"][v], thr)
        yt = Y[v, 0]
        labels = sorted(set(yt.tolist()))
        res["n_fabric"] = int(v.sum())
        res["fabric_acc"] = float(accuracy_score(yt, yp))
        res["fabric_macro_f1"] = float(f1_score(yt, yp, average="macro", labels=labels, zero_division=0))
        rep = classification_report(yt, yp, labels=list(range(len(FABRIC_CLASSES))), target_names=FABRIC_CLASSES,
                                    output_dict=True, zero_division=0)
        res["fabric_f1_per_class"] = {c: round(float(rep[c]["f1-score"]), 4) for c in FABRIC_CLASSES}
        extra["report"] = rep
        extra["confusion"] = confusion_matrix(yt, yp, labels=list(range(len(FABRIC_CLASSES))))
    for j, k in enumerate(V4_COND, start=1):
        v = (Y[:, j] >= 0) & sel
        yb = (Y[v, j] > 0).astype(int)
        if v.any() and 0 < yb.sum() < len(yb):
            res[f"{k}_auc"] = float(roc_auc_score(yb, 1 - pred[k][v, 0]))
            res[f"{k}_n_pos"] = int(yb.sum())
    v = (Y[:, 4] >= 0) & sel
    if v.any():
        ev = pred["condition"][v] @ np.arange(CONDITION_LEVELS)
        res["condition_mae"] = float(np.abs(ev - Y[v, 4]).mean())
        res["condition_acc"] = float((pred["condition"][v].argmax(1) == Y[v, 4]).mean())
    return res, extra


def save_eval_outputs(out_dir, tag, res, extra):
    """Per-class report + confusion matrix (CSV + PNG)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if "report" not in extra:
        return
    pd.DataFrame(extra["report"]).T.to_csv(out_dir / f"{tag}_report.csv")
    cm = extra["confusion"]
    pd.DataFrame(cm, index=FABRIC_CLASSES, columns=FABRIC_CLASSES).to_csv(out_dir / f"{tag}_confusion.csv")
    fig, ax = plt.subplots(figsize=(7, 6))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(FABRIC_CLASSES))); ax.set_xticklabels(FABRIC_CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(FABRIC_CLASSES))); ax.set_yticklabels(FABRIC_CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true (v3 hard label)")
    ax.set_title(f"{tag}: acc {res.get('fabric_acc', 0):.3f}, macro-F1 {res.get('fabric_macro_f1', 0):.3f}")
    fig.tight_layout(); fig.savefig(out_dir / f"{tag}_confusion.png", dpi=110); plt.close(fig)

"""Builds DATRACS_pipeline_v3.ipynb (Kaggle) from src/datracs_v3.py + the cells below.

v1 (build_notebook.py, Colab) and v2 (build_notebook_v2.py) are left untouched.
Usage: python scripts/build_notebook_v3.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = (ROOT / "src" / "datracs_v3.py").read_text(encoding="utf-8")

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


BUILD = ("v3.0 (512 px Stage 2, rare-class sampling, merged defect data, enhancement ablation; OOM fallback)"
         " - built 2026-10-30")

md(rf"""
# DATRACS v3 — 7-stage textile waste sorting pipeline (end-to-end, Kaggle)

> **Notebook version: {BUILD}**

**To run on Kaggle:** in the notebook's right-hand panel (*Session options*) set **Accelerator → GPU T4 ×2** and
**Internet → On** (needs a phone-verified account). For a long run use **Save Version → Save & Run All (Commit)**:
it runs in the background, so the browser can be closed.

**Defect dataset (new in v3):** upload `data/defects_v2_yolo.zip` (195 MB: your close-ups + Defect-Clothes + Textile
Damage Identifier + TILDA-OBB, built by `scripts/prepare_defects_v2.py`) as a private Kaggle dataset and attach it
with *Add Input → Your Datasets*. Either the zip or its extracted folder works. The v2 defect dataset is not needed.

**Storage:** trained models and metrics go to `/kaggle/working/DATRACS_v3` (saved with the notebook version);
downloaded images and caches go to `/kaggle/temp` (not saved, re-created when needed).
**Resuming:** add a previous version's output as an input (*Add Input → Notebook Output*); the config cell copies
it into the working folder, and every finished step is skipped.

| Stage | What runs here | Trained on |
|---|---|---|
| S1 Preprocessing | GrabCut + U2-Net background removal, Retinex (MSRCP) + CLAHE, 8×5 Gabor bank, 224/640 letterbox | – |
| S2 Fabric CNN | EfficientNet-B3 at 512 px, 3-phase schedule, Focal Loss (γ=2, α=0.25), RandAugment + CutPaste/stain injection, usage + condition heads, sqrt class-balanced sampling with extra augmentation for Upcycle / Downcycle / Energy Recovery; trained on enhanced and on plain inputs, the better one is kept | Second-Hand Fashion (Zenodo 13788681, full 31.6k high-res release) material / usage / condition labels |
| S3 Components | YOLO-World (open-vocabulary) → Textile Purity Factor | zero-shot |
| S4 Defects | YOLOv8-s on 3,655 merged defect images (hole / tear / stain / loose thread) + CAM-localised condition heads as fallback | your close-ups, Defect-Clothes, Textile Damage Identifier, TILDA-OBB (all CC BY 4.0) |
| S5 FCCM | Strategy A denim thresholds + Strategy D rule overrides | rules |
| S6 Severity | S = 0.30·A + 0.25·τ + 0.15·log(1+N) + 0.20·μ + 0.10·ρ | formula |
| S7 Decision | XGBoost on the 24-d feature vector (5-fold CV, sqrt class weights, macro-F1-tuned class multipliers), T = 1.3, SHAP, human-review below 0.60 | dataset `usage` labels |

**What changed from v2** (v1 and v2 notebooks and their outputs are kept unchanged): Stage 2 at 512 px (v2: 300);
rare sorting classes oversampled with extra augmentation; Stage 2 trained twice (with / without the Stage-1
enhancement) to measure what the enhancement does; Stage 4 trained on the merged defect dataset and allowed to report
holes, tears and stains on whole garments; new evaluation: Reuse vs. not-Reuse, auto-sort coverage vs. accuracy,
defect scores per source.

Expected runtime on a T4: about 5–6 h (two 512-px Stage-2 trainings ≈ 2.5 h, YOLO ≈ 1 h, features ≈ 1 h).
Set `TRAIN_PLAIN_VARIANT = False` to skip the ablation (saves ≈ 1.3 h). Fits one 12-h Kaggle session.
Every training step is skipped when its output already exists, so re-running after a disconnect resumes where it stopped.
""")


code(rf"""
# ---- configuration ----
print("DATRACS notebook version: {BUILD}")
""" + r"""
from pathlib import Path
import glob, os, shutil

SMOKE = False            # True = tiny run to check that everything executes (~10 min)
PAPER_SCHEDULE = False   # True = paper's 20/30/10 epochs for Stage 2 (slow); False = 3/8/4
TRAIN_PLAIN_VARIANT = True   # also train Stage 2 on un-enhanced inputs (Stage-1 enhancement ablation, ~1.3 h)
MAX_ITEMS = 1500 if SMOKE else None   # None = every garment (~31.6k)
RUN = Path("/kaggle/working")
WORK = RUN / "DATRACS_v3"                      # models + metrics: saved with the notebook version
DATA = (Path("/kaggle/temp") if Path("/kaggle/temp").exists() else Path("/tmp")) / "DATRACS_v3"  # images + caches
DATA.mkdir(parents=True, exist_ok=True)

# resume: copy a previous version's saved output (attached via Add Input -> Notebook Output) into the working folder
prev = [Path(p) for p in glob.glob("/kaggle/input/**/DATRACS_v3", recursive=True)]
if prev and not WORK.exists():
    shutil.copytree(prev[0], WORK); print("resumed from", prev[0])
WORK.mkdir(parents=True, exist_ok=True)

PHASES = (20, 30, 10) if PAPER_SCHEDULE else ((1, 1, 1) if SMOKE else (3, 8, 4))
YOLO_EPOCHS = 3 if SMOKE else 80

# merged defect dataset: the attached Kaggle dataset holds either defects_v2_yolo.zip or its extracted folder (Kaggle
# may unzip uploads; recognised by its manifest.csv); an extracted folder is re-zipped for Stage 4 preparation
cands = [p for pat in [str(DATA / "defects_v2_yolo.zip"), "/kaggle/input/**/defects_v2_yolo.zip"]
         for p in glob.glob(pat, recursive=True)]
if not cands:
    roots = [Path(y).parent for y in glob.glob("/kaggle/input/**/data.yaml", recursive=True)
             if (Path(y).parent / "images").is_dir() and (Path(y).parent / "manifest.csv").exists()]
    if roots:  # re-zipped on temp disk, so the 186 MB copy is not saved as notebook output
        cands = [shutil.make_archive(str(DATA / "defects_v2_yolo"), "zip", roots[0])]
assert cands, ("merged defect dataset not found: upload data/defects_v2_yolo.zip as a Kaggle dataset and attach it "
               "(Add Input -> Your Datasets)")
DEFECT_ZIP = Path(cands[0])
print("defect dataset:", DEFECT_ZIP, "| work dir:", WORK, "| data dir:", DATA, "| schedule:", PHASES,
      "| yolo epochs:", YOLO_EPOCHS)
""")

code(r"""
!pip install -q timm ultralytics xgboost gradio "git+https://github.com/ultralytics/CLIP.git"
# rembg (U2-Net) without its opencv-headless dependency, which would clash with the preinstalled OpenCV
!pip install -q --no-deps rembg && pip install -q pymatting pooch onnxruntime
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
""")

md("## The pipeline module\nAll seven stages live in `datracs_v3.py` (written to the runtime by the next cell).")
code("%%writefile /kaggle/working/datracs_v3.py\n" + MODULE)

code(r"""
import sys, json, time, importlib
sys.path.insert(0, "/kaggle/working")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
import datracs_v3 as D
importlib.reload(D)
D.seed_everything(42)
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
""")

md("## Preflight (~2–3 min)\nRuns every stage once on synthetic images, so an environment problem stops the notebook here instead of 40 minutes in.")
code(r"""
import shutil, importlib.util
missing = [m for m in ["timm", "ultralytics", "xgboost", "gradio", "clip", "rembg", "onnxruntime", "pyarrow", "huggingface_hub"]
           if importlib.util.find_spec(m) is None]
assert not missing, f"missing packages {missing}: re-run the install cell"
assert torch.cuda.is_available() or SMOKE, "No GPU: Session options -> Accelerator -> GPU T4 x2"
free_gb = shutil.disk_usage(DATA).free / 1e9
assert free_gb > 12, f"only {free_gb:.0f} GB free disk; need ~12 GB"
from huggingface_hub import HfApi
try:
    files = HfApi().list_repo_files(D.HF_REPO_V2, repo_type="dataset")
except Exception as e:
    raise RuntimeError("Hugging Face not reachable: Session options -> Internet -> On") from e
assert any(f.endswith(".parquet") for f in files), "dataset not reachable"
print(f"packages ok | GPU ok | {free_gb:.0f} GB free | dataset reachable")
D.preflight(WORK)
""")

md("## Data — Clothing Dataset for Second-Hand Fashion (full release, front views, ~2.7 GB)")
code(r"""
META = DATA / "meta.pkl"  # holds image paths under DATA, so it lives (and is rebuilt) with the images
if META.exists():
    df = pd.read_pickle(META)
else:
    t = time.time()
    df = D.load_secondhand_v2(DATA / "secondhand", max_items=MAX_ITEMS, max_files=2 if SMOKE else None)
    df.to_pickle(META); print(f"downloaded in {time.time()-t:.0f}s")
print(len(df), "garments")
print(df["category"].value_counts(dropna=False).to_string())
fig, ax = plt.subplots(1, 4, figsize=(20, 3.2))
df["category"].fillna("(no label)").value_counts().plot.bar(ax=ax[0], title="Sorting label (usage -> DATRACS)")
df["fabric"].fillna("(unparsed)").value_counts().plot.bar(ax=ax[1], title="Fabric label (from material text)")
pd.DataFrame({k: df[c].map({-1: "unknown", 0: "none", 1: "minor", 2: "major"}).value_counts()
              for k, c in [("stain", "stain_lvl"), ("hole", "hole_lvl"), ("pilling", "pill_lvl")]}).T.plot.bar(
    ax=ax[2], stacked=True, title="Condition labels")
pd.crosstab(df["condition"], df["category"]).plot.bar(ax=ax[3], stacked=True, logy=True, title="Condition (1-5) by sorting label")
for a in ax: a.tick_params(axis="x", rotation=35)
plt.tight_layout(); plt.show()
""")

code(r"""
# Item-level split: A = CNN training (60%), B = decision-engine training (25%), C = held-out test (15%)
from sklearn.model_selection import train_test_split
def strata(s):  # classes with < 4 members can't be stratified; pool them
    vc = s.value_counts(); return s.where(s.map(vc) >= 4, "rare")
lab = df["category"].fillna("NA")
idx_a, idx_bc = train_test_split(df.index, test_size=0.40, random_state=42, stratify=strata(lab))
bc = df.loc[idx_bc]; bc = bc[bc["category"].notna()]
idx_b, idx_c = train_test_split(bc.index, test_size=0.375, random_state=42, stratify=strata(bc["category"]))
A, B, C = df.loc[idx_a], df.loc[idx_b], df.loc[idx_c]
A_tr, A_val = train_test_split(A, test_size=0.10, random_state=42)
print(f"A (CNN) {len(A_tr)} train / {len(A_val)} val | B (XGBoost) {len(B)} | C (test) {len(C)}")
print(pd.DataFrame({"B": B.category.value_counts(), "C": C.category.value_counts()}))
""")

md("## Stage 1 — preprocessing")
code(r"""
# Stage 1 once per training image, cached in two versions: enhanced (Retinex+CLAHE+Gabor) and plain (segmented only).
# The full cache is only needed while a Stage-2 model still has to be trained.
HIST = {"enhanced": WORK / "fabric_history.csv", "plain": WORK / "fabric_history_plain.csv"}
need_cache = not HIST["enhanced"].exists() or (TRAIN_PLAIN_VARIANT and not HIST["plain"].exists())
to_cache = A["path"].tolist() if need_cache else A.sample(6, random_state=1)["path"].tolist()
cache_paths = D.cache_stage1(to_cache, DATA / f"cache{D.CNN_SIZE}", plain_dir=DATA / f"cache{D.CNN_SIZE}_plain")
cache_map = dict(zip(to_cache, cache_paths))
plain_map = {k: str(DATA / f"cache{D.CNN_SIZE}_plain" / Path(v).name) for k, v in cache_map.items()}
# raw / plain / enhanced
ex = A.sample(6, random_state=1)["path"].tolist()
fig, ax = plt.subplots(3, 6, figsize=(16, 8.4))
for i, p in enumerate(ex):
    ax[0, i].imshow(plt.imread(p)); ax[0, i].set_title("raw photo", fontsize=9)
    ax[1, i].imshow(plt.imread(plain_map[p])); ax[1, i].set_title(f"S1 plain ({D.CNN_SIZE} px)", fontsize=9)
    ax[2, i].imshow(plt.imread(cache_map[p])); ax[2, i].set_title("S1 enhanced: Retinex+CLAHE+Gabor", fontsize=9)
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.show()
""")

md("""## Stage 2 — EfficientNet-B3 at 512 px (+ stain/hole/pilling, usage and condition heads)
Trained twice on the same split: on **enhanced** Stage-1 images and on **plain** ones (ablation). The variant with the
better validation score (fabric macro-F1 + usage macro-F1 + ¼·mean stain/hole/pilling AUC) is used by the pipeline.""")
code(r"""
CKPT = {"enhanced": WORK / "fabric_effb3.pt", "plain": WORK / "fabric_effb3_plain.pt"}
variants = ["enhanced"] + (["plain"] if TRAIN_PLAIN_VARIANT else [])
for v in variants:
    if not HIST[v].exists():  # written only after training finishes
        print(f"--- training Stage 2 on {v} inputs")
        cmap = cache_map if v == "enhanced" else plain_map
        for bs in (16, 8):  # 512 px has not run on a T4 before: fall back to batch 8 instead of crashing on OOM
            try:
                _, h = D.train_fabric_net(A_tr, A_val, cmap, CKPT[v], phases=PHASES, batch_size=bs, workers=4)
                break
            except torch.cuda.OutOfMemoryError:
                print(f"    CUDA out of memory at batch {bs}" + (" -> retrying with batch 8" if bs == 16 else ""))
                torch.cuda.empty_cache()
                if bs == 8:
                    raise
        print(f"    trained with batch {bs}; peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB"
              if torch.cuda.is_available() else "")
        h.to_csv(HIST[v], index=False)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
hists = {v: pd.read_csv(HIST[v]) for v in variants}

def val_score(h):
    auc = h[[f"{k}_auc" for k in D.COND_HEADS if f"{k}_auc" in h]].mean(1)
    return h.get("fabric_macro_f1", 0) + h.get("usage_macro_f1", 0) + 0.25 * auc

best_rows = {v: h.loc[val_score(h).idxmax()] for v, h in hists.items()}
ablation = pd.DataFrame(best_rows).T[[c for c in ["epoch", "fabric_acc", "fabric_macro_f1", "stain_auc", "hole_auc",
                                                   "pilling_auc", "usage_bal_acc", "usage_macro_f1", "condition_mae"]
                                      if c in hists["enhanced"]]]
ablation["val score"] = [val_score(hists[v]).max() for v in ablation.index]
CHOSEN = ablation["val score"].idxmax()
FABRIC_CKPT = CKPT[CHOSEN]
print(f"Stage-1 enhancement ablation (best validation epoch of each variant) -> pipeline uses: {CHOSEN}")
display(ablation.round(3))
ablation.to_csv(WORK / "stage1_ablation.csv")
fig, ax = plt.subplots(1, 2, figsize=(13, 3.4))
for v, h in hists.items():
    h.plot(x="epoch", y="loss", ax=ax[0], label=f"loss ({v})")
    h.assign(score=val_score(h)).plot(x="epoch", y="score", ax=ax[1], label=f"val score ({v})")
ax[0].set_title("training loss"); ax[1].set_title("validation score")
plt.tight_layout(); plt.show()
""")

md("## Stage 4 — YOLOv8-s defect detector (merged defect dataset: hole / tear / stain / loose thread)")
code(r"""
DEFECT_W = WORK / "yolo" / "defects" / "weights" / "best.pt"
if not (WORK / "yolo_metrics.json").exists():  # written only after training + evaluation finish
    yaml_path = D.prepare_defect_dataset(DEFECT_ZIP, DATA / "defects_yolo")  # ~3.7k images: temp disk, not output
    DEFECT_W, yolo_metrics = D.train_defect_yolo(yaml_path, WORK / "yolo", epochs=YOLO_EPOCHS)
    json.dump(yolo_metrics, open(WORK / "yolo_metrics.json", "w"), indent=1)
yolo_metrics = json.load(open(WORK / "yolo_metrics.json"))
SRC_NAMES = {"own": "your close-ups", "dc": "Defect-Clothes", "td": "Textile Damage Identifier", "tl": "TILDA-OBB"}
nice = lambda s: s if ":" not in s else f"test: {SRC_NAMES.get(s.split(':')[1], s.split(':')[1])}"
print("v1/v2 reference (your 61 close-ups only, leaky split): test mAP50 0.05")
display(pd.DataFrame({nice(s): {k: v for k, v in m.items() if k != "per_class_mAP50"} for s, m in yolo_metrics.items()}).T.round(3))
display(pd.DataFrame({nice(s): m["per_class_mAP50"] for s, m in yolo_metrics.items()}).round(3))
from IPython.display import Image as IPImage
for f in ["results.png", "val_batch0_pred.jpg"]:
    p = WORK / "yolo" / "defects" / f
    if p.exists(): display(IPImage(str(p), width=900))
""")

md("## Stages 1–6 on held-out garments → 24-d feature vectors")
code(r"""
pipe = D.DATRACS(FABRIC_CKPT, DEFECT_W, enhance_cnn=CHOSEN == "enhanced")
print("Stage 2 variant in the pipeline:", CHOSEN)
FEAT = WORK / "features.npz"
if not FEAT.exists():
    XB = pipe.features_for_paths(B["path"].tolist(), workers=4)
    XC = pipe.features_for_paths(C["path"].tolist(), workers=4)
    np.savez(FEAT, XB=XB, XC=XC)
XB, XC = np.load(FEAT)["XB"], np.load(FEAT)["XC"]
feat_df = pd.DataFrame(XC, columns=D.FEATURE_NAMES)
display(feat_df.describe().T[["mean", "std", "min", "max"]].round(3))
""")

md("## Stage 2 evaluation on the held-out test set (C)")
code(r"""
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_auc_score
fi = {c: i for i, c in enumerate(D.FABRIC_CLASSES)}
yf = C["fabric"].map(fi).fillna(-1).astype(int).values
pf = XC[:, :8].argmax(1)
v = yf >= 0
present = sorted(set(yf[v]))
print(classification_report(yf[v], pf[v], labels=present, target_names=[D.FABRIC_CLASSES[i] for i in present], digits=3, zero_division=0))
cpred = XC[:, D.FEATURE_NAMES.index("condition_pred")]
cv_ = C["condition"].notna().values
print(f"condition head: MAE {np.abs(cpred[cv_] - C['condition'].values[cv_].astype(float)).mean():.2f} on the 1-5 scale | "
      f"exact after rounding {(np.rint(cpred[cv_]) == C['condition'].values[cv_]).mean():.1%}")
fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(confusion_matrix(yf[v], pf[v], labels=present), display_labels=[D.FABRIC_CLASSES[i] for i in present]).plot(ax=ax, xticks_rotation=45, colorbar=False)
ax.set_title("Stage 2 fabric classification (test set C)"); plt.tight_layout(); plt.show()
""")

md("## Stage 7 — XGBoost decision engine")
code(r"""
XGB = WORK / "decision_xgb.json"
if not Path(str(XGB) + ".classes.json").exists():
    oof = pipe.fit_decision_engine(XB, B["category"].tolist())
    np.save(WORK / "decision_oof_B.npy", oof)  # out-of-fold scores on B: used to pick the Reuse threshold below
    pipe.save_decision_engine(XGB)
pipe.load_decision_engine(XGB)
print("v2 reference (test set C): DATRACS macro-F1 0.225, balanced acc 0.295, 74% to review; "
      "usage head alone macro-F1 0.224")

from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
P = pipe.decide(XC)
y_true = C["category"].tolist()
y_pred = [D.CATEGORIES[i] for i in P.argmax(1)]
auto = P.max(1) >= D.REVIEW_THRESHOLD
tier = [next(n for t, n in D.SEVERITY_TIERS if s < t) for s in XC[:, D.FEATURE_NAMES.index("severity")]]
majority = B["category"].value_counts().idxmax()
uh = [D.XGB_CLASSES[i] for i in XC[:, [D.FEATURE_NAMES.index(f"P_usage({c})") for c in D.XGB_CLASSES]].argmax(1)]
labels = [c for c in D.CATEGORIES if c in set(y_true) | set(y_pred)]
yt, yp = np.array(y_true), np.array(y_pred)
rows = {f"baseline: always '{majority}'": (y_true, [majority] * len(y_true)),
        "baseline: severity tiers only (S6)": (y_true, tier),
        "baseline: Stage-2 usage head alone": (y_true, uh),
        "DATRACS (S7, all items)": (y_true, y_pred)}
if auto.any():
    rows[f"DATRACS auto-sorted items ({auto.mean():.0%})"] = (yt[auto], yp[auto])
summary = pd.DataFrame({
    "accuracy": [accuracy_score(a, b) for a, b in rows.values()],
    "balanced acc": [balanced_accuracy_score(a, b) for a, b in rows.values()],
    "macro F1": [f1_score(a, b, average="macro", labels=labels, zero_division=0) for a, b in rows.values()],
}, index=list(rows)).round(3)
print(f"Routed to human review (max prob < {D.REVIEW_THRESHOLD}): {1-auto.mean():.1%} of test items")
print("review share at other thresholds:", {t: f"{(P.max(1) < t).mean():.0%}" for t in (0.4, 0.5, 0.6, 0.7, 0.8)})
display(summary)
print(classification_report(y_true, y_pred, labels=labels, digits=3, zero_division=0))
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred, labels=labels), display_labels=labels).plot(ax=ax[0], xticks_rotation=30, colorbar=False)
ax[0].set_title("Decision engine — test set C")
imp = pd.Series(pipe.xgb.feature_importances_, index=D.FEATURE_NAMES).sort_values()
imp.plot.barh(ax=ax[1], title="XGBoost feature importance (gain)")
plt.tight_layout(); plt.show()
""")

md("""## Reuse vs. not-Reuse, and how much can be sorted automatically
The 4-class label depends partly on things a photo cannot show (brand, price, market). The two-way question —
*resell as is, or not?* — is the first decision a sorting line makes. The Reuse threshold is chosen on the
out-of-fold scores of set B (maximum balanced accuracy), never on the test set.""")
code(r"""
from sklearn.metrics import roc_auc_score, roc_curve
y_bin = (np.array(y_true) != "Reuse").astype(int)                      # 1 = not Reuse
p_not = 1 - P[:, D.CATEGORIES.index("Reuse")]
uh_not = 1 - XC[:, D.FEATURE_NAMES.index("P_usage(Reuse)")]
oof = np.load(WORK / "decision_oof_B.npy")
yb_B = (B["category"].values != "Reuse").astype(int)
fpr, tpr, thr = roc_curve(yb_B, 1 - oof[:, 0])
t_star = thr[np.argmax(tpr - fpr)]
pred_bin = (p_not >= t_star).astype(int)
bin_table = pd.DataFrame({
    "ROC AUC": [roc_auc_score(y_bin, uh_not), roc_auc_score(y_bin, p_not)],
    "balanced acc": [np.nan, balanced_accuracy_score(y_bin, pred_bin)],
    "recall not-Reuse": [np.nan, pred_bin[y_bin == 1].mean()],
    "recall Reuse": [np.nan, 1 - pred_bin[y_bin == 0].mean()],
}, index=["Stage-2 usage head alone", f"DATRACS (threshold {t_star:.2f} from set B)"]).round(3)
display(bin_table)

# coverage vs. accuracy: auto-sort the most confident items first, send the rest to review
order = np.argsort(-P.max(1))
cov = pd.DataFrame([{"auto-sorted share": k / len(order),
                     "4-class accuracy": accuracy_score(yt[order[:k]], yp[order[:k]]),
                     "4-class macro F1": f1_score(yt[order[:k]], yp[order[:k]], average="macro", labels=labels, zero_division=0)}
                    for k in (np.linspace(0.1, 1.0, 10) * len(order)).astype(int)]).round(3)
# Reuse auto-accept: send an item straight to resale when P(Reuse) is high enough
reuse_rows = []
for t in (0.5, 0.6, 0.7, 0.8, 0.9):
    sel = (1 - p_not) >= t
    reuse_rows.append({"P(Reuse) ≥": t, "share auto-accepted": sel.mean(),
                       "precision (truly Reuse)": (y_bin[sel] == 0).mean() if sel.any() else np.nan})
reuse_curve = pd.DataFrame(reuse_rows).round(3)
display(cov); display(reuse_curve)
bin_table.to_csv(WORK / "binary_metrics.csv"); cov.to_csv(WORK / "coverage_curve.csv"); reuse_curve.to_csv(WORK / "reuse_accept_curve.csv")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
cov.plot(x="auto-sorted share", y=["4-class accuracy", "4-class macro F1"], ax=ax[0], marker="o", title="Auto-sort coverage vs. quality")
ax[0].axhline((yt == "Reuse").mean(), ls="--", c="grey", lw=0.8)
reuse_curve.plot(x="share auto-accepted", y="precision (truly Reuse)", ax=ax[1], marker="o", title="Reuse auto-accept")
plt.tight_layout(); plt.show()
""")

code(r"""
# Stage 3 sanity check: the TPF should be lower for garments the dataset marks as glittery / metallic / embroidered
C_ = C.assign(TPF=XC[:, D.FEATURE_NAMES.index("TPF")])
display(C_.groupby(C_["pattern"].replace("", "(blank)"))["TPF"].agg(["mean", "count"]).sort_values("mean").round(3))
""")

md("## End-to-end examples")
code(r"""
def show(results, titles, cols=3):
    rows = (len(results) + cols - 1) // cols
    fig, ax = plt.subplots(rows, cols, figsize=(5.5 * cols, 5.8 * rows))
    for a, r, t in zip(np.ravel(ax), results, titles):
        a.imshow(r["annotated"]); a.axis("off")
        s = " | ".join(f"{k[:9]} {v:.2f}" for k, v in sorted(r["scores"].items(), key=lambda kv: -kv[1])[:3])
        a.set_title(f"{t}\n→ {r['category']}{' (review)' if r['review'] else ''}\n{s}", fontsize=9)
    for a in np.ravel(ax)[len(results):]: a.axis("off")
    plt.tight_layout(); plt.show()

samples = C.groupby("category", group_keys=False).apply(lambda g: g.sample(min(len(g), 2), random_state=0))
res = [pipe.analyze(p) for p in samples["path"]]
show(res, [f"true: {c} | {f or '?'}" for c, f in zip(samples["category"], samples["fabric"])])

# held-out defect test images (temp disk; absent in a resumed run): your close-ups + Defect-Clothes garment photos
test_dir = DATA / "defects_yolo" / "images" / "test"
own = sorted(test_dir.glob("own_*"))[:3]
garments = sorted(test_dir.glob("dc_*"))[:3]
if own or garments:
    res2 = [pipe.analyze(str(p), mode="closeup") for p in own] + [pipe.analyze(str(p), mode="auto") for p in garments]
    show(res2, [f"your close-up {p.name}" for p in own] + [f"Defect-Clothes {p.name}" for p in garments])
    print(res2[0]["reasoning"])
""")

code(r"""
# Save all trained artefacts (DATRACS_v3_artifacts.zip appears under the notebook version's Output tab)
import shutil
art = WORK / "artifacts"; art.mkdir(exist_ok=True)
for f in [FABRIC_CKPT, DEFECT_W, XGB, Path(str(XGB) + ".classes.json"), WORK / "yolo_metrics.json",
          *[HIST[v] for v in variants], WORK / "stage1_ablation.csv", WORK / "binary_metrics.csv",
          WORK / "coverage_curve.csv", WORK / "reuse_accept_curve.csv"]:
    shutil.copy(f, art / Path(f).name)
summary.to_csv(art / "decision_metrics.csv")
(art / "chosen_stage2_variant.txt").write_text(CHOSEN)
shutil.copy("/kaggle/working/datracs_v3.py", art / "datracs_v3.py")
print(shutil.make_archive("/kaggle/working/DATRACS_v3_artifacts", "zip", art))
""")

md(r"""
## Interface — upload a fabric / garment photo
Opens a Gradio app in an **interactive** Kaggle session: click the **public `*.gradio.live` link** printed below
(it stays valid while the session is alive). Anyone who has the link can use the app while it's running.
It is skipped in background *Save & Run All* runs, where nobody could open it.
""")
code(r"""
import gradio as gr
INTERACTIVE = os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "Interactive") == "Interactive"

def run(img, mode):
    if img is None:
        return None, {}, {}, "Upload an image first.", None, None
    r = pipe.analyze(img, mode={"Auto-detect": "auto", "Whole garment": "garment", "Fabric close-up": "closeup"}[mode])
    s6, s3 = r["stage6"], r["stage3"]
    table = pd.DataFrame([
        ["Fabric", max(r["fabric"], key=r["fabric"].get), f"{max(r['fabric'].values()):.2f}"],
        ["Textile Purity Factor", f"{s3['tpf']:.3f}", f"{len(s3['components'])} component(s)"],
        ["Defects kept / suppressed", f"{len(r['stage5']['kept'])} / {len(r['stage5']['suppressed'])}",
         "FCCM active" if r["stage5"]["flag"] else "FCCM inactive"],
        ["Severity S", f"{s6['S']:.3f}", f"tier: {s6['tier']}"],
        *[[f"  S term: {k}", f"{v:.3f}", f"weight {D.SEVERITY_W[k]:.2f}"] for k, v in s6["terms"].items()],
        ["Human review", "yes" if r["review"] else "no", f"max score {max(r['scores'].values()):.2f}"],
        ["Latency", f"{r['latency_s']:.2f} s", ""],
    ], columns=["Signal", "Value", "Detail"])
    return (r["annotated"], r["scores"], r["fabric"], r["reasoning"], table, D.shap_figure(r))

with gr.Blocks(title="DATRACS textile sorter") as demo:
    gr.Markdown("# DATRACS — textile waste sorting\nUpload a photo of a garment or a fabric close-up.")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="pil", label="Fabric / garment photo")
            mode = gr.Radio(["Fabric close-up", "Whole garment", "Auto-detect"], value="Fabric close-up",
                            label="Image type (close-up = a fabric swatch filling the photo)")
            btn = gr.Button("Sort", variant="primary")
        with gr.Column(scale=1):
            out_img = gr.Image(label="Detections (red = defect, blue = non-textile component, grey = suppressed by FCCM)")
    with gr.Row():
        scores = gr.Label(num_top_classes=5, label="Sorting category scores")
        fabric = gr.Label(num_top_classes=4, label="Stage 2 — fabric")
    reasoning = gr.Markdown()
    with gr.Row():
        table = gr.Dataframe(label="Stage signals")
        shap_plot = gr.Plot(label="Stage 7 — SHAP explanation")
    btn.click(run, [inp, mode], [out_img, scores, fabric, reasoning, table, shap_plot])
    inp.upload(run, [inp, mode], [out_img, scores, fabric, reasoning, table, shap_plot])

if INTERACTIVE:
    demo.launch(share=True, inline=False, debug=False)
else:
    print("background run: Gradio app not launched")
""")

nb = {"cells": cells, "metadata": {"kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True,
                                              "isGpuEnabled": True},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
    c["source"] = c["source"].splitlines(keepends=True)
out = ROOT / "DATRACS_pipeline_v3.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", out, len(cells), "cells")

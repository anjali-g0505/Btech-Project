"""Builds DATRACS_pipeline_v2.ipynb (Kaggle) from src/datracs_v2.py + the cells below.

v1 (scripts/build_notebook.py -> DATRACS_pipeline.ipynb, Colab) is left untouched.
Usage: python scripts/build_notebook_v2.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = (ROOT / "src" / "datracs_v2.py").read_text(encoding="utf-8")

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


BUILD = ("v2.2 (defect data attached as a Kaggle dataset; resumed runs skip the Stage-1 cache rebuild)"
         " - built 2026-10-29")

md(rf"""
# DATRACS v2 — 7-stage textile waste sorting pipeline (end-to-end, Kaggle)

> **Notebook version: {BUILD}**

**To run on Kaggle:** in the notebook's right-hand panel (*Session options*) set **Accelerator → GPU T4 ×2** and
**Internet → On** (needs a phone-verified account). For a long run use **Save Version → Save & Run All (Commit)**:
it runs in the background, so the browser can be closed.

**Defect dataset:** Kaggle notebooks must be under 1 MB, so your 61 annotated close-ups are not embedded (as in v1).
Upload `data/defects_yolo.zip` once as a private Kaggle dataset (*Create → New Dataset*) and attach it with
*Add Input → Your Datasets*. Either the zip or its extracted folder works.

**Storage:** trained models and metrics go to `/kaggle/working/DATRACS_v2` (saved with the notebook version);
downloaded images and caches go to `/kaggle/temp` (not saved, re-created when needed).
**Resuming:** add a previous version's output as an input (*Add Input → Notebook Output*); the config cell copies
it into the working folder, and every finished step is skipped.

| Stage | What runs here | Trained on |
|---|---|---|
| S1 Preprocessing | GrabCut + U2-Net background removal, Retinex (MSRCP) + CLAHE, 8×5 Gabor bank, 224/640 letterbox | – |
| S2 Fabric CNN | EfficientNet-B3 at 300 px, 3-phase schedule, Focal Loss (γ=2, α=0.25), RandAugment + CutPaste/stain injection; v2 adds usage + condition heads | Second-Hand Fashion (Zenodo 13788681, full 31.6k high-res release) material / usage / condition labels |
| S3 Components | YOLO-World (open-vocabulary) → Textile Purity Factor | zero-shot |
| S4 Defects | YOLOv8-m on your annotated close-ups + garment-level stain/hole/pilling heads (CAM-localised) | your annotations + dataset condition labels |
| S5 FCCM | Strategy A denim thresholds + Strategy D rule overrides | rules |
| S6 Severity | S = 0.30·A + 0.25·τ + 0.15·log(1+N) + 0.20·μ + 0.10·ρ | formula |
| S7 Decision | XGBoost on the 24-d feature vector (5-fold CV, sqrt class weights, macro-F1-tuned class multipliers), T = 1.3, SHAP, human-review below 0.60 | dataset `usage` labels |

**What changed from v1** (v1 notebook and its outputs are kept unchanged in `DATRACS_pipeline.ipynb`): full 31.6k-garment
1080×1920 data instead of the 21.5k 224-px mirror; Stage 2 at 300 px with usage and condition heads; Stage 7 gets those
outputs directly and no longer stops at a single tree.

Expected runtime on a T4: about 2–2.5 h with the default schedule (most of it Stage-1 caching, Stage-2 training and
feature extraction on ~31k high-res images). `PAPER_SCHEDULE = True` (20/30/10 epochs) adds roughly 3 h — still inside
one 12-h Kaggle session.
Every training step is skipped when its output already exists, so re-running after a disconnect resumes where it stopped.
""")


code(rf"""
# ---- configuration ----
print("DATRACS notebook version: {BUILD}")
""" + r"""
from pathlib import Path
import glob, os, shutil

SMOKE = False            # True = tiny run to check that everything executes (~5 min)
PAPER_SCHEDULE = False   # True = paper's 20/30/10 epochs for Stage 2 (slow); False = 3/8/4
MAX_ITEMS = 1500 if SMOKE else None   # None = every garment (~31.6k)
RUN = Path("/kaggle/working")
WORK = RUN / "DATRACS_v2"                      # models + metrics: saved with the notebook version
DATA = (Path("/kaggle/temp") if Path("/kaggle/temp").exists() else Path("/tmp")) / "DATRACS_v2"  # images + caches
DATA.mkdir(parents=True, exist_ok=True)

# resume: copy a previous version's saved output (attached via Add Input -> Notebook Output) into the working folder
prev = [Path(p) for p in glob.glob("/kaggle/input/**/DATRACS_v2", recursive=True)]
if prev and not WORK.exists():
    shutil.copytree(prev[0], WORK); print("resumed from", prev[0])
WORK.mkdir(parents=True, exist_ok=True)

PHASES = (20, 30, 10) if PAPER_SCHEDULE else ((1, 1, 1) if SMOKE else (3, 8, 4))
YOLO_EPOCHS = 5 if SMOKE else 150

# defect dataset: the attached Kaggle dataset holds either defects_yolo.zip or its extracted folder (Kaggle may unzip
# uploads); an extracted folder is re-zipped because Stage 4 preparation starts from the zip
cands = [p for pat in [str(RUN / "defects_yolo.zip"), "/kaggle/input/**/defects_yolo.zip"]
         for p in glob.glob(pat, recursive=True)]
if not cands:
    roots = [Path(y).parent for y in glob.glob("/kaggle/input/**/data.yaml", recursive=True)
             if (Path(y).parent / "images").is_dir() and (Path(y).parent / "labels").is_dir()]
    if roots:
        cands = [shutil.make_archive(str(RUN / "defects_yolo"), "zip", roots[0])]
assert cands, ("defect dataset not found: upload data/defects_yolo.zip as a Kaggle dataset and attach it "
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

md("## The pipeline module\nAll seven stages live in `datracs_v2.py` (written to the runtime by the next cell).")
code("%%writefile /kaggle/working/datracs_v2.py\n" + MODULE)

code(r"""
import sys, json, time, importlib
sys.path.insert(0, "/kaggle/working")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
import datracs_v2 as D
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
# the full cache is only needed for Stage-2 training; a resumed run (training finished) caches just the examples
to_cache = A["path"].tolist() if not (WORK / "fabric_history.csv").exists() else A.sample(6, random_state=1)["path"].tolist()
cache_paths = D.cache_stage1(to_cache, DATA / f"cache{D.CNN_SIZE}")
cache_map = dict(zip(to_cache, cache_paths))
# before / after
ex = A.sample(6, random_state=1)["path"].tolist()
fig, ax = plt.subplots(2, 6, figsize=(16, 5.6))
for i, p in enumerate(ex):
    ax[0, i].imshow(plt.imread(p)); ax[0, i].set_title("raw", fontsize=9)
    ax[1, i].imshow(plt.imread(cache_map[p])); ax[1, i].set_title("S1: Retinex+CLAHE+Gabor", fontsize=9)
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.show()
""")

md("## Stage 2 — EfficientNet-B3 fabric classifier (+ stain/hole/pilling, usage and condition heads)")
code(r"""
FABRIC_CKPT = WORK / "fabric_effb3.pt"
if not (WORK / "fabric_history.csv").exists():  # written only after training finishes
    model, hist = D.train_fabric_net(A_tr, A_val, cache_map, FABRIC_CKPT, phases=PHASES, batch_size=32, workers=4)
    hist.to_csv(WORK / "fabric_history.csv", index=False)
hist = pd.read_csv(WORK / "fabric_history.csv")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.2))
hist.plot(x="epoch", y="loss", ax=ax[0], title="training loss")
hist.plot(x="epoch", y=[c for c in hist.columns if c.endswith(("acc", "f1", "auc"))], ax=ax[1], title="validation")
plt.tight_layout(); plt.show()
""")

md("## Stage 4 — YOLOv8-m defect detector (your annotated close-ups)")
code(r"""
DEFECT_W = WORK / "yolo" / "defects" / "weights" / "best.pt"
if not (WORK / "yolo_metrics.json").exists():  # written only after training + evaluation finish
    yaml_path = D.prepare_defect_dataset(DEFECT_ZIP, WORK / "defects_yolo")
    DEFECT_W, yolo_metrics = D.train_defect_yolo(yaml_path, WORK / "yolo", epochs=YOLO_EPOCHS)
    json.dump(yolo_metrics, open(WORK / "yolo_metrics.json", "w"), indent=1)
yolo_metrics = json.load(open(WORK / "yolo_metrics.json"))
display(pd.DataFrame({s: {k: v for k, v in m.items() if k != "per_class_mAP50"} for s, m in yolo_metrics.items()}).T.round(3))
display(pd.DataFrame({s: m["per_class_mAP50"] for s, m in yolo_metrics.items()}).round(3))
from IPython.display import Image as IPImage
for f in ["results.png", "val_batch0_pred.jpg"]:
    p = WORK / "yolo" / "defects" / f
    if p.exists(): display(IPImage(str(p), width=900))
""")

md("## Stages 1–6 on held-out garments → 24-d feature vectors")
code(r"""
pipe = D.DATRACS(FABRIC_CKPT, DEFECT_W)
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
    pipe.fit_decision_engine(XB, B["category"].tolist())
    pipe.save_decision_engine(XGB)
pipe.load_decision_engine(XGB)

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

closeups = sorted((WORK / "defects_yolo" / "images" / "test").glob("*.jpg"))[:6]
if closeups:
    res2 = [pipe.analyze(str(p), mode="closeup") for p in closeups]
    show(res2, [p.name[:28] for p in closeups])
    print(res2[0]["reasoning"])
""")

code(r"""
# Save all trained artefacts (DATRACS_v2_artifacts.zip appears under the notebook version's Output tab)
import shutil
art = WORK / "artifacts"; art.mkdir(exist_ok=True)
for f in [FABRIC_CKPT, DEFECT_W, XGB, Path(str(XGB) + ".classes.json"), WORK / "yolo_metrics.json", WORK / "fabric_history.csv"]:
    shutil.copy(f, art / Path(f).name)
summary.to_csv(art / "decision_metrics.csv")
shutil.copy("/kaggle/working/datracs_v2.py", art / "datracs_v2.py")
print(shutil.make_archive("/kaggle/working/DATRACS_v2_artifacts", "zip", art))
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
out = ROOT / "DATRACS_pipeline_v2.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", out, len(cells), "cells")

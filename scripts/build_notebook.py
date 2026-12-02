"""Builds DATRACS_pipeline.ipynb from src/datracs.py + the cells below.

Usage: python scripts/build_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE = (ROOT / "src" / "datracs.py").read_text(encoding="utf-8")

cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n")})


md(r"""
# DATRACS — 7-stage textile waste sorting pipeline (end-to-end)

**To run:** select your Colab (T4) kernel and choose **Run All**. Nothing needs uploading — your 61 annotated
defect close-ups are embedded in the (collapsed) second cell and written to the runtime automatically.

| Stage | What runs here | Trained on |
|---|---|---|
| S1 Preprocessing | GrabCut + U2-Net background removal, Retinex (MSRCP) + CLAHE, 8×5 Gabor bank, 224/640 letterbox | – |
| S2 Fabric CNN | EfficientNet-B3, 3-phase schedule, Focal Loss (γ=2, α=0.25), RandAugment + CutPaste/stain injection | Second-Hand Fashion (Zenodo 13788681) material labels |
| S3 Components | YOLO-World (open-vocabulary) → Textile Purity Factor | zero-shot |
| S4 Defects | YOLOv8-m on your annotated close-ups + garment-level stain/hole/pilling heads (CAM-localised) | your annotations + dataset condition labels |
| S5 FCCM | Strategy A denim thresholds + Strategy D rule overrides | rules |
| S6 Severity | S = 0.30·A + 0.25·τ + 0.15·log(1+N) + 0.20·μ + 0.10·ρ | formula |
| S7 Decision | XGBoost on the 16-d feature vector, T = 1.3, SHAP, human-review below 0.60 | dataset `usage` labels |

Expected runtime on a T4: about 45–60 min (the default schedule). Set `PAPER_SCHEDULE = True` for the full 20/30/10-epoch schedule (about 2 h).
Every training step is skipped when its output already exists, so re-running after a disconnect resumes where it stopped.
""")

import base64
_zip = base64.b64encode((ROOT / "data" / "defects_yolo.zip").read_bytes()).decode()
_chunks = "\n".join(f'"{_zip[i:i + 8000]}"' for i in range(0, len(_zip), 8000))
code(f"""# Your annotated defect dataset (YOLO format, {len(_zip) * 3 // 4 / 1e6:.1f} MB zip, base64-embedded) -> /content/defects_yolo.zip
import base64, os
if not os.path.exists("/content/defects_yolo.zip"):
    _b64 = (
{_chunks}
    )
    open("/content/defects_yolo.zip", "wb").write(base64.b64decode(_b64)); del _b64
print("defect dataset:", os.path.getsize("/content/defects_yolo.zip") // 1024, "KB")""")
cells[-1]["metadata"] = {"jupyter": {"source_hidden": True}, "collapsed": False}

code(r"""
# ---- configuration ----
from pathlib import Path
import glob, os

SMOKE = False            # True = tiny run to check that everything executes (~5 min)
PAPER_SCHEDULE = False   # True = paper's 20/30/10 epochs for Stage 2 (slow); False = 3/8/4
MAX_ITEMS = 1500 if SMOKE else None   # None = every front-view garment (~21k)
WORK = Path("/content/DATRACS"); WORK.mkdir(parents=True, exist_ok=True)

PHASES = (20, 30, 10) if PAPER_SCHEDULE else ((1, 1, 1) if SMOKE else (3, 8, 4))
YOLO_EPOCHS = 5 if SMOKE else 150

cands = [p for pat in ["/content/defects_yolo.zip", "/content/*/defects_yolo.zip", "/content/*/*/defects_yolo.zip",
                       "/content/drive/MyDrive/**/defects_yolo.zip"] for p in glob.glob(pat, recursive=True)]
assert cands, "defects_yolo.zip not found: run the embedded-dataset cell above first."
DEFECT_ZIP = Path(cands[0])
print("defect dataset:", DEFECT_ZIP, "| work dir:", WORK, "| schedule:", PHASES, "| yolo epochs:", YOLO_EPOCHS)
""")

code(r"""
!pip install -q timm ultralytics xgboost gradio "git+https://github.com/ultralytics/CLIP.git"
# rembg (U2-Net) without its opencv-headless dependency, which would clash with Colab's OpenCV
!pip install -q --no-deps rembg && pip install -q pymatting pooch onnxruntime
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
""")

md("## The pipeline module\nAll seven stages live in `datracs.py` (written to the runtime by the next cell).")
code("%%writefile /content/datracs.py\n" + MODULE)

code(r"""
import sys, json, time, importlib
sys.path.insert(0, "/content")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
import datracs as D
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
assert torch.cuda.is_available() or SMOKE, "No GPU: pick a Colab GPU (T4) server as this notebook's kernel"
free_gb = shutil.disk_usage(WORK).free / 1e9
assert free_gb > 12, f"only {free_gb:.0f} GB free disk; need ~12 GB"
from huggingface_hub import HfApi
assert any(f.endswith(".parquet") for f in HfApi().list_repo_files(D.HF_REPO, repo_type="dataset")), "dataset not reachable"
print(f"packages ok | GPU ok | {free_gb:.0f} GB free | dataset reachable")
D.preflight(WORK)
""")

md("## Data — Clothing Dataset for Second-Hand Fashion (front views)")
code(r"""
META = WORK / "meta.pkl"
if META.exists():
    df = pd.read_pickle(META)
else:
    t = time.time()
    df = D.load_secondhand(WORK / "secondhand", max_items=MAX_ITEMS)
    df.to_pickle(META); print(f"downloaded in {time.time()-t:.0f}s")
print(len(df), "garments")
fig, ax = plt.subplots(1, 3, figsize=(15, 3.2))
df["category"].fillna("(no label)").value_counts().plot.bar(ax=ax[0], title="Sorting label (usage -> DATRACS)")
df["fabric"].fillna("(unparsed)").value_counts().plot.bar(ax=ax[1], title="Fabric label (from material text)")
pd.DataFrame({k: df[c].map({-1: "unknown", 0: "none", 1: "minor", 2: "major"}).value_counts()
              for k, c in [("stain", "stain_lvl"), ("hole", "hole_lvl"), ("pilling", "pill_lvl")]}).T.plot.bar(
    ax=ax[2], stacked=True, title="Condition labels")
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
cache_paths = D.cache_stage1(A["path"].tolist(), WORK / "cache224")
cache_map = dict(zip(A["path"], cache_paths))
# before / after
ex = A.sample(6, random_state=1)["path"].tolist()
fig, ax = plt.subplots(2, 6, figsize=(16, 5.6))
for i, p in enumerate(ex):
    ax[0, i].imshow(plt.imread(p)); ax[0, i].set_title("raw", fontsize=9)
    ax[1, i].imshow(plt.imread(cache_map[p])); ax[1, i].set_title("S1: Retinex+CLAHE+Gabor", fontsize=9)
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.show()
""")

md("## Stage 2 — EfficientNet-B3 fabric classifier (+ condition heads)")
code(r"""
FABRIC_CKPT = WORK / "fabric_effb3.pt"
if not (WORK / "fabric_history.csv").exists():  # written only after training finishes
    model, hist = D.train_fabric_net(A_tr, A_val, cache_map, FABRIC_CKPT, phases=PHASES, batch_size=48, workers=2)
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

md("## Stages 1–6 on held-out garments → 16-d feature vectors")
code(r"""
pipe = D.DATRACS(FABRIC_CKPT, DEFECT_W)
FEAT = WORK / "features.npz"
if not FEAT.exists():
    XB = pipe.features_for_paths(B["path"].tolist(), workers=2)
    XC = pipe.features_for_paths(C["path"].tolist(), workers=2)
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
labels = [c for c in D.CATEGORIES if c in set(y_true) | set(y_pred)]
summary = pd.DataFrame({
    "accuracy": [accuracy_score(y_true, [majority]*len(y_true)), accuracy_score(y_true, tier), accuracy_score(y_true, y_pred),
                 accuracy_score(np.array(y_true)[auto], np.array(y_pred)[auto])],
    "balanced acc": [balanced_accuracy_score(y_true, [majority]*len(y_true)), balanced_accuracy_score(y_true, tier),
                     balanced_accuracy_score(y_true, y_pred), balanced_accuracy_score(np.array(y_true)[auto], np.array(y_pred)[auto])],
    "macro F1": [f1_score(y_true, [majority]*len(y_true), average="macro", labels=labels, zero_division=0),
                 f1_score(y_true, tier, average="macro", labels=labels, zero_division=0),
                 f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
                 f1_score(np.array(y_true)[auto], np.array(y_pred)[auto], average="macro", labels=labels, zero_division=0)],
}, index=[f"baseline: always '{majority}'", "baseline: severity tiers only (S6)", "DATRACS (S7, all items)",
          f"DATRACS auto-sorted items ({auto.mean():.0%})"]).round(3)
print(f"Routed to human review (max prob < {D.REVIEW_THRESHOLD}): {1-auto.mean():.1%} of test items")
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
# Save all trained artefacts (download /content/DATRACS_artifacts.zip from the Colab file browser)
import shutil
art = WORK / "artifacts"; art.mkdir(exist_ok=True)
for f in [FABRIC_CKPT, DEFECT_W, XGB, Path(str(XGB) + ".classes.json"), WORK / "yolo_metrics.json", WORK / "fabric_history.csv"]:
    shutil.copy(f, art / Path(f).name)
summary.to_csv(art / "decision_metrics.csv")
shutil.copy("/content/datracs.py", art / "datracs.py")
print(shutil.make_archive("/content/DATRACS_artifacts", "zip", art))
""")

md(r"""
## Interface — upload a fabric / garment photo
Opens a Gradio app. In VS Code, click the **public `*.gradio.live` link** printed below (it stays valid while this runtime is alive).
Anyone who has the link can use the app while it's running.
""")
code(r"""
import gradio as gr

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

demo.launch(share=True, inline=False, debug=False)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"c{i:02d}"
    c["source"] = c["source"].splitlines(keepends=True)
out = ROOT / "DATRACS_pipeline.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", out, len(cells), "cells")

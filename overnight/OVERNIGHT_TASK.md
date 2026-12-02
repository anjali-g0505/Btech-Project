# DATRACS v4 — unattended overnight task (Stage 2 fabric CNN)

You are running UNATTENDED overnight in auto permission mode. Nobody will read your messages until morning and
nobody can answer. Never ask questions, never wait for input, never stop to report progress. When something is
unclear, choose the sensible default, write one line in `overnight/DECISIONS.md` (what + why), and continue.
If the permission system denies an action, do not retry it in a loop: find another way within this brief or skip
the item and note it.

## 0. Keep going until done
- Keep progress in `overnight/STATUS.md` (template at the end). Update it after every finished step and every time
  a long job starts or ends. If your context gets compacted, or a usage limit pauses you and you resume, re-read
  STATUS.md and DECISIONS.md first and continue from there.
- Do NOT end your turn until every step is done or skipped (with the reason). Nobody will prompt you again. While a
  long job runs, keep checking it with sleep-then-check commands (sleep at most ~9 minutes per command, then read the
  log tail and confirm the process is alive), and do other useful work in between.
- When everything is finished, write `STATUS: DONE` as the first line of STATUS.md, commit, push, and stop.
- If this session was started by `overnight/run_overnight.ps1`, a fresh session may also pick up after yours ends:
  it resumes from STATUS.md, so keep it current.

## 1. Project
- Repo: https://github.com/anjali-g0505/Btech-Project.git. If the current folder is not a clone of it, clone it here
  and work inside it. DATRACS is a B.Tech project: a 7-stage pipeline that sorts second-hand garments into
  Reuse / Upcycle / Downcycle / Energy Recovery / Reject. Read `README.md` and `src/datracs_v3.py` (module docstring and
  Stage 2: `parse_material`, `fabric_label`, `build_fabric_net`, `FabricDataset`, `train_fabric_net`,
  `evaluate_fabric_net`).
- Versions are frozen: never edit `src/datracs.py`, `src/datracs_v2.py`, `src/datracs_v3.py`,
  `scripts/build_notebook*.py` or `DATRACS_pipeline*.ipynb`. v4 goes in new files: `src/datracs_v4.py` (start as a
  copy of v3), `scripts/prepare_zenodo_v4.py`, `scripts/train_stage2_v4.py`. Plain Python scripts, no notebooks.
- v3 result to beat (Stage 2 fabric, test set, 512 px, front view only, different data mirror): accuracy 0.621,
  macro-F1 0.429. Per-class F1: Denim 0.86, Cotton 0.72, Polyester 0.68, Other 0.48, Mixed 0.37, Wool 0.19,
  Linen 0.14, Silk 0.00. v4 uses another data source and split, so state that the numbers are not strictly comparable.

## 2. Machine
- Windows, one NVIDIA GPU with 24 GB of dedicated memory (shared GPU memory does not count), 64 GB RAM, ~60 GB free disk.
- Make a `.venv` in the project. Install a CUDA build of PyTorch that matches the driver (check `nvidia-smi`), plus
  timm, torchvision, opencv-python, pandas, scikit-learn, rembg (GPU build if it works, CPU otherwise), remotezip,
  requests, pillow, tqdm. Confirm `torch.cuda.is_available()` before any training. If the GPU is unusable, write
  that in STATUS.md, mark DONE with a failure note, and stop: do not train on CPU.
- Keep at least 5 GB of disk free. Never delete anything outside the project folder.

## 3. Data: fetch it through the Zenodo API, do not download the whole zip
- Dataset: "Clothing Dataset for Second-Hand Fashion", Zenodo record 13788681. One file `clothing_v3.zip`
  (26,812,054,849 bytes, md5 8a7f6a74594c83314119d823964e6a92) at
  `https://zenodo.org/api/records/13788681/files/clothing_v3.zip/content`.
- The server supports HTTP Range requests, so read the zip REMOTELY and fetch only the members you need (Python
  `remotezip`, or `zipfile` over a range-reading file object). This has been tested: the remote listing works and
  has 122,702 entries: front 31,936 (7.5 GB), back 31,936 (7.5 GB), brand 26,746 (11.8 GB), labels json 32,036.
- Fetch `labels_*.json`, `front_*.jpg` and `brand_*.jpg` only (~19 GB). Skip back views for now.
  - Use 4–8 parallel workers, retries with exponential backoff on errors / HTTP 429, and make it resumable (skip
    files already on disk).
  - Save each image ONCE to `data/zenodo_v4/raw/<station>/<month>/<file>`. Never stream images from Zenodo during
    training.
- Measure throughput on the first ~500 files. If the full fetch would take more than ~8 hours, or Zenodo keeps
  throttling: download the whole zip with resume support instead (Range: append from the partial size), verify size
  + md5, and read members from the local zip without extracting everything (zip + full extraction would not fit).
  Record which route you took.
- Layout: `station1|station2|station3/<month>/` and `test100/`. One garment = files sharing a timestamp in the same
  folder: `front_<ts>.jpg`, `back_<ts>.jpg`, `brand_<ts>.jpg` (missing for ~5,200 garments), `labels_<ts>.json`.
  `labels.py` and `README.md` at the zip root list the label options.
- Label keys vary over time:
  - `material` is free text like "58% polyester, 42% bomull", mostly from an NIR scanner.
  - `usage`; `condition` (1–5); `pilling` (1–5, 5 = none).
  - `stains`: Yes/No before Nov 2022, None/Minor/Major after.
  - `holes`: only after Nov 2022.
  - `type`, `trend`.
  - station1/2 only: `damageimage` / `damageloc` / `damage` (+2, +3).

  Parse defensively and count parse failures.
- `test100/` = ~100 garments annotated several times (annotator agreement): exclude it from training and test.
- ~400 duplicate garments exist. Hash the front images (exact hash + a cheap perceptual hash) and keep duplicates in
  the same split.
- `scripts/prepare_zenodo_v4.py` writes `data/zenodo_v4/manifest.csv`: one row per garment with item id, station,
  folder, timestamp, local paths of front/brand, has_brand, all label fields, hashes and duplicate group. It prints
  the counts.
- Add `data/zenodo/`, `data/zenodo_v4/`, `runs/`, `.venv/` and `overnight/logs/` to `.gitignore`. Data and weights
  are never committed.

## 4. Stage 2 v4 design (agreed with the project owner — do not change these choices)
1. Two views, one shared EfficientNet-B3 backbone (timm `efficientnet_b3`, ImageNet weights).
   - Garment view = front photo. Texture view = brand-label close-up (it shows the fabric weave clearly).
   - Fabric head on the concatenated pooled features of both views + a has-brand flag. Condition heads use the
     garment view only.
   - Branch dropout: drop the brand view 30% of the time in training (zero features, flag 0) so the model also works
     for garments without one.
2. Heads: 5.
   - Fabric: 8 classes (Cotton, Denim, Silk, Wool, Polyester, Linen, Mixed Fabric, Other).
   - Stain 3, hole 3, pilling 3, condition 5.
   - NO usage head.
3. Soft fabric targets from the composition: 58% polyester / 42% cotton → 0.58 Polyester + 0.42 Cotton.
   - Map fibres as `fabric_label` does: viscose/nylon/acrylic/leather → Other.
   - Denim garments (type Jeans / Denim jacket, or trend Denim) → Denim 1.0.
   - Train with soft-target cross-entropy. "Mixed Fabric" is not a training target: predict Mixed when no fibre
     reaches 0.80 probability.
   - Evaluate against v3's hard labels (`fabric_label` rules) so the numbers compare with v3.
4. Class-weighted fabric loss + fabric-balanced sampling (sqrt-inverse frequency of the dominant fibre).
5. Keep Silk and Linen as separate classes.
6. Garment preprocessing: the Zenodo fronts show a table / 10 cm grid background.
   - Remove it with U2-Net (`rembg`), as v3 Stage 1 does.
   - Crop to the garment bounding box, then letterbox-resize.
   - Cache processed images once (JPEG q95).
   - Brand view: long side 1024, random 512 crops in training; at test, average the centre + 4 corner crops.
7. Resolution ablation for the garment view: 512, 1024, and full (native bbox crop, long side ≤1920).
   - Same split, seed and schedule for all three. Mixed precision.
   - At high resolution / small batch: keep BatchNorm in eval mode, use gradient accumulation to an effective batch
     of 32, and gradient checkpointing if memory needs it.
   - Pick the best by validation fabric macro-F1.
8. Keep v3's three-phase schedule (head → blocks 6–7 → full) unless an early run clearly shows something better (log
   it). Early-stop on validation fabric macro-F1 (patience 3). Checkpoint every epoch, and make training resumable.
9. Label-text check: brand labels sometimes print the composition ("Cotton"), and logos correlate with material.
   Evaluate the best model on test C in three ways:
   - brand images as they are;
   - text regions blanked by a text detector (EasyOCR detection or docTR; fill boxes with the surrounding median
     colour);
   - no brand view at all.

   Report all three and the drops.

## 5. Splits and evaluation
- Item-level split 60 / 25 / 15 (A = CNN training, B = decision-engine training, C = test), by duplicate group,
  seed 42. Save the split to `data/zenodo_v4/split.csv`. Use 10% of A for validation.
- Per run, save to `results/v4/<run>/`:
  - `metrics.json` and the per-epoch history CSV;
  - per-class report + confusion matrix (CSV + PNG) on validation and on test C;
  - stain/hole/pilling AUCs; condition MAE.
- Weights go to `runs/v4/<run>/` (never committed).

## 6. Order (if time runs out, later items are dropped)
1. Environment + GPU check.
2. Remote listing + manifest from the json files, then the image fetch as a background job (§3). Write the training
   code while it runs.
3. Split + garment/brand caches.
4. Smoke test: ~200 garments, 1 epoch per phase, both views, all heads, resume-from-checkpoint tested. Fix every
   error before long runs.
5. 512 px run.
6. 1024 px run.
7. Full-resolution run.
8. Label-text check on the best run.
9. `results/v4/REPORT.md`.

## 7. Long jobs (fetch, caching, training)
- Launch them detached so they survive anything happening to this session: PowerShell `Start-Process` with
  `-WindowStyle Hidden`, stdout/stderr to `runs/v4/logs/<job>.log`. Record the PID + command in STATUS.md.
- Everything must be resumable: the fetch skips existing files, caching skips existing files, training resumes from
  the last checkpoint.
- If a job dies: read the log, fix the cause, note it in DECISIONS.md, relaunch.
- Out of GPU memory: lower the batch size, raise accumulation, then enable checkpointing. Never silently change the
  resolution.

## 8. Report: `results/v4/REPORT.md` (for the project owner, read in the morning; short and plain)
- Which steps ran or were skipped and why.
- Which data route was used (API fetch or full zip) and how long it took.
- A table of runs: resolution, fabric accuracy, macro-F1, per-class F1, condition AUCs, epochs, train time.
- Comparison with v3 (with the caveat).
- The label-text check result and what it means.
- The decisions you took alone.
- The recommended next step.

## 9. Git
- Work on branch `v4-overnight` (from `main`). After each finished step, commit the code, `overnight/STATUS.md`,
  `overnight/DECISIONS.md` and `results/v4/`: small files only, no images, weights, caches or the zip.
- Push with `git push -u origin v4-overnight` so the owner can follow from home. If pushing fails, keep committing
  locally and note it once in STATUS.md.
- Never push to `main`, never force-push, never rewrite history.

## STATUS.md template
```
STATUS: IN PROGRESS
Last updated: <date time>
Done:
Running: <job, PID, log path, command> | none
Next:
Notes:
```

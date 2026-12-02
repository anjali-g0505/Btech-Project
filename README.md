# DATRACS: AI Textile Waste Sorting

A B.Tech project that sorts second-hand textiles into one of five end-of-life categories from a photo:
**Reuse, Upcycle, Downcycle, Energy Recovery, Reject**. The system is a seven-stage computer-vision pipeline. Each stage passes its output and a confidence score to a final decision engine.

## Project steps

### 1. Data collection and preparation
- **Garment images:** the Clothing Dataset for Second-Hand Fashion (Zenodo 13788681, Hugging Face mirror). Only front-view images are used.
  - Material text such as "58% polyester, 42% bomull" is parsed into 8 fabric classes: Cotton, Denim, Silk, Wool, Polyester, Linen, Mixed Fabric, Other.
  - The dataset's `usage` labels (reuse, export, remake, repair, recycle, energy recovery) are mapped to the sorting categories.
  - Stain, hole and pilling labels become condition levels: none, minor or major.
- **Defect close-ups:** 61 fabric close-ups annotated by hand in LabelImg with 4 classes: `hole`, `horizontal`, `vertical`, `line`.
  - [scripts/prepare_defect_dataset.py](scripts/prepare_defect_dataset.py) converts the Pascal VOC XML files to YOLO format. It also fixes the EXIF orientation, resizes images to a maximum side of 1280 px and makes a stratified 80/10/10 split.
  - The output is `data/defects_yolo/` and `data/defects_yolo.zip`.
- **Item-level split:** 60% of garments train the CNN (set A), 25% train the decision engine (set B) and 15% are held out for testing (set C).

### 2. Stage 1: Preprocessing
- Background removal with GrabCut, refined by U2-Net (`rembg`). The pipeline also detects automatically whether a photo shows a whole garment or a close-up.
- Colour correction with Multi-Scale Retinex (MSRCP), then contrast enhancement with CLAHE (clip 2.0, 8×8 tiles).
- Texture enhancement with a Gabor filter bank (8 orientations × 5 scales).
- Letterboxing to 224 px for the CNN and 640 px for the YOLO models.

### 3. Stage 2: Fabric classification (CNN)
- EfficientNet-B3 backbone with one fabric head and three condition heads (stain, hole, pilling).
- Training runs in three phases: head only, then blocks 6–7 unfrozen, then full fine-tuning.
- Focal loss (γ = 2, α = 0.25) for the fabric head.
- Augmentation: RandAugment, CutPaste and synthetic stain injection.

### 4. Stage 3: Non-textile component detection
- YOLO-World (open-vocabulary, zero-shot) finds zippers, buttons, metal accessories, sequins, patches, embroidery and logos.
- A **Textile Purity Factor (TPF)** is computed from how much of the garment these components cover.

### 5. Stage 4: Defect detection
- YOLOv8-m is trained for 150 epochs on the annotated close-ups and evaluated with mAP50, mAP50-95, precision and recall.
- For whole garments, the Stage-2 condition heads add stain, hole and pilling detections, localised with class activation maps (CAM).

### 6. Stage 5: Fabric-Context Confidence Modulation (FCCM)
- **Strategy A:** if the fabric is confidently denim, detection thresholds are raised.
- **Strategy D:** rules remove intentional "defects" from the defect list:
  - distressing near seams
  - wash treatments
  - symmetric fashion rips

### 7. Stage 6: Severity scoring
- S = 0.30·area + 0.25·defect type + 0.15·log(1 + count) + 0.20·material sensitivity + 0.10·position on the garment
- S maps to a severity tier.

### 8. Stage 7: Decision engine
- The outputs of stages 1–6 are combined into a 16-feature vector per garment.
- An XGBoost classifier trained on set B predicts the category. Its probabilities are softened with temperature scaling (T = 1.3).
- A safety gate returns **Reject** when severity ≥ 0.80 or TPF < 0.50.
- Items whose top score is below 0.60 are sent to human review.
- SHAP values explain each decision.

### 9. Evaluation
- On the held-out set C:
  - fabric classification report and confusion matrix
  - YOLO defect detection metrics
  - decision-engine accuracy, balanced accuracy and macro-F1
- The decision engine is compared with two baselines: always predicting the majority class, and using the severity tier alone.

### 10. Deployment and demo
- The trained models are packaged as `DATRACS_artifacts.zip`.
- A Gradio web app takes an uploaded garment or fabric photo. It shows:
  - boxes around detections
  - category scores and fabric prediction
  - a written stage-by-stage explanation
  - a SHAP chart

## Project structure

| Path | Purpose |
|---|---|
| [src/datracs.py](src/datracs.py) | All seven pipeline stages, training and inference code |
| [scripts/prepare_defect_dataset.py](scripts/prepare_defect_dataset.py) | Converts LabelImg annotations to a YOLO dataset |
| [scripts/build_notebook.py](scripts/build_notebook.py) | Generates `DATRACS_pipeline.ipynb` for Colab |
| `data/defects_yolo/` | YOLO-format defect dataset (train/val/test + `data.yaml`) |

## How to run
1. Run `python scripts/prepare_defect_dataset.py` to build `data/defects_yolo.zip`.
2. Run `python scripts/build_notebook.py` to generate `DATRACS_pipeline.ipynb`.
3. Open the notebook in Google Colab with a T4 GPU and upload `defects_yolo.zip`.
4. Choose **Run All**.
   - A full run takes about 45–60 minutes.
   - Set `PAPER_SCHEDULE = True` to use the full 20/30/10-epoch training schedule.
   - Set `SMOKE = True` for a quick test run.

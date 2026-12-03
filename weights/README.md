# Trained weights

Trained model weights from the Kaggle runs. Copied from the local `runs/` folders, which are not pushed.

| File | Stage | Model | Run | Notes |
|---|---|---|---|---|
| `v3/stage2_fabric_effb3_plain.pt` | 2 – fabric | EfficientNet-B3, 512 px | v3 (`notebook41226f7a62`) | Variant used by the v3 pipeline; test acc 0.621, macro-F1 0.429 |
| `v3/stage2_fabric_effb3_enhanced.pt` | 2 – fabric | EfficientNet-B3, 512 px, enhanced input | v3 | Ablation variant, not chosen |
| `v3/stage4_defects_yolov8s_best.pt` | 4 – defects | YOLOv8-s, 640 px, 80 epochs | v3 | Test mAP50 0.478 |
| `v2/stage2_fabric_effb3.pt` | 2 – fabric | EfficientNet-B3 | v2 (`notebook6ceecc0337`) | Test acc 0.59 |
| `v2/stage4_defects_yolov8m_best.pt` | 4 – defects | YOLOv8-m, 640 px, 150 epochs | v2 | |

These stages have no trained weights:

- Stage 3 (non-textile components) uses the stock pretrained `yolov8s-worldv2.pt`, which Ultralytics downloads automatically.
- Stages 5 (FCCM) and 6 (severity formula) do not train a model.
- The Stage 7 XGBoost model is `decision_xgb.json`, which is not included here.

Loading the Stage 4 detector:

```python
from ultralytics import YOLO
model = YOLO("weights/v3/stage4_defects_yolov8s_best.pt")
```

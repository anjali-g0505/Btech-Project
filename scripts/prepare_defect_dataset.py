"""Convert the LabelImg (Pascal VOC) defect annotations into a YOLO dataset zip.

- Applies EXIF orientation (LabelImg annotated the upright image) and strips EXIF,
  so the pixels on disk match the box coordinates.
- Downscales to a max side of 1280 px (YOLO coords are normalised, so boxes are unaffected).
- Stratified 80/10/10 split by each image's dominant defect class.
- Images without an XML are kept as background (negative) samples in train.

Usage:  python scripts/prepare_defect_dataset.py
Output: data/defects_yolo.zip  -> upload to Colab (right-click > "Upload to Colab")
"""
import os
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageOps

SRC = Path(r"C:\Projects\Comp_Vision\BTech_Project\RealTimeObjectDetection-main\Tensorflow\workspace\images\collected_Images")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "defects_yolo"
CLASSES = ["hole", "horizontal", "vertical", "line"]
MAX_SIDE = 640  # YOLO trains at imgsz=640, so larger images add nothing
SEED = 42


def parse(xml_path):
    r = ET.parse(xml_path).getroot()
    w, h = int(r.find("size/width").text), int(r.find("size/height").text)
    boxes = []
    for o in r.findall("object"):
        name = o.find("name").text.strip().lower()
        b = [float(o.find(f"bndbox/{k}").text) for k in ("xmin", "ymin", "xmax", "ymax")]
        x0, y0, x1, y1 = max(0, b[0]), max(0, b[1]), min(w, b[2]), min(h, b[3])
        boxes.append((CLASSES.index(name), (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h))
    return (w, h), boxes


def main():
    random.seed(SEED)
    if OUT.exists():
        shutil.rmtree(OUT)
    items = []
    for jpg in sorted(SRC.glob("*.jpg")):
        xml = jpg.with_suffix(".xml")
        size, boxes = parse(xml) if xml.exists() else (None, [])
        items.append((jpg, size, boxes))

    by_cls = defaultdict(list)
    for it in items:
        key = Counter(b[0] for b in it[2]).most_common(1)[0][0] if it[2] else -1
        by_cls[key].append(it)

    split = {}
    for key, group in by_cls.items():
        random.shuffle(group)
        n = len(group)
        n_val = max(1, round(n * 0.1)) if key != -1 else 0
        n_test = max(1, round(n * 0.1)) if key != -1 else 0
        for i, it in enumerate(group):
            split[it[0]] = "val" if i < n_val else "test" if i < n_val + n_test else "train"

    stats = Counter()
    for jpg, size, boxes in items:
        s = split[jpg]
        im = ImageOps.exif_transpose(Image.open(jpg)).convert("RGB")
        if size is not None:
            assert im.size == size, f"{jpg.name}: image {im.size} != xml {size}"
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        stem = jpg.stem.replace(" ", "_").replace("(", "_").replace(")", "")
        (OUT / "images" / s).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / s).mkdir(parents=True, exist_ok=True)
        im.save(OUT / "images" / s / f"{stem}.jpg", quality=92)
        (OUT / "labels" / s / f"{stem}.txt").write_text(
            "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in boxes))
        stats[s] += 1
        for b in boxes:
            stats[f"{s}/{CLASSES[b[0]]}"] += 1

    (OUT / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\n"
        f"names: {dict(enumerate(CLASSES))}\n")
    zip_path = shutil.make_archive(str(OUT), "zip", OUT)
    print(dict(sorted(stats.items())))
    print("wrote", zip_path, f"{os.path.getsize(zip_path) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

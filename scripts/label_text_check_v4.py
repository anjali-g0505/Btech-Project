"""DATRACS v4 label-text check: does the fabric head read the composition printed on the brand label?

    python scripts/label_text_check_v4.py            best run (validation fabric macro-F1)
    python scripts/label_text_check_v4.py --run r512

Evaluates the run on test C three ways: brand images as they are, text regions blanked (EasyOCR detection, boxes filled
with the surrounding median colour), and without any brand view. Writes results/v4/label_text_check.json.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_stage2_v4 as T  # noqa: E402

D = T.D


def best_run():
    runs = {}
    for p in (T.REPO / "results" / "v4").glob("*/metrics.json"):
        m = json.loads(p.read_text())
        if not m["run"].startswith("smoke"):
            runs[m["run"]] = m["val"]["all"]["fabric_macro_f1"]
    return max(runs, key=runs.get)


def blank_brand_images(rows):
    """data/zenodo_v4/cache/brand -> cache/brand_notext for the given rows. Returns text-box statistics."""
    import easyocr
    out_dir = T.OUT / "cache" / "brand_notext"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_path = out_dir / "stats.json"
    stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    todo = [r for r in rows if r["brand"] and not ((out_dir / Path(r["brand"]).name).exists()
                                                   and r["item_id"] in stats)]
    if not todo:
        return stats
    reader = easyocr.Reader(["en"], recognizer=False, gpu=True, model_storage_directory=str(T.REPO / "runs" / "easyocr"))
    t0 = time.time()
    for i, r in enumerate(todo, start=1):
        img = np.array(Image.open(r["brand"]).convert("RGB"))
        horiz, free = reader.detect(img)
        boxes = [(x0, y0, x1, y1) for x0, x1, y0, y1 in horiz[0]]
        boxes += [(min(p[0] for p in q), min(p[1] for p in q), max(p[0] for p in q), max(p[1] for p in q))
                  for q in free[0]]
        out = D.blank_text_regions(img, boxes)
        tmp = out_dir / (Path(r["brand"]).name + ".tmp")
        Image.fromarray(out).save(tmp, format="JPEG", quality=95)
        os.replace(tmp, out_dir / Path(r["brand"]).name)
        stats[r["item_id"]] = len(boxes)
        if i % 500 == 0:
            T.log(f"  text detection {i}/{len(todo)} ({i / (time.time() - t0):.1f}/s)")
            stats_path.write_text(json.dumps(stats))
    stats_path.write_text(json.dumps(stats))
    return stats


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    run = a.run or best_run()
    m = json.loads((T.REPO / "results" / "v4" / run / "metrics.json").read_text())
    rows = T.load_rows(m["resolution"])["C"]
    stats = blank_brand_images(rows)
    blanked = [{**r, "brand": str(T.OUT / "cache" / "brand_notext" / Path(r["brand"]).name) if r["brand"] else ""}
               for r in rows]
    model = D.build_fabric_net_v4(pretrained=False).to("cuda", memory_format=torch.channels_last)
    model.load_state_dict(torch.load(T.REPO / "runs" / "v4" / run / "best.pt", map_location="cuda"))
    batch = min(m["micro_batch"], 16)
    hb = np.array([bool(r["brand"]) for r in rows])
    out = {"run": run, "n_test": len(rows), "n_with_brand": int(hb.sum()),
           "mean_text_boxes_per_brand_image": float(np.mean(list(stats.values()))) if stats else None,
           "share_with_text": float(np.mean([v > 0 for v in stats.values()])) if stats else None}
    for name, rr, mode in [("as_is", rows, "five"), ("text_blanked", blanked, "five"), ("no_brand_view", rows, "none")]:
        pred = T.evaluate(model, rr, batch, a.workers, mode)
        res = {"all_test": D.metrics_v4(pred)[0], "garments_with_brand_photo": D.metrics_v4(pred, mask=hb)[0]}
        out[name] = res
        T.log(f"{name}: acc {res['all_test']['fabric_acc']:.4f} macro-F1 {res['all_test']['fabric_macro_f1']:.4f}")
    (T.REPO / "results" / "v4" / "label_text_check.json").write_text(json.dumps(out, indent=2))
    T.log("DONE")


if __name__ == "__main__":
    main()

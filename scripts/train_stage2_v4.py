"""Train and evaluate the DATRACS v4 Stage-2 network (two views, one shared EfficientNet-B3).

    python scripts/train_stage2_v4.py --run r512  --res 512
    python scripts/train_stage2_v4.py --run r1024 --res 1024
    python scripts/train_stage2_v4.py --run rfull --res full
    python scripts/train_stage2_v4.py --run smoke --res 512 --limit 200 --epochs 1 1 1

Re-running the same command resumes from runs/v4/<run>/last.pt. Weights stay in runs/v4/<run>/ (never committed);
metrics, history, reports and confusion matrices go to results/v4/<run>/.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
import datracs_v4 as D  # noqa: E402

OUT = REPO / "data" / "zenodo_v4"
EFFECTIVE_BATCH = 32
LRS = (1e-3, 1e-4, 5e-5)  # v3: heads -> + blocks 6-7 -> everything
PATIENCE = 3


def log(msg):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}", flush=True)


def save_atomic(obj, path):
    import torch
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------- data
def load_rows(res, brand_dir="brand"):
    """{part: rows} for the garments whose images are cached."""
    key = {"512": "g512", "1024": "g1024", "full": "gfull"}[res]
    df = pd.read_csv(OUT / "manifest.csv", keep_default_na=False)
    df = df.merge(pd.read_csv(OUT / "split.csv")[["item_id", "part"]], on="item_id")
    gdir, bdir = OUT / "cache" / key, OUT / "cache" / brand_dir
    have_g, have_b = set(os.listdir(gdir)), set(os.listdir(bdir))
    parts, missing = {}, 0
    soft_cols = [f"soft_{c}" for c in D.FIBRE_CLASSES]
    for r in df.to_dict("records"):
        fn = f"{r['item_id']}.jpg"
        if fn not in have_g:
            missing += 1
            continue
        soft = None if r[soft_cols[0]] == "" else [float(r[c]) for c in soft_cols]
        parts.setdefault(r["part"], []).append({
            "item_id": r["item_id"], "garment": str(gdir / fn), "brand": str(bdir / fn) if fn in have_b else "",
            "soft": soft, "hard": D.FABRIC_CLASSES.index(r["fabric"]) if r["fabric"] else -1,
            "stain": int(r["stain_lvl"]), "hole": int(r["hole_lvl"]), "pilling": int(r["pill_lvl"]),
            "condition": int(r["cond_lvl"])})
    log(f"rows: { {k: len(v) for k, v in parts.items()} }; garments without a cached image: {missing}")
    return parts


class EpochSampler:
    """Weighted sampling with replacement; the draw depends only on (seed, epoch), so a resumed run repeats it."""

    def __init__(self, weights, n, seed):
        self.w, self.n, self.seed, self.epoch = np.asarray(weights, float) / np.sum(weights), n, seed, 0

    def __len__(self):
        return self.n

    def __iter__(self):
        rng = np.random.default_rng([self.seed, self.epoch])
        return iter(rng.choice(len(self.w), self.n, replace=True, p=self.w).tolist())


def balance(rows):
    """(sampling weight per row, loss weight per fibre class). Sampling: sqrt-inverse frequency of the dominant fibre.
    Loss: the other sqrt of the inverse frequency, mean 1 over the sampled rows, capped at 5."""
    dom = np.array([-1 if r["soft"] is None else int(np.argmax(r["soft"])) for r in rows])
    cnt = np.bincount(dom[dom >= 0], minlength=len(D.FIBRE_CLASSES)).astype(float)
    w = 1 / np.sqrt(np.maximum(cnt, 1))
    row_w = np.where(dom >= 0, w[np.maximum(dom, 0)], w[int(cnt.argmax())])
    share = cnt * w / (cnt * w).sum()
    cls_w = np.minimum(w / (share * w).sum(), 5.0)
    log("dominant fibre counts / sampled share / loss weight: " + ", ".join(
        f"{c} {int(n)} / {s:.1%} / {lw:.2f}" for c, n, s, lw in zip(D.FIBRE_CLASSES, cnt, share, cls_w)))
    return row_w, cls_w


def make_loader(ds, batch, workers, sampler=None):
    import torch
    return torch.utils.data.DataLoader(
        ds, batch_size=batch, sampler=sampler, shuffle=False, num_workers=workers, pin_memory=True,
        collate_fn=D.collate_two_view, persistent_workers=workers > 0 and sampler is not None,
        drop_last=sampler is not None and len(ds) > batch, prefetch_factor=2 if workers else None,
        worker_init_fn=worker_init)


def worker_init(_):
    import cv2
    cv2.setNumThreads(1)


# ---------------------------------------------------------------------------------------------- training
def loss_fn(out, soft, soft_ok, y, cls_w):
    import torch.nn.functional as F
    loss = D.soft_ce(out["fabric"], soft, soft_ok, cls_w)
    for j, k in enumerate(D.V4_COND + ["condition"], start=1):
        if (y[:, j] >= 0).any():
            loss = loss + 0.5 * F.cross_entropy(out[k].float(), y[:, j], ignore_index=-1)
    return loss


def probe_micro_batch(res, device):
    """Largest micro-batch (<= 32) that trains with everything unfrozen at the largest input size, in dedicated GPU
    memory only (the memory fraction makes Windows raise out-of-memory instead of spilling into shared memory).
    Order: smaller batches first, gradient checkpointing only if a batch of 4 does not fit."""
    import torch
    side = {"512": (512, 512), "1024": (1024, 1024), "full": (1920, 1920)}[res]
    for ckpt in (False, True):
        for mb in ([32, 16, 8, 4] if not ckpt else [8, 4, 2]):
            ok = False
            model = opt = None
            try:
                model = D.build_fabric_net_v4(pretrained=False, grad_ckpt=ckpt).to(device)
                model.train(); D.bn_eval_v4(model)
                opt = torch.optim.AdamW(model.parameters(), lr=1e-6)
                for _ in range(2):
                    g = torch.randn(mb, 3, *side, device=device)
                    b = torch.randn(mb, 3, D.BRAND_CROP, D.BRAND_CROP, device=device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = model(g, b, torch.ones(mb, device=device))
                        loss = sum(v.float().mean() for v in out.values())
                    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
                ok = True
            except torch.cuda.OutOfMemoryError:
                pass
            peak = torch.cuda.max_memory_allocated() / 2**30
            del model, opt
            g = b = out = loss = None
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            log(f"probe {res}: micro-batch {mb} checkpointing {ckpt} -> {'ok' if ok else 'OOM'} (peak {peak:.1f} GB)")
            if ok:
                return mb, ckpt
    raise SystemExit("no micro-batch fits in GPU memory")


def train(a, parts, run_dir, res_dir):
    import torch
    device = torch.device("cuda")
    last, best_path, cfg_path = run_dir / "last.pt", run_dir / "best.pt", run_dir / "config.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
    else:
        mb, ckpt = probe_micro_batch(a.res, device)
        cfg = {"micro_batch": mb, "grad_checkpointing": ckpt, "accumulation": EFFECTIVE_BATCH // mb}
        cfg_path.write_text(json.dumps(cfg))
    mb, accum = cfg["micro_batch"], cfg["accumulation"]
    log(f"config {cfg}")
    D.seed_everything(a.seed)
    model = D.build_fabric_net_v4(pretrained=True, grad_ckpt=cfg["grad_checkpointing"])
    model = model.to(device, memory_format=torch.channels_last)
    tr, va = parts["A_train"], parts["A_val"]
    row_w, cls_w = balance(tr)
    cls_w = torch.tensor(cls_w, dtype=torch.float32, device=device)
    sampler = EpochSampler(row_w, len(tr), a.seed)
    tl = make_loader(D.TwoViewDataset(tr, True, "train"), mb, a.workers, sampler)
    vl = make_loader(D.TwoViewDataset(va, False, "five"), min(mb, 16), max(2, a.workers // 2))
    steps = max(1, len(tl) // accum)  # optimiser steps per epoch; a last incomplete accumulation group is dropped
    st = {"phase": 1, "epoch_in_phase": 0, "epoch": 0, "best": -1.0, "bad": 0, "seconds": 0.0, "history": []}
    ck = None
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        st = ck["state"]
        log(f"resumed after epoch {st['epoch']} (phase {st['phase']}, best val macro-F1 {st['best']:.4f})")
    while st["phase"] <= 3:
        phase, n_ep = st["phase"], a.epochs[st["phase"] - 1]
        D.set_trainable_v4(model, phase)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=LRS[phase - 1], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_ep * steps))
        if ck is not None and st["epoch_in_phase"] > 0:
            opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        ck = None
        while st["epoch_in_phase"] < n_ep and st["bad"] < PATIENCE:
            t0, tot, n = time.time(), 0.0, 0
            sampler.epoch = st["epoch"]
            torch.manual_seed(a.seed + 1000 + st["epoch"])
            model.train(); D.bn_eval_v4(model)
            opt.zero_grad(set_to_none=True)
            for i, bt in enumerate(tl):
                if i >= steps * accum:
                    break
                g = bt["g"].to(device, non_blocking=True, memory_format=torch.channels_last)
                b = bt["b"].to(device, non_blocking=True)
                hb = bt["has_b"].to(device)
                hb = hb * (torch.rand_like(hb) >= D.BRANCH_DROPOUT)  # branch dropout of the brand view
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(g, b, hb)
                loss = loss_fn(out, bt["soft"].to(device), bt["soft_ok"].to(device), bt["y"].to(device), cls_w)
                (loss / accum).backward()
                tot += loss.detach() * len(hb); n += len(hb)
                if (i + 1) % accum == 0:
                    torch.nn.utils.clip_grad_norm_(params, 5.0)
                    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                if (i + 1) % (100 * accum) == 0:
                    log(f"  phase {phase} epoch {st['epoch'] + 1} step {(i + 1) // accum}/{steps} "
                        f"loss {float(tot) / n:.4f} ({n / (time.time() - t0):.0f} img/s)")
            train_loss = float(tot) / max(n, 1)
            if not np.isfinite(train_loss):
                raise RuntimeError("training loss is not finite")
            t1 = time.time()
            m, _ = D.metrics_v4(D.predict_v4(model, vl, device))
            f1 = m.get("fabric_macro_f1", 0.0)
            st["epoch"] += 1; st["epoch_in_phase"] += 1; st["seconds"] += time.time() - t0
            st["history"].append({"epoch": st["epoch"], "phase": phase, "train_loss": train_loss,
                                  **{k: v for k, v in m.items() if not isinstance(v, dict)},
                                  "train_s": round(t1 - t0), "val_s": round(time.time() - t1)})
            improved = f1 > st["best"]
            if improved:
                st["best"], st["bad"], st["best_epoch"] = f1, 0, st["epoch"]
                save_atomic(model.state_dict(), best_path)
            else:
                st["bad"] += 1
            save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                         "state": st}, last)
            pd.DataFrame(st["history"]).to_csv(res_dir / "history.csv", index=False)
            log(f"epoch {st['epoch']} (phase {phase}) loss {train_loss:.4f} val acc {m.get('fabric_acc', 0):.4f} "
                f"macro-F1 {f1:.4f} stain {m.get('stain_auc', 0):.3f} hole {m.get('hole_auc', 0):.3f} "
                f"pilling {m.get('pilling_auc', 0):.3f} cond-MAE {m.get('condition_mae', 0):.3f} "
                f"({time.time() - t0:.0f}s){'  * best' if improved else ''}")
            if a.stop_after_epoch and st["epoch"] >= a.stop_after_epoch:
                log("stopping on request (--stop-after-epoch)")
                raise SystemExit(0)
        # next phase starts from the best weights so far, with a fresh patience counter
        log(f"phase {phase} finished after {st['epoch_in_phase']} epochs")
        model.load_state_dict(torch.load(best_path, map_location=device))
        st["phase"] += 1; st["epoch_in_phase"] = 0; st["bad"] = 0
        save_atomic({"model": model.state_dict(), "opt": None, "sched": None, "state": st}, last)
    return model, st, cfg


# ---------------------------------------------------------------------------------------------- evaluation
def evaluate(model, rows, batch, workers, brand_mode="five"):
    import torch
    dl = make_loader(D.TwoViewDataset(rows, False, brand_mode), batch, workers)
    return D.predict_v4(model, dl, torch.device("cuda"), log=log)


def full_eval(model, rows, tag, batch, workers, res_dir, run_dir):
    """All / with-brand / without-brand metrics, report + confusion matrix files, predictions saved in runs/."""
    pred = evaluate(model, rows, batch, workers)
    np.savez_compressed(run_dir / f"pred_{tag}.npz", item_id=np.array([r["item_id"] for r in rows]), **pred)
    res, extra = D.metrics_v4(pred)
    D.save_eval_outputs(res_dir, tag, res, extra)
    hb = pred["has_b"] > 0
    out = {"all": res, "with_brand_view": D.metrics_v4(pred, mask=hb)[0],
           "without_brand_view": D.metrics_v4(pred, mask=~hb)[0]}
    log(f"{tag}: acc {res.get('fabric_acc', 0):.4f} macro-F1 {res.get('fabric_macro_f1', 0):.4f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--res", choices=["512", "1024", "full"], required=True)
    ap.add_argument("--epochs", type=int, nargs=3, default=[3, 8, 4])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: use this many garments of each part")
    ap.add_argument("--stop-after-epoch", type=int, default=None, help="exit after this epoch (to test resuming)")
    a = ap.parse_args()
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU")
    torch.cuda.set_per_process_memory_fraction(0.88)
    torch.backends.cudnn.benchmark = a.res != "full"  # constant input sizes only
    run_dir, res_dir = REPO / "runs" / "v4" / a.run, REPO / "results" / "v4" / a.run
    run_dir.mkdir(parents=True, exist_ok=True); res_dir.mkdir(parents=True, exist_ok=True)
    parts = load_rows(a.res)
    if a.limit:
        rng = np.random.default_rng(a.seed)
        parts = {k: [v[i] for i in rng.permutation(len(v))[:a.limit]] for k, v in parts.items()}
    log(f"run {a.run}: {a}")
    model, st, cfg = train(a, parts, run_dir, res_dir)
    batch = min(cfg["micro_batch"], 16)
    metrics = {"run": a.run, "resolution": a.res, "seed": a.seed, "epochs_planned": a.epochs,
               "epochs_run": st["epoch"], "best_epoch": st["best_epoch"], "train_hours": round(st["seconds"] / 3600, 3),
               **cfg, "n": {k: len(v) for k, v in parts.items()},
               "val": full_eval(model, parts["A_val"], "val", batch, a.workers, res_dir, run_dir),
               "test": full_eval(model, parts["C"], "test", batch, a.workers, res_dir, run_dir)}
    (res_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log("DONE")


if __name__ == "__main__":
    main()

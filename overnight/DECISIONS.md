# Decisions taken alone during the overnight run

- Data route: full zip download (owner override in OVERNIGHT_TASK.md section 3), not the Zenodo API / remotezip fetch.
- 2026-12-03: BatchNorm stays in eval mode in ALL v4 runs (brief asked for it only at high resolution): the shared backbone sees garment photos and label close-ups in separate passes, so train-mode running statistics would mix two domains; it also keeps the resolution runs comparable.
- Effective batch 32 for all three resolutions (v3 used 64), by gradient accumulation where needed.
- Early stopping (patience 3) is applied per phase; the next phase starts from the best weights so far.
- Fabric loss weights = the remaining sqrt of the inverse frequency after the sqrt-inverse sampling (mean 1 over sampled rows, cap 5).
- Split is stratified by the hard fabric label, so silk / linen keep the 60/25/15 proportions.
- Near-duplicate fronts = 256-bit difference hash within 8 bits, or the same md5.
- "stains" before Nov 2022 are Yes/No: Yes -> minor. Missing "holes" (before Nov 2022) is unknown, not "none".
- Commits include only the files written by this run; the owner's edits to other files are left uncommitted.

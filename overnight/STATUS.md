STATUS: IN PROGRESS
Last updated: 2026-12-03 14:25
Done:
- GPU check: RTX 4090, torch 2.11.0+cu128, cuda available = True.
- Code written (not yet run): src/datracs_v4.py, scripts/prepare_zenodo_v4.py, scripts/train_stage2_v4.py, scripts/label_text_check_v4.py.
Running:
- zip download, PID 15536 (child 16788), log overnight/logs/download.log, status data/zenodo_v4/download_status.txt
  (the PC was off from 2026-12-02 18:45 to 2026-12-03 14:17, so it restarted from 0).
- pip install of core packages, PID 32760, log runs/v4/logs/pip1.log
Next: install rembg (--no-deps) + easyocr (--no-deps), test the code on synthetic data, then wait for the zip.
Notes:

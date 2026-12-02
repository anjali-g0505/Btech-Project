"""Checks a Kaggle notebook run and downloads its log + output files (read-only; never uploads anything).

Uses the new-style Kaggle API token in ~/.kaggle/access_token as a bearer token (the kaggle CLI that installs on
Python 3.9 only understands the legacy kaggle.json).

Usage:
  python scripts/kaggle_fetch.py status [slug]
  python scripts/kaggle_fetch.py fetch  [slug] [out_dir]    # default out_dir: runs/<slug>
"""
import json
import sys
from pathlib import Path

import requests

USER = "ag0505"
DEFAULT_SLUG = "notebook6ceecc0337"
API = "https://www.kaggle.com/api/v1"
ROOT = Path(__file__).resolve().parents[1]


def _headers():
    token = (Path.home() / ".kaggle" / "access_token").read_text().strip()
    return {"Authorization": f"Bearer {token}"}


def status(slug):
    r = requests.get(f"{API}/kernels/status", params={"userName": USER, "kernelSlug": slug}, headers=_headers(),
                     timeout=60)
    r.raise_for_status()
    return r.json()


def fetch(slug, out_dir):
    r = requests.get(f"{API}/kernels/output", params={"userName": USER, "kernelSlug": slug}, headers=_headers(),
                     timeout=120)
    r.raise_for_status()
    res = r.json()
    out_dir.mkdir(parents=True, exist_ok=True)
    if res.get("log"):
        log = json.loads(res["log"])
        (out_dir / "log.txt").write_text("".join(f"{e.get('time', 0):9.1f}s  {e.get('data', '')}" for e in log),
                                         encoding="utf-8")
        print(f"  log: {len(log)} entries -> {out_dir / 'log.txt'}")
    for f in res.get("files", []):
        dst = out_dir / f["fileName"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(f["url"], stream=True, timeout=600) as d:
            d.raise_for_status()
            with open(dst, "wb") as fh:
                for chunk in d.iter_content(1 << 20):
                    fh.write(chunk)
        print(f"  {f['fileName']} ({dst.stat().st_size / 1e6:.1f} MB)")
    if not res.get("log") and not res.get("files"):
        print("  nothing to download yet (Kaggle only serves log + outputs after a run has finished)")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    slug = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_SLUG
    if cmd == "status":
        print(slug, status(slug))
    elif cmd == "fetch":
        fetch(slug, Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "runs" / slug)
    else:
        sys.exit(__doc__)

"""
Download Karamanlis et al. 2024 sessions from the openretina Hugging Face mirror
and verify every file against the SHA-256 the mirror publishes.

Source : https://huggingface.co/datasets/open-retina/open-retina
         gollisch_lab/karamanlis_2024/sessions/
Original: Karamanlis D, Gollisch T (2023), G-Node, doi:10.12751/g-node.ejk8kx
License: CC-BY-SA 4.0

Usage:
    python scripts/download_karamanlis.py [marmoset|mouse|all]
"""

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

REPO = "https://huggingface.co/datasets/open-retina/open-retina"
API = "https://huggingface.co/api/datasets/open-retina/open-retina/tree/main/gollisch_lab/karamanlis_2024/sessions"
OUT = Path("data/karamanlis_2024/raw")


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    OUT.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(API, timeout=60) as r:
        listing = [f for f in json.load(r) if f["type"] == "file"]
    if which != "all":
        listing = [f for f in listing if which in f["path"]]

    total = sum(f["lfs"]["size"] for f in listing)
    print(f"{len(listing)} sessions, {total / 1e9:.2f} GB", flush=True)

    for f in listing:
        name = Path(f["path"]).name
        dest = OUT / name
        expected = f["lfs"]["oid"]

        if dest.exists() and dest.stat().st_size == f["lfs"]["size"] and sha256(dest) == expected:
            print(f"  ok (cached)  {name}", flush=True)
            continue

        t0 = time.time()
        url = f"{REPO}/resolve/main/{f['path']}"
        req = urllib.request.Request(url, headers={"User-Agent": "realretina-downloader"})
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
            while block := r.read(1 << 22):
                fh.write(block)

        got = sha256(tmp)
        if got != expected:
            tmp.unlink()
            sys.exit(f"CHECKSUM MISMATCH {name}\n  expected {expected}\n  got      {got}")
        tmp.replace(dest)
        mb = dest.stat().st_size / 1e6
        print(f"  verified     {name}  {mb:.0f} MB in {time.time() - t0:.0f}s", flush=True)

    print("all sessions downloaded and checksum-verified", flush=True)


if __name__ == "__main__":
    main()

"""
Download files from the openretina Hugging Face mirror and verify each against
the SHA-256 the mirror publishes.

Usage:
    python scripts/download_hf.py <repo-subdirectory> <out-dir> [name-substring ...]

Example (Sridhar et al. 2025 marmoset natural movie, without the full-resolution
stimuli and STAs):
    python scripts/download_hf.py gollisch_lab/sridhar_2025/marmoset/natural_movie \\
        data/sridhar_2025/raw fixations responses stimuli_padded_4
"""

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

REPO = "https://huggingface.co/datasets/open-retina/open-retina"
API = "https://huggingface.co/api/datasets/open-retina/open-retina/tree/main/"


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    subdir, out = sys.argv[1].strip("/"), Path(sys.argv[2])
    wanted = sys.argv[3:]
    out.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(API + subdir, timeout=60) as r:
        files = [f for f in json.load(r) if f["type"] == "file"]
    if wanted:
        files = [f for f in files if any(Path(f["path"]).stem == w or w in Path(f["path"]).name for w in wanted)]
    print(f"{len(files)} files, {sum(f['lfs']['size'] for f in files) / 1e9:.2f} GB", flush=True)

    for f in files:
        dest = out / Path(f["path"]).name
        size, expected = f["lfs"]["size"], f["lfs"]["oid"]
        if dest.exists() and dest.stat().st_size == size and sha256(dest) == expected:
            print(f"  ok (cached)  {dest.name}", flush=True)
            continue
        t0 = time.time()
        tmp = dest.with_suffix(dest.suffix + ".part")
        req = urllib.request.Request(f"{REPO}/resolve/main/{f['path']}", headers={"User-Agent": "realretina"})
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as fh:
            while block := r.read(1 << 22):
                fh.write(block)
        got = sha256(tmp)
        if got != expected:
            tmp.unlink()
            sys.exit(f"CHECKSUM MISMATCH {dest.name}: expected {expected}, got {got}")
        tmp.replace(dest)
        print(f"  verified     {dest.name}  {size / 1e6:.0f} MB in {time.time() - t0:.0f}s", flush=True)
    print("all files downloaded and checksum-verified", flush=True)


if __name__ == "__main__":
    main()

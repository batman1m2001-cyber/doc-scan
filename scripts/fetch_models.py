"""Download the models into data/models/ (standard library only).

    python scripts/fetch_models.py                                  # from the GitHub release
    python scripts/fetch_models.py --zip doc-scan-models-v2.zip     # a zip you downloaded yourself

The zip's SHA256 is pinned below, so a corrupted or altered file is refused.
A proxy is taken from HTTPS_PROXY as usual.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/batman1m2001-cyber/doc-scan/releases/download/models-v2/doc-scan-models-v2.zip"
SHA256 = "1c750add332a3db547db7d0199ac0fdfcf04691e9d642d8c669d41a362bb42ba"
DEST = Path(__file__).resolve().parents[1] / "data" / "models"


def download(url: str, to: Path) -> None:
    with urllib.request.urlopen(url) as r, open(to, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                sys.stderr.write(f"\r{done / 1e6:6.1f} / {total / 1e6:.1f} MB")
        sys.stderr.write("\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", type=Path, help="use this zip instead of downloading")
    ap.add_argument("--dest", type=Path, default=DEST)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        zpath = a.zip
        if zpath is None:
            zpath = Path(tmp) / "models.zip"
            sys.stderr.write(f"downloading {URL}\n")
            download(URL, zpath)
        digest = sha256(zpath)
        if digest != SHA256:
            sys.stderr.write(f"SHA256 mismatch: got {digest}, expected {SHA256}. Not installed.\n")
            return 1
        staged = Path(tmp) / "models"
        with zipfile.ZipFile(zpath) as z:
            for name in z.namelist():  # refuse paths that would escape the folder
                if name.startswith("/") or ".." in Path(name).parts:
                    sys.stderr.write(f"unsafe path in zip: {name}\n")
                    return 1
            z.extractall(staged)
        a.dest.mkdir(parents=True, exist_ok=True)
        for item in staged.iterdir():
            target = a.dest / item.name
            if target.is_dir():
                shutil.rmtree(target)
            shutil.move(str(item), target)
    sys.stderr.write(f"models installed in {a.dest}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

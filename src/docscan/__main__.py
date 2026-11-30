"""CLI:  python -m docscan INPUT [-o OUT_DIR] [--vis]

Writes OUT_DIR/<name>.json (boxes, text, scores per page) and OUT_DIR/<name>.txt (plain text)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from .common import count_pages, load_pages
from .pipeline import Config, OCRPipeline


def draw(img: np.ndarray, page) -> np.ndarray:
    vis = img.copy()
    for w in page.words:
        color = (0, 0, 255) if w.engine == "vietocr" else (255, 0, 0)
        cv2.polylines(vis, [np.array(w.box, np.int32)], True, color, 2)
    return vis


def main():
    ap = argparse.ArgumentParser(prog="docscan", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="PDF or image")
    ap.add_argument("-o", "--out", type=Path, default=Path("output"))
    ap.add_argument("--dpi", type=int, default=200, help="PDF render DPI")
    ap.add_argument("--det", default="det_tiny.onnx", help="detection model file in models/")
    ap.add_argument("--no-vietocr", action="store_true", help="Paddle recognizer only (no Vietnamese tones!)")
    ap.add_argument("--no-doc-ori", action="store_true", help="skip page 0/90/180/270 classification")
    ap.add_argument("--textline-ori", action="store_true", help="fix upside-down lines (slower)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--vis", action="store_true", help="also save page images with boxes")
    ap.add_argument("-q", "--quiet", action="store_true", help="no progress bars / per-page stats")
    a = ap.parse_args()

    t = time.perf_counter()
    ocr = OCRPipeline(Config(det_model=a.det, use_vietocr=not a.no_vietocr, use_doc_orientation=not a.no_doc_ori,
                             use_textline_orientation=a.textline_ori, threads=a.threads))
    print(f"models loaded in {time.perf_counter() - t:.2f}s")

    a.out.mkdir(parents=True, exist_ok=True)
    pages, text = [], []
    total = count_pages(a.input)
    page_bar = tqdm(total=total, desc="pages", unit="page", disable=a.quiet, position=0)
    line_bar = tqdm(total=0, desc="  lines", unit="line", disable=a.quiet, position=1, leave=False)

    def on_progress(stage: str, done: int, n: int) -> None:
        line_bar.set_description_str(f"  {stage}", refresh=False)
        if stage == "recognition":
            line_bar.total = n  # long lines are split into pieces, so the total can grow
            line_bar.n = done
        line_bar.refresh()

    for n, img in enumerate(load_pages(a.input, a.dpi), 1):
        line_bar.reset(total=0)
        res, norm = ocr(img, progress=on_progress)
        pages.append(res.to_dict())
        text.append("\n".join(res.lines))
        page_bar.update(1)
        if not a.quiet:
            tqdm.write(f"page {n}/{total}: {len(res.words)} boxes, rotation {res.rotation}, skew {res.skew} deg, "
                       f"det {res.timings['detection']:.1f}s, rec {res.timings['recognition']:.1f}s")
        if a.vis:
            cv2.imencode(".jpg", draw(norm, res))[1].tofile(a.out / f"{a.input.stem}_p{n}.jpg")
    line_bar.close()
    page_bar.close()

    (a.out / f"{a.input.stem}.json").write_text(
        json.dumps({"source": str(a.input), "pages": pages}, ensure_ascii=False, indent=1), encoding="utf-8")
    (a.out / f"{a.input.stem}.txt").write_text("\n\n".join(text), encoding="utf-8")
    print(f"saved {a.out / a.input.stem}.json / .txt")


if __name__ == "__main__":
    main()

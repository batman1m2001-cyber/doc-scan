"""One page in, its words and lines out.

read page -> fix orientation -> unwarp (optional) -> detect text -> recognise text -> assemble answer
"""

from __future__ import annotations

import os
from collections.abc import Callable
from functools import cached_property
from pathlib import Path

import numpy as np

from .cls import DocOrientation, TextlineOrientation
from .det import TextDetector
from .geometry import crop_box, estimate_skew, group_lines, rotate90, rotate90_points, rotate_points
from .io import DOC_EXTS, iter_pages
from .rec import VietOCRRecognizer
from .unwarp import Unwarper, map_points

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get("DOCSCAN_MODELS") or ROOT / "data" / "models")


class OCR:
    """The models, each loaded on first use."""

    def __init__(self, models: Path | str = MODELS):
        self.models = Path(models)

    @cached_property
    def det(self):
        return TextDetector(self.models / "det")

    @cached_property
    def doc_ori(self):
        return DocOrientation(self.models / "doc_ori")

    @cached_property
    def textline_ori(self):
        return TextlineOrientation(self.models / "textline_ori")

    @cached_property
    def uvdoc(self):
        return Unwarper(self.models / "uvdoc")

    @cached_property
    def rec(self):
        return VietOCRRecognizer(self.models)

    def page(
        self,
        source: np.ndarray,
        doc_ori: bool = True,
        unwarp: bool = False,
        textline_ori: bool = False,
        deskew_min_angle: float = 0.3,
        progress: Callable[[float, str], None] | None = None,
    ) -> dict:
        """OCR one BGR page. `box` is on the processed page (upright, flattened);
        `src_box` is the same word on the input page.

        `progress(fraction, step)` is called as the page advances (recognition is ~3/4 of the time)."""
        report = progress or (lambda fraction, step: None)
        report(0.0, "orientation")
        rotation = self.doc_ori(source)[0] if doc_ori else 0
        img = rotate90(source, -rotation) if rotation else source
        maps = None
        if unwarp:
            report(0.02, "unwarping")
            img, maps = self.uvdoc(img)
        report(0.05, "finding text")
        boxes, _ = self.det(img)
        skew = estimate_skew(boxes)

        report(0.20, f"cropping {len(boxes)} lines")
        crops = [crop_box(img, b) for b in boxes]
        if textline_ori and crops:
            flipped = self.textline_ori(crops) > 0.9
            crops = [np.ascontiguousarray(c[::-1, ::-1]) if f else c for c, f in zip(crops, flipped)]

        def reading(done: int, total: int) -> None:
            report(0.25 + 0.75 * done / max(total, 1), f"reading line pieces {done}/{total}")

        res = self.rec(crops, progress=reading) if crops else []
        report(1.0, "done")
        texts, scores = [t for t, _ in res], [float(s) for _, s in res]

        # skew is only removed from the coordinates, so line grouping works on level boxes
        level = rotate_points(boxes, img.shape, skew) if abs(skew) >= deskew_min_angle else boxes
        src = map_points(boxes, maps) if maps is not None else boxes
        if rotation:
            src = rotate90_points(src, img.shape, rotation)
        words = [
            {"box": b.round(1).tolist(), "src_box": s.round(1).tolist(), "text": t, "score": round(sc, 4)}
            for b, s, t, sc in zip(boxes, src, texts, scores)
        ]
        lines = [" ".join(texts[i] for i in line if texts[i]) for line in group_lines(level)]
        return {
            "width": int(source.shape[1]),
            "height": int(source.shape[0]),
            "rotation": int(rotation),
            "skew": round(float(skew), 2),
            "unwarped": maps is not None,
            "text": "\n".join(lines),
            "lines": lines,
            "words": words,
        }


def list_documents(source: Path | str) -> list[tuple[Path, str]]:
    """(file, display name) for a PDF/image, or for every PDF/image under a folder."""
    source = Path(source)
    if source.is_file():
        return [(source, source.name)]
    files = sorted(p for p in source.rglob("*") if p.suffix.lower() in DOC_EXTS)
    return [(f, f.relative_to(source).as_posix()) for f in files]


def ocr_document(
    path: Path | str,
    ocr: OCR | None = None,
    dpi: int = 200,
    name: str | None = None,
    progress: Callable[[int, int, float, str], None] | None = None,
    **options,
):
    """Yield one answer per page: {"id", "path", "page", ...OCR.page fields}.

    `progress(page index, page count, fraction of the page, step)` reports the work in progress."""
    ocr = ocr or OCR()
    path = Path(path)
    for i, n, img in iter_pages(path, dpi):
        page_progress = (lambda f, step, i=i, n=n: progress(i, n, f, step)) if progress else None
        answer = ocr.page(img, progress=page_progress, **options)
        yield {"id": f"{name or path.name}#{i + 1}", "path": str(path), "page": i, **answer}

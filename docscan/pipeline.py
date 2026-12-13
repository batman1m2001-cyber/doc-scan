"""One page in, its words and lines out.

read page -> fix orientation -> unwarp (optional) -> detect text -> recognise text -> assemble answer
"""

from __future__ import annotations

import os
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
    ) -> dict:
        """OCR one BGR page. `box` is on the processed page (upright, flattened);
        `src_box` is the same word on the input page."""
        rotation = self.doc_ori(source)[0] if doc_ori else 0
        img = rotate90(source, -rotation) if rotation else source
        maps = None
        if unwarp:
            img, maps = self.uvdoc(img)
        boxes, _ = self.det(img)
        skew = estimate_skew(boxes)

        crops = [crop_box(img, b) for b in boxes]
        if textline_ori and crops:
            flipped = self.textline_ori(crops) > 0.9
            crops = [np.ascontiguousarray(c[::-1, ::-1]) if f else c for c, f in zip(crops, flipped)]
        res = self.rec(crops) if crops else []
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


def ocr_document(path: Path | str, ocr: OCR | None = None, dpi: int = 200, name: str | None = None, **options):
    """Yield one answer per page: {"id", "path", "page", ...OCR.page fields}."""
    ocr = ocr or OCR()
    path = Path(path)
    for i, img in iter_pages(path, dpi):
        yield {"id": f"{name or path.name}#{i + 1}", "path": str(path), "page": i, **ocr.page(img, **options)}

"""Reading pages from PDFs and image files (multi-page TIFF included)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DOC_EXTS = IMAGE_EXTS | {".pdf"}


def _read_bytes(path: Path) -> np.ndarray:
    return np.fromfile(path, np.uint8)  # handles non-ASCII paths on Windows


def count_pages(path: Path | str) -> int:
    """Number of pages, without rendering them."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(path)
        try:
            return len(pdf)
        finally:
            pdf.close()
    if suffix in (".tif", ".tiff"):
        ok, pages = cv2.imdecodemulti(_read_bytes(path), cv2.IMREAD_COLOR)
        return len(pages) if ok else 0
    if suffix in IMAGE_EXTS:
        return 1
    raise ValueError(f"unsupported file type: {path}")


def load_page(path: Path | str, page: int = 0, dpi: int = 200) -> np.ndarray:
    """One page as a BGR uint8 image. PDFs are rendered at `dpi`."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(path)
        try:
            p = pdf[page]
            bitmap = p.render(scale=dpi / 72)  # pdfium renders BGR(A/X) by default
            img = bitmap.to_numpy()
            if bitmap.mode != "BGR":
                img = cv2.cvtColor(img, {"BGRA": cv2.COLOR_BGRA2BGR, "BGRX": cv2.COLOR_BGRA2BGR,
                                         "RGB": cv2.COLOR_RGB2BGR, "L": cv2.COLOR_GRAY2BGR}[bitmap.mode])
            p.close()
            return np.ascontiguousarray(img)
        finally:
            pdf.close()
    if suffix in (".tif", ".tiff"):
        ok, pages = cv2.imdecodemulti(_read_bytes(path), cv2.IMREAD_COLOR)
        if not ok:
            raise ValueError(f"cannot read {path}")
        return pages[page]
    if suffix in IMAGE_EXTS:
        img = cv2.imdecode(_read_bytes(path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"cannot read {path}")
        return img
    raise ValueError(f"unsupported file type: {path}")

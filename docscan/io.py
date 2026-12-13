"""Reading pages from PDFs and image files (multi-page TIFF included), as BGR uint8 arrays."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .pdf import PDF

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DOC_EXTS = IMAGE_EXTS | {".pdf"}


def count_pages(path: Path | str) -> int:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return len(PDF(path).pages)
    if suffix in IMAGE_EXTS:
        with Image.open(path) as im:
            return getattr(im, "n_frames", 1)
    raise ValueError(f"unsupported file type: {path}")


def _bgr(im: Image.Image) -> np.ndarray:
    im = ImageOps.exif_transpose(im)  # like cv2.IMREAD_COLOR, honour the camera's orientation tag
    if im.mode in ("I;16", "I;16B", "I;16L", "I"):
        im = Image.fromarray((np.asarray(im, np.uint32) >> 8).astype(np.uint8))
    return np.ascontiguousarray(np.asarray(im.convert("RGB"))[..., ::-1])


def load_page(path: Path | str, page: int = 0, dpi: int = 200) -> np.ndarray:
    """One page as a BGR uint8 image. PDF pages are drawn at `dpi`."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return PDF(path).render(page, dpi)
    if suffix in IMAGE_EXTS:
        with Image.open(path) as im:
            im.seek(page)
            return _bgr(im)
    raise ValueError(f"unsupported file type: {path}")


def iter_pages(path: Path | str, dpi: int = 200):
    """(page index, page count, BGR image) for every page, opening the file once."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        pdf = PDF(path)
        for i in range(len(pdf.pages)):
            yield i, len(pdf.pages), pdf.render(i, dpi)
    else:
        with Image.open(path) as im:
            n = getattr(im, "n_frames", 1)
            for i in range(n):
                im.seek(i)
                yield i, n, _bgr(im)

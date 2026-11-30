"""Shared helpers: ONNX sessions, image loading, normalisation."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)

MODELS_DIR = Path(os.environ.get("DOCSCAN_MODELS", Path(__file__).resolve().parents[2] / "models"))

ort.set_default_logger_severity(3)


def session(path: Path | str, threads: int = 0) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def imagenet_chw(img_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 HxWx3 -> normalised float32 3xHxW (Paddle models are trained on BGR input)."""
    x = img_bgr.astype(np.float32) * (1 / 255.0)
    return ((x - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def count_pages(path: Path | str) -> int:
    """Number of pages without rendering them."""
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
        return cv2.imcount(str(path)) if path.name.isascii() else sum(1 for _ in load_pages(path))
    return 1


def load_pages(path: Path | str, dpi: int = 200) -> Iterator[np.ndarray]:
    """Yield BGR pages from a PDF or an image file (multi-page TIFF supported)."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(path)
        try:
            for i in range(len(pdf)):
                page = pdf[i]
                bitmap = page.render(scale=dpi / 72)  # pdfium renders BGR by default
                img = bitmap.to_numpy()
                if bitmap.mode != "BGR":
                    img = cv2.cvtColor(img, {"BGRA": cv2.COLOR_BGRA2BGR, "BGRX": cv2.COLOR_BGRA2BGR,
                                             "RGB": cv2.COLOR_RGB2BGR, "L": cv2.COLOR_GRAY2BGR}[bitmap.mode])
                yield np.ascontiguousarray(img)
                page.close()
        finally:
            pdf.close()
    elif suffix in IMAGE_EXTS:
        data = np.fromfile(path, np.uint8)  # handles non-ASCII paths on Windows
        if suffix in (".tif", ".tiff"):
            ok, pages = cv2.imdecodemulti(data, cv2.IMREAD_COLOR)
            if not ok:
                raise ValueError(f"cannot read {path}")
            yield from pages
        else:
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"cannot read {path}")
            yield img
    else:
        raise ValueError(f"unsupported file type: {path}")

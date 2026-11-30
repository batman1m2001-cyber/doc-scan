"""The models, loaded once per process on first use."""

from __future__ import annotations

from functools import cache

from _shared.config import MODELS, THREADS

from ._cls import DocOrientation, TextlineOrientation
from ._det import TextDetector
from ._rec import VietOCRRecognizer
from ._unwarp import Unwarper


@cache
def detector() -> TextDetector:
    return TextDetector(MODELS / "det_tiny.onnx", threads=THREADS)


@cache
def doc_orientation() -> DocOrientation:
    return DocOrientation(MODELS / "doc_ori.onnx", THREADS)


@cache
def textline_orientation() -> TextlineOrientation:
    return TextlineOrientation(MODELS / "textline_ori.onnx", THREADS)


@cache
def recognizer() -> VietOCRRecognizer:
    return VietOCRRecognizer(MODELS / "vietocr", threads=THREADS)


@cache
def unwarper() -> Unwarper:
    return Unwarper(MODELS / "uvdoc.onnx", THREADS)

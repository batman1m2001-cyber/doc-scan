"""The `ocr:` resource category: the local ONNX models, declared in resources.yaml.
(Not `onnx:`: operonx ships that category for its embedding classifiers.)

    ocr:det:
      kind: detector
      path: ${DOCSCAN_MODELS:data/models}/det_tiny.onnx

Ops fetch them by key (`ResourceHub.instance().get("ocr:det")`); the hub builds each one on
first use and caches it. Relative paths are relative to the project root."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Literal

from operonx.core.registry import REGISTRY, ResourceHub
from operonx.core.utils.yaml_model import YamlModel

from _shared.config import ROOT

from ._cls import DocOrientation, TextlineOrientation
from ._det import TextDetector
from ._rec import VietOCRRecognizer
from ._unwarp import Unwarper


class OnnxModel(YamlModel):
    _category: ClassVar[str] = "ocr"

    kind: Literal["detector", "doc_orientation", "textline_orientation", "vietocr", "uvdoc"]
    path: str  # a .onnx file; for vietocr, the folder with encoder/decoder/vocab
    threads: int = 0  # ONNX Runtime intra-op threads; 0 = its default (physical cores)
    encoder: str = "encoder.onnx"  # vietocr only: e.g. encoder.int8.onnx


def _build(c: OnnxModel) -> Any:
    path = Path(c.path)
    path = path if path.is_absolute() else ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"{path} (rebuild it with tools/, see tools/README.md)")
    if c.kind == "detector":
        return TextDetector(path, threads=c.threads)
    if c.kind == "doc_orientation":
        return DocOrientation(path, c.threads)
    if c.kind == "textline_orientation":
        return TextlineOrientation(path, c.threads)
    if c.kind == "vietocr":
        return VietOCRRecognizer(path, threads=c.threads, encoder=c.encoder)
    return Unwarper(path, c.threads)


REGISTRY.register(OnnxModel, _build)


def model(key: str) -> Any:
    """The model a resources.yaml key names (built once, then cached by the hub)."""
    return ResourceHub.instance().get(key)

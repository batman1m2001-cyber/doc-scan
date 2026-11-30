"""End-to-end OCR pipeline: page orientation -> detect -> deskew -> crop -> recognise."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .cls import DocOrientation, TextlineOrientation
from .common import MODELS_DIR
from .det import TextDetector
from .geometry import crop_box, estimate_skew, group_lines, rotate90, rotate_points
from .rec import VietOCRRecognizer

Progress = Callable[[str, int, int], None]  # (stage, done, total)


@dataclass
class Word:
    box: list[list[float]]  # 4 points, in the (rotated/deskewed) page image coordinates
    text: str
    score: float


@dataclass
class PageResult:
    width: int
    height: int
    rotation: int  # clockwise rotation detected and removed (0/90/180/270)
    skew: float  # residual skew removed, degrees
    words: list[Word] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Config:
    models_dir: Path = MODELS_DIR
    det_model: str = "det_tiny.onnx"
    use_doc_orientation: bool = True
    use_textline_orientation: bool = False
    deskew_min_angle: float = 0.3  # degrees; below this the page is left as is
    threads: int = 0


class OCRPipeline:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg = cfg or Config()
        d, t = Path(cfg.models_dir), cfg.threads
        self.det = TextDetector(d / cfg.det_model, threads=t)
        self.doc_ori = DocOrientation(d / "doc_ori.onnx", t) if cfg.use_doc_orientation else None
        self.line_ori = TextlineOrientation(d / "textline_ori.onnx", t) if cfg.use_textline_orientation else None
        self.rec = VietOCRRecognizer(d / "vietocr", threads=t)

    def __call__(self, img: np.ndarray, progress: Progress | None = None) -> tuple[PageResult, np.ndarray]:
        """OCR one BGR page. Returns the result and the upright page image (box coordinates refer to it).

        `progress(stage, done, total)` is called as work advances; stages: orientation, detection, recognition."""
        report = progress or (lambda stage, done, total: None)
        tm: dict[str, float] = {}
        t0 = time.perf_counter()

        report("orientation", 0, 1)
        rotation = 0
        if self.doc_ori is not None:
            rotation, _ = self.doc_ori(img)
            if rotation:
                img = rotate90(img, -rotation)  # undo the clockwise rotation
        tm["orientation"] = time.perf_counter() - t0

        report("detection", 0, 1)
        t = time.perf_counter()
        boxes, _ = self.det(img)
        # Small skew needs no second detection pass: each crop is perspective-straightened anyway.
        # Skew is only removed from the box coordinates, so line grouping works on level boxes.
        skew = estimate_skew(boxes)
        level = rotate_points(boxes, img.shape, skew) if abs(skew) >= self.cfg.deskew_min_angle else boxes
        tm["detection"] = time.perf_counter() - t

        t = time.perf_counter()
        crops = [crop_box(img, b) for b in boxes]
        if self.line_ori is not None and crops:
            flipped = self.line_ori(crops) > 0.9
            crops = [np.ascontiguousarray(c[::-1, ::-1]) if f else c for c, f in zip(crops, flipped)]
        tm["crop"] = time.perf_counter() - t

        t = time.perf_counter()
        report("recognition", 0, len(crops))
        texts = self.rec(crops, progress=lambda done, total: report("recognition", done, total)) if crops else []
        tm["recognition"] = time.perf_counter() - t

        words = [Word(b.round(1).tolist(), txt, round(sc, 4)) for b, (txt, sc) in zip(boxes, texts)]
        lines = [" ".join(words[i].text for i in line if words[i].text) for line in group_lines(level)]
        tm["total"] = time.perf_counter() - t0
        res = PageResult(img.shape[1], img.shape[0], rotation, round(skew, 2), words, lines,
                         {k: round(v, 3) for k, v in tm.items()})
        return res, img

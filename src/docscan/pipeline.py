"""End-to-end OCR pipeline: page orientation -> detect -> deskew -> crop -> recognise."""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .cls import DocOrientation, TextlineOrientation
from .common import MODELS_DIR
from .det import TextDetector
from .geometry import crop_box, estimate_skew, group_lines, rotate90, rotate_points
from .rec import PaddleRecognizer, VietOCRRecognizer

# CJK / kana / hangul: VietOCR cannot produce these, Paddle rec can
Progress = Callable[[str, int, int], None]  # (stage, done, total)

_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯豈-﫿]")


@dataclass
class Word:
    box: list[list[float]]  # 4 points, in the (rotated/deskewed) page image coordinates
    text: str
    score: float
    engine: str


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
    paddle_rec_model: str = "rec_small.onnx"
    use_doc_orientation: bool = True
    use_textline_orientation: bool = False
    deskew_min_angle: float = 0.3  # degrees; below this the page is left as is
    use_vietocr: bool = True
    fallback_below: float = 0.80  # VietOCR line confidence under which Paddle rec is also tried
    paddle_min_score: float = 0.80  # Paddle's reading replaces VietOCR's only if this confident (stamps/noise score low)
    threads: int = 0


class OCRPipeline:
    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg = cfg or Config()
        d, t = Path(cfg.models_dir), cfg.threads
        self.det = TextDetector(d / cfg.det_model, threads=t)
        self.doc_ori = DocOrientation(d / "doc_ori.onnx", t) if cfg.use_doc_orientation else None
        self.line_ori = TextlineOrientation(d / "textline_ori.onnx", t) if cfg.use_textline_orientation else None
        self.paddle_rec = PaddleRecognizer(d / cfg.paddle_rec_model, threads=t)
        self.vietocr = VietOCRRecognizer(d / "vietocr", threads=t) if cfg.use_vietocr else None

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
        texts = self._recognise(crops, lambda done, total: report("recognition", done, total))
        tm["recognition"] = time.perf_counter() - t

        words = [Word(b.round(1).tolist(), txt, round(sc, 4), eng) for b, (txt, sc, eng) in zip(boxes, texts)]
        lines = [" ".join(words[i].text for i in line if words[i].text) for line in group_lines(level)]
        tm["total"] = time.perf_counter() - t0
        res = PageResult(img.shape[1], img.shape[0], rotation, round(skew, 2), words, lines,
                         {k: round(v, 3) for k, v in tm.items()})
        return res, img

    def _recognise(self, crops: list[np.ndarray], progress: Callable[[int, int], None] | None = None) -> list[tuple[str, float, str]]:
        if not crops:
            return []
        if self.vietocr is None:
            out = [(t, s, "paddle") for t, s in self.paddle_rec(crops)]
            if progress:
                progress(len(crops), len(crops))
            return out
        out = [(t, s, "vietocr") for t, s in self.vietocr(crops, progress=progress)]
        # Fallback: low-confidence lines are re-read by Paddle; keep Paddle's text only when it
        # contains scripts VietOCR cannot produce (e.g. Chinese) — Paddle has no Vietnamese tones.
        low = [i for i, (_, s, _) in enumerate(out) if s < self.cfg.fallback_below]
        if low:
            for i, (txt, sc) in zip(low, self.paddle_rec([crops[i] for i in low])):
                if sc >= self.cfg.paddle_min_score and _CJK.search(txt):
                    out[i] = (txt, sc, "paddle")
        return out

"""One page in, its words and lines out.

read page -> fix orientation -> unwarp (optional) -> detect text -> recognise text -> assemble answer
"""

from __future__ import annotations

import atexit
import os
import queue
import threading
from collections.abc import Callable
from functools import cached_property
from pathlib import Path

import numpy as np

from .cls import DocOrientation, TextlineOrientation
from .det import TextDetector
from .geometry import crop_box, estimate_skew, group_lines, rotate90, rotate90_points, rotate_points
from .io import DOC_EXTS, iter_pages
from .parallel import RecognizerPool, auto_workers
from .rec import VietOCRRecognizer
from .unwarp import Unwarper, map_points

ROOT = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get("DOCSCAN_MODELS") or ROOT / "data" / "models")


class OCR:
    """The models, each loaded on first use."""

    def __init__(self, models: Path | str = MODELS, workers: int | None = None):
        """`workers`: processes reading text lines in parallel (None: one per core, as RAM allows; 1: none)."""
        self.models = Path(models)
        self.workers = auto_workers() if workers is None else max(1, workers)
        self._pool = None

    def pool(self):
        """The worker processes, started on first use (they load their models while the page is analysed)."""
        if self._pool is None and self.workers > 1:
            self._pool = RecognizerPool(self.models, self.workers)
            atexit.register(self.close)
        return self._pool

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None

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

        `progress(fraction, step)` is called as the page advances (recognition is ~2/3 of the time)."""
        found = self.find(source, doc_ori, unwarp, progress)
        return self.read(found, textline_ori, deskew_min_angle, progress)

    def find(self, source: np.ndarray, doc_ori: bool = True, unwarp: bool = False, progress=None) -> dict:
        """First half of a page, in this process: orientation, unwarping, text detection."""
        report = progress or (lambda fraction, step: None)
        self.pool()  # the workers load their models meanwhile
        report(0.0, "orientation")
        rotation = self.doc_ori(source)[0] if doc_ori else 0
        img = rotate90(source, -rotation) if rotation else source
        maps = None
        if unwarp:
            report(0.02, "unwarping")
            img, maps = self.uvdoc(img)
        report(0.05, "finding text")
        boxes, _ = self.det(img)
        return {"source": source.shape, "img": img, "rotation": rotation, "maps": maps, "boxes": boxes}

    def read(self, found: dict, textline_ori: bool = False, deskew_min_angle: float = 0.3, progress=None) -> dict:
        """Second half: read every line found (in the worker processes when there are any), assemble the answer."""
        report = progress or (lambda fraction, step: None)
        img, boxes, rotation, maps = found["img"], found["boxes"], found["rotation"], found["maps"]
        skew = estimate_skew(boxes)
        pool = self.pool()

        def reading(done: int, total: int) -> None:
            report(0.35 + 0.65 * done / max(total, 1), f"reading {done}/{total}")

        report(0.35, f"reading {len(boxes)} lines")
        if pool is not None and len(boxes) > 1:
            res = pool.read(img, boxes, textline_ori, reading)
        else:
            crops = [crop_box(img, b) for b in boxes]
            if textline_ori and crops:
                flipped = self.textline_ori(crops) > 0.9
                crops = [np.ascontiguousarray(c[::-1, ::-1]) if f else c for c, f in zip(crops, flipped)]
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
            "width": int(found["source"][1]),
            "height": int(found["source"][0]),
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
    doc_ori: bool = True,
    unwarp: bool = False,
    textline_ori: bool = False,
):
    """Yield one answer per page: {"id", "path", "page", ...OCR.page fields}.

    `progress(page index, page count, fraction of the page, step)` reports the work in progress.
    With worker processes the two halves of the work overlap: while the workers read page N, a thread
    of this process already renders page N+1 and finds its text."""
    ocr = ocr or OCR()
    path = Path(path)
    todo: queue.Queue = queue.Queue(maxsize=1)  # one page ahead: page images are large
    stop = threading.Event()

    def put(item) -> bool:
        while not stop.is_set():
            try:
                todo.put(item, timeout=0.2)
                return True
            except queue.Full:
                pass
        return False

    def finder():
        try:
            for i, n, img in iter_pages(path, dpi):
                if not put((i, n, ocr.find(img, doc_ori, unwarp))):
                    return
            put(None)
        except BaseException as e:  # handed to the consumer, raised there
            put(e)

    threading.Thread(target=finder, daemon=True).start()
    try:
        first = True
        while True:
            if progress and first:
                progress(0, 0, 0.05, "finding text")
            item = todo.get()
            if item is None:
                return
            if isinstance(item, BaseException):
                raise item
            i, n, found = item
            first = False
            page_progress = (lambda f, step, i=i, n=n: progress(i, n, f, step)) if progress else None
            answer = ocr.read(found, textline_ori, progress=page_progress)
            yield {"id": f"{name or path.name}#{i + 1}", "path": str(path), "page": i, **answer}
    finally:
        stop.set()

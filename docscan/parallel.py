"""Worker processes: every core runs its own copy of the recogniser.

Recognition is ~3/4 of a page and much of it is sequential Python (the GRU and the greedy decoder
step one token at a time), so more BLAS threads do not help; more processes do. Each worker keeps
one BLAS thread, so workers x threads = cores. Only the standard library (multiprocessing, spawn).
"""

from __future__ import annotations

import ctypes
import multiprocessing as mp
import os
import sys
from pathlib import Path

GB_PER_WORKER = 0.6  # models (~90 MB) + activations of a 32-line batch, with margin
_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")

_REC = None  # the recogniser inside a worker
_TL = None  # the text-line orientation classifier inside a worker (loaded on first use)
_MODELS = None


def available_ram_gb() -> float | None:
    try:
        if sys.platform == "win32":

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong)
                    for n in ("total", "avail", "totalPage", "availPage", "totalVirtual", "availVirtual", "ext")
                ]

            m = MemoryStatus()
            m.dwLength = ctypes.sizeof(m)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.avail / 1e9
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9
    except (AttributeError, OSError, ValueError):
        return None


def auto_workers() -> int:
    """One worker per physical core (taken as half the logical ones: hyper-threads add nothing to matrix
    products, and measured throughput is flat beyond that), as many as free RAM allows (1.5 GB kept for
    this process and the rest of the machine)."""
    n = os.cpu_count() or 1
    n = n // 2 if n > 2 else n
    ram = available_ram_gb()
    if ram is not None:
        n = min(n, int((ram - 1.5) / GB_PER_WORKER))
    return max(1, n)


def _init(models: str) -> None:
    global _REC, _MODELS
    from . import nn
    from .rec import VietOCRRecognizer

    nn.THREADS = 1  # one worker per core already

    _MODELS = Path(models)
    _REC = VietOCRRecognizer(_MODELS)


def _read_lines(job):
    """job: (line indices, [(image patch, box in the patch)], fix upside-down lines?) -> (indices, [(text, score)])."""
    global _TL
    import numpy as np

    from .geometry import crop_box

    idx, lines, textline_ori = job
    crops = [crop_box(patch, box) for patch, box in lines]
    if textline_ori:
        if _TL is None:
            from .cls import TextlineOrientation

            _TL = TextlineOrientation(_MODELS / "textline_ori")
        crops = [np.ascontiguousarray(c[::-1, ::-1]) if f else c for c, f in zip(crops, _TL(crops) > 0.9)]
    return idx, _REC(crops)


class RecognizerPool:
    """Crops and reads text lines in worker processes."""

    def __init__(self, models: Path | str, workers: int):
        saved = {k: os.environ.get(k) for k in _THREAD_VARS}
        os.environ.update({k: "1" for k in _THREAD_VARS})  # inherited by the workers when they start
        try:
            self.pool = mp.get_context("spawn").Pool(workers, _init, (str(models),))
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.workers = workers

    def read(self, img, boxes, textline_ori: bool = False, progress=None) -> list[tuple[str, float]]:
        """(text, score) for every box of the page."""
        import numpy as np

        h, w = img.shape[:2]
        lines = []
        for b in boxes:  # each line travels as its own patch (3 px margin: all the bicubic taps of the crop)
            x0, y0 = np.maximum(np.floor(b.min(0)).astype(int) - 3, 0)
            x1, y1 = np.minimum(np.ceil(b.max(0)).astype(int) + 4, [w, h])
            lines.append((np.ascontiguousarray(img[y0:y1, x0:x1]), b - np.array([x0, y0], np.float32)))
        # chunks of similar-width lines (they batch together), about 3 per worker so cores stay busy
        widths = [float(np.linalg.norm(b[1] - b[0])) + 50 for b in boxes]
        target = sum(widths) / (self.workers * 3)
        jobs, cur, acc = [], [], 0.0
        for i in sorted(range(len(boxes)), key=lambda i: -widths[i]):
            cur.append(i)
            acc += widths[i]
            if acc >= target:
                jobs.append((cur, [lines[j] for j in cur], textline_ori))
                cur, acc = [], 0.0
        if cur:
            jobs.append((cur, [lines[j] for j in cur], textline_ori))
        out: list = [("", 0.0)] * len(boxes)
        done = 0
        if progress:
            progress(0, len(boxes))
        for idx, res in self.pool.imap_unordered(_read_lines, jobs):
            for i, r in zip(idx, res):
                out[i] = r
            done += len(idx)
            if progress:
                progress(done, len(boxes))
        return out

    def close(self) -> None:
        self.pool.terminate()
        self.pool.join()

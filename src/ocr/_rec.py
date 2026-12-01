"""Text-line recognition: VietOCR vgg_seq2seq exported to encoder.onnx + decoder.onnx (greedy loop here)."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from ._onnx import session


class VietOCRRecognizer:
    def __init__(self, model_dir: Path | str, threads: int = 0, max_len: int = 128, max_width: int | None = None,
                 encoder: str = "encoder.onnx"):
        model_dir = Path(model_dir)
        self.enc = session(model_dir / encoder, threads)
        self.dec = session(model_dir / "decoder.onnx", threads)
        meta = json.loads((model_dir / "vocab.json").read_text(encoding="utf-8"))
        self.i2c = {i + 4: c for i, c in enumerate(meta["vocab"])}
        self.sos, self.eos = meta["sos"], meta["eos"]
        self.height = meta["image_height"]
        self.min_w = meta["image_min_width"]
        self.max_w = max_width or meta["image_max_width"]
        self.max_len = max_len

    def _prep(self, img_bgr: np.ndarray) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        nw = math.ceil(int(self.height * w / h) / 10) * 10  # same rounding as vietocr.tool.translate.resize
        nw = min(max(nw, self.min_w), self.max_w)
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (nw, self.height), interpolation=cv2.INTER_LANCZOS4)
        return x.transpose(2, 0, 1).astype(np.float32) / 255.0

    def __call__(
        self, crops: list[np.ndarray], batch: int = 32, progress: Callable[[int, int], None] | None = None
    ) -> list[tuple[str, float]]:
        """Recognise line crops. Long lines are split at word gaps (the model was trained on
        <= 512px-wide lines and degrades beyond that), then pieces are re-joined."""
        pieces, owner, joins = [], [], []
        for i, c in enumerate(crops):
            parts, seps = split_long_line(c, self.max_w / self.height)
            pieces += parts
            owner += [i] * len(parts)
            joins.append(seps)
        piece_res = self._recognise(pieces, batch, progress)
        out: list[tuple[str, float]] = []
        k = 0
        for i, seps in enumerate(joins):
            n = len(seps) + 1
            texts = [t for t, _ in piece_res[k : k + n]]
            confs = [s for _, s in piece_res[k : k + n]]
            text = texts[0] + "".join(sep + t for sep, t in zip(seps, texts[1:]))
            out.append((text, float(np.mean(confs))))
            k += n
        return out

    def _recognise(
        self, crops: list[np.ndarray], batch: int, progress: Callable[[int, int], None] | None = None
    ) -> list[tuple[str, float]]:
        """Lines are bucketed by resized width (no padding), like vietocr's predict_batch."""
        results: list[tuple[str, float]] = [("", 0.0)] * len(crops)
        buckets: dict[int, list[int]] = defaultdict(list)
        tensors = [self._prep(c) for c in crops]
        for i, t in enumerate(tensors):
            buckets[t.shape[-1]].append(i)
        done = 0
        if progress:
            progress(0, len(crops))
        for idx in buckets.values():
            for s in range(0, len(idx), batch):
                part = idx[s : s + batch]
                for i, r in zip(part, self._greedy(np.stack([tensors[i] for i in part]))):
                    results[i] = r
                done += len(part)
                if progress:
                    progress(done, len(crops))
        return results

    def _greedy(self, x: np.ndarray) -> list[tuple[str, float]]:
        enc_out, hidden = self.enc.run(None, {"image": x})
        n = x.shape[0]
        token = np.full(n, self.sos, np.int64)
        done = np.zeros(n, bool)
        ids = [[] for _ in range(n)]
        probs = [[] for _ in range(n)]
        for _ in range(self.max_len):
            prob, hidden = self.dec.run(None, {"token": token, "hidden": hidden, "enc_out": enc_out})
            token = prob.argmax(1)
            p = prob[np.arange(n), token]
            for b in np.flatnonzero(~done):
                if token[b] == self.eos:
                    done[b] = True
                else:
                    ids[b].append(int(token[b]))
                    probs[b].append(float(p[b]))
            if done.all():
                break
        out = []
        for seq, pr in zip(ids, probs):
            text = "".join(self.i2c.get(t, "") for t in seq)
            conf = float(np.mean([q for t, q in zip(seq, pr) if t > 3])) if seq else 0.0
            out.append((text, conf))
        return out


def split_long_line(img: np.ndarray, max_ratio: float, target_ratio: float = 0.85) -> tuple[list[np.ndarray], list[str]]:
    """Cut a line crop whose width/height exceeds `max_ratio` at whitespace between words.

    Returns (pieces, separators) where separators[i] joins piece i and i+1 (" " at a word gap,
    "" if forced to cut through ink)."""
    h, w = img.shape[:2]
    if w / h <= max_ratio:
        return [img], []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    col = ink[int(h * 0.15) : int(h * 0.85)].sum(0)  # ignore ascender/descender rows
    empty = col <= max(1, 0.02 * h)
    max_w = int(max_ratio * target_ratio * h)
    min_gap = max(2, int(0.15 * h))  # a word space is roughly >= 0.15-0.25 x line height
    cuts, seps, start = [], [], 0
    while w - start > max_ratio * h:
        lo, hi = start + max_w // 2, min(start + max_w, w - 1)
        best, best_len, x = None, 0, lo
        while x < hi:  # longest run of empty columns in the window, preferring later ones
            if empty[x]:
                e = x
                while e < hi and empty[e]:
                    e += 1
                if e - x >= best_len:
                    best, best_len = (x + e) // 2, e - x
                x = e
            else:
                x += 1
        if best is None or best_len < 1:
            best = lo + int(np.argmin(col[lo:hi]))
        cuts.append(best)
        seps.append(" " if best_len >= min_gap else "")
        start = best
    bounds = [0, *cuts, w]
    return [img[:, a:b] for a, b in zip(bounds, bounds[1:])], seps

"""Orientation classifiers (PP-LCNet): whole page 0/90/180/270 and text line 0/180."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .common import imagenet_chw, session


class DocOrientation:
    """Predicts how much the page is rotated clockwise: 0, 90, 180 or 270."""

    LABELS = (0, 90, 180, 270)

    def __init__(self, model: Path | str, threads: int = 0):
        self.sess = session(model, threads)

    def __call__(self, img: np.ndarray) -> tuple[int, float]:
        h, w = img.shape[:2]
        s = 256 / min(h, w)
        r = cv2.resize(img, (max(224, round(w * s)), max(224, round(h * s))))
        h, w = r.shape[:2]
        y, x = (h - 224) // 2, (w - 224) // 2
        crop = r[y : y + 224, x : x + 224]
        prob = self.sess.run(None, {"x": imagenet_chw(crop)[None]})[0][0]
        k = int(prob.argmax())
        return self.LABELS[k], float(prob[k])


class TextlineOrientation:
    """Flags upside-down line crops (0 or 180)."""

    def __init__(self, model: Path | str, threads: int = 0, batch: int = 32):
        self.sess, self.batch = session(model, threads), batch

    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        """Return probability that each crop is rotated 180 degrees."""
        out = np.zeros(len(crops), np.float32)
        for s in range(0, len(crops), self.batch):
            x = np.stack([imagenet_chw(cv2.resize(c, (160, 80))) for c in crops[s : s + self.batch]])
            out[s : s + len(x)] = self.sess.run(None, {"x": x})[0][:, 1]
        return out

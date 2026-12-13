"""Orientation classifiers (PP-LCNet): whole page 0/90/180/270 and text line 0/180."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .det import imagenet_chw
from .imgproc import resize_linear
from .nn import Net


class DocOrientation:
    """Predicts how much the page is rotated clockwise: 0, 90, 180 or 270."""

    LABELS = (0, 90, 180, 270)

    def __init__(self, model: Path | str):
        self.net = Net(model)

    def __call__(self, img: np.ndarray) -> tuple[int, float]:
        h, w = img.shape[:2]
        s = 256 / min(h, w)
        r = resize_linear(img, (max(224, round(w * s)), max(224, round(h * s))))
        h, w = r.shape[:2]
        y, x = (h - 224) // 2, (w - 224) // 2
        crop = r[y : y + 224, x : x + 224]
        prob = self.net(x=imagenet_chw(crop)[None])[0][0]
        k = int(prob.argmax())
        return self.LABELS[k], float(prob[k])


class TextlineOrientation:
    """Flags upside-down line crops (0 or 180)."""

    def __init__(self, model: Path | str, batch: int = 32):
        self.net, self.batch = Net(model), batch

    def __call__(self, crops: list[np.ndarray]) -> np.ndarray:
        """Return probability that each crop is rotated 180 degrees."""
        out = np.zeros(len(crops), np.float32)
        for s in range(0, len(crops), self.batch):
            x = np.stack([imagenet_chw(resize_linear(c, (160, 80))) for c in crops[s : s + self.batch]])
            out[s : s + len(x)] = self.net(x=x)[0][:, 1]
        return out

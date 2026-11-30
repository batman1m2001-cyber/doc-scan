"""UVDoc page unwarping (curled / folded / photographed pages).

The network sees the page at 712x488 and predicts a coarse 45x31 sampling grid in [-1, 1]
(align_corners). The grid is upsampled to full resolution and applied with cv2.remap, so the
output keeps the input resolution. The same maps send points of the flat page back to the input."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ._onnx import session

NET_W, NET_H = 488, 712


class Unwarper:
    def __init__(self, model: Path | str, threads: int = 0):
        self.sess = session(model, threads)
        self.input = self.sess.get_inputs()[0].name

    def grid(self, img: np.ndarray) -> np.ndarray:
        """Coarse sampling grid, 45x31x2 (x, y) in [-1, 1]."""
        x = cv2.resize(img, (NET_W, NET_H), interpolation=cv2.INTER_AREA).astype(np.float32) * (1 / 255.0)
        g = self.sess.run(None, {self.input: x.transpose(2, 0, 1)[None]})[0][0]
        return g.transpose(1, 2, 0)

    def __call__(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (flat page, maps HxWx2: for every flat pixel, the input pixel it came from)."""
        h, w = img.shape[:2]
        g = self.grid(img)
        gh, gw = g.shape[:2]
        # upsample with align_corners semantics: corner samples land on corner pixels
        mx = np.broadcast_to(np.linspace(0, gw - 1, w, dtype=np.float32), (h, w))
        my = np.broadcast_to(np.linspace(0, gh - 1, h, dtype=np.float32)[:, None], (h, w))
        full = cv2.remap(g, np.ascontiguousarray(mx), np.ascontiguousarray(my), cv2.INTER_LINEAR)
        maps = np.empty((h, w, 2), np.float32)
        maps[..., 0] = (full[..., 0] + 1) * 0.5 * (w - 1)
        maps[..., 1] = (full[..., 1] + 1) * 0.5 * (h - 1)
        flat = cv2.remap(img, maps[..., 0], maps[..., 1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        return flat, maps


def map_points(pts: np.ndarray, maps: np.ndarray) -> np.ndarray:
    """Points on the flat page -> points on the input (nearest map sample)."""
    h, w = maps.shape[:2]
    p = pts.reshape(-1, 2)
    xi = np.clip(np.rint(p[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.rint(p[:, 1]).astype(int), 0, h - 1)
    return maps[yi, xi].reshape(pts.shape)

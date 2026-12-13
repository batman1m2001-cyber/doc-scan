"""UVDoc page unwarping (curled / folded / photographed pages).

The network sees the page at 712x488 and predicts a coarse 45x31 sampling grid in [-1, 1]
(align_corners). The grid is upsampled to full resolution and sampled bilinearly, so the
output keeps the input resolution. The same maps send points of the flat page back to the input."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .imgproc import interp_matrix, remap_linear, resize_area
from .nn import Net

NET_W, NET_H = 488, 712


class Unwarper:
    def __init__(self, model: Path | str):
        self.net = Net(model)

    def grid(self, img: np.ndarray) -> np.ndarray:
        """Coarse sampling grid, 45x31x2 (x, y) in [-1, 1]."""
        x = resize_area(img, (NET_W, NET_H)).astype(np.float32) * (1 / 255.0)
        g = self.net(image=x.transpose(2, 0, 1)[None])[0][0]
        return g.transpose(1, 2, 0)

    def __call__(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (flat page, maps HxWx2: for every flat pixel, the input pixel it came from)."""
        h, w = img.shape[:2]
        g = self.grid(img)
        ay, ax = interp_matrix(g.shape[0], h), interp_matrix(g.shape[1], w)
        maps = np.empty((h, w, 2), np.float32)
        maps[..., 0] = (ay @ g[..., 0] @ ax.T + 1) * 0.5 * (w - 1)
        maps[..., 1] = (ay @ g[..., 1] @ ax.T + 1) * 0.5 * (h - 1)
        return remap_linear(img, maps[..., 0], maps[..., 1]), maps


def map_points(pts: np.ndarray, maps: np.ndarray) -> np.ndarray:
    """Points on the flat page -> points on the input (nearest map sample)."""
    h, w = maps.shape[:2]
    p = pts.reshape(-1, 2)
    xi = np.clip(np.rint(p[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.rint(p[:, 1]).astype(int), 0, h - 1)
    return maps[yi, xi].reshape(pts.shape)

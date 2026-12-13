"""PP-OCRv6 text detection (DBNet): pre/post-processing ported from PaddleOCR
ppocr/postprocess/db_postprocess.py and the PaddleX DetResizeForTest op, without OpenCV/pyclipper."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

from .imgproc import resize_linear
from .nn import Net

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def imagenet_chw(img_bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 HxWx3 -> normalised float32 3xHxW (Paddle models are trained on BGR input)."""
    x = img_bgr.astype(np.float32) * (1 / 255.0)
    return ((x - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)


class TextDetector:
    def __init__(
        self,
        model: Path | str,
        limit_side_len: int = 64,
        limit_type: str = "min",
        max_side_limit: int = 4000,
        thresh: float = 0.3,
        box_thresh: float = 0.6,
        unclip_ratio: float = 1.5,
        min_size: int = 3,
        max_candidates: int = 1000,
    ):
        self.net = Net(model)
        self.limit_side_len, self.limit_type, self.max_side_limit = limit_side_len, limit_type, max_side_limit
        self.thresh, self.box_thresh, self.unclip_ratio = thresh, box_thresh, unclip_ratio
        self.min_size, self.max_candidates = min_size, max_candidates

    def _resize(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        if self.limit_type == "max":
            ratio = self.limit_side_len / max(h, w) if max(h, w) > self.limit_side_len else 1.0
        else:  # "min": only upscale small images
            ratio = self.limit_side_len / min(h, w) if min(h, w) < self.limit_side_len else 1.0
        if max(h, w) * ratio > self.max_side_limit:
            ratio = self.max_side_limit / max(h, w)
        rh = max(int(round(h * ratio / 32) * 32), 32)
        rw = max(int(round(w * ratio / 32) * 32), 32)
        return resize_linear(img, (rw, rh))

    def __call__(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (boxes Nx4x2 float32 clockwise from top-left, scores N)."""
        h, w = img.shape[:2]
        pred = self.net(x=imagenet_chw(self._resize(img))[None])[0][0, 0]
        return self._boxes_from_bitmap(pred, pred > self.thresh, w, h)

    def _boxes_from_bitmap(self, pred, bitmap, dest_w, dest_h):
        height, width = bitmap.shape
        boxes, scores = [], []
        for hull in _region_hulls(bitmap)[: self.max_candidates]:
            rect = _min_area_rect(hull)
            points, sside = _mini_box(rect)
            if sside < self.min_size:
                continue
            score = _box_score_fast(pred, points)
            if score < self.box_thresh:
                continue
            rect = _unclip(rect, points, self.unclip_ratio)
            if rect is None:
                continue
            box, sside = _mini_box(rect)
            if sside < self.min_size + 2:
                continue
            box[:, 0] = np.clip(np.round(box[:, 0] / width * dest_w), 0, dest_w)
            box[:, 1] = np.clip(np.round(box[:, 1] / height * dest_h), 0, dest_h)
            boxes.append(box)
            scores.append(score)
        if not boxes:
            return np.zeros((0, 4, 2), np.float32), np.zeros(0, np.float32)
        return np.array(boxes, np.float32), np.array(scores, np.float32)


# ------------------------------------------------- regions (cv2.findContours) ---
def _region_hulls(bitmap: np.ndarray) -> list[np.ndarray]:
    """Convex hull (pixel centres) of every 8-connected region, in the order cv2.findContours
    lists outer contours (reverse raster order of each region's first pixel)."""
    labels, n = ndimage.label(bitmap, structure=np.ones((3, 3), bool))
    hulls = []
    for k, sl in reversed(list(enumerate(ndimage.find_objects(labels), 1))):
        m = labels[sl] == k
        y0, x0 = sl[0].start, sl[1].start
        rows = np.arange(m.shape[0])
        left = m.argmax(1)
        right = m.shape[1] - 1 - m[:, ::-1].argmax(1)
        pts = np.concatenate([np.stack([left, rows], 1), np.stack([right, rows], 1)]) + [x0, y0]
        hulls.append(_convex_hull(pts))
    return hulls


def _convex_hull(pts: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain, counter-clockwise, no collinear points."""
    p = sorted(set(map(tuple, pts.tolist())))
    if len(p) <= 2:
        return np.array(p, np.float64)

    def half(seq):
        out = []
        for q in seq:
            while (
                len(out) >= 2
                and (out[-1][0] - out[-2][0]) * (q[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (q[0] - out[-2][0])
                <= 0
            ):
                out.pop()
            out.append(q)
        return out

    lower, upper = half(p), half(reversed(p))
    return np.array(lower[:-1] + upper[:-1], np.float64)


def _min_area_rect(hull: np.ndarray):
    """cv2.minAreaRect by rotating calipers: (centre, unit axis u, unit axis v, (len_u, len_v))."""
    if len(hull) == 1:
        return hull[0], np.array([1.0, 0]), np.array([0, 1.0]), (0.0, 0.0)
    edges = np.roll(hull, -1, 0) - hull
    lens = np.linalg.norm(edges, axis=1)
    u = edges[lens > 0] / lens[lens > 0, None]
    v = np.stack([-u[:, 1], u[:, 0]], 1)
    pu, pv = hull @ u.T, hull @ v.T
    wu, wv = pu.max(0) - pu.min(0), pv.max(0) - pv.min(0)
    i = int(np.argmin(wu * wv))
    cu, cv = (pu[:, i].max() + pu[:, i].min()) / 2, (pv[:, i].max() + pv[:, i].min()) / 2
    return cu * u[i] + cv * v[i], u[i], v[i], (float(wu[i]), float(wv[i]))


def _corners(rect) -> list[list[float]]:
    c, u, v, (a, b) = rect
    return [(c + su * a / 2 * u + sv * b / 2 * v).tolist() for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def _mini_box(rect) -> tuple[np.ndarray, float]:
    pts = sorted(np.float32(_corners(rect)).tolist(), key=lambda p: p[0])
    i1, i4 = (0, 1) if pts[1][1] > pts[0][1] else (1, 0)
    i2, i3 = (2, 3) if pts[3][1] > pts[2][1] else (3, 2)
    return np.array([pts[i1], pts[i2], pts[i3], pts[i4]], np.float32), min(rect[3])


def _box_score_fast(bitmap: np.ndarray, box: np.ndarray) -> float:
    """Mean of the probability map inside the box (cv2.fillPoly mask + cv2.mean)."""
    h, w = bitmap.shape
    xmin = int(np.clip(np.floor(box[:, 0].min()), 0, w - 1))
    xmax = int(np.clip(np.ceil(box[:, 0].max()), 0, w - 1))
    ymin = int(np.clip(np.floor(box[:, 1].min()), 0, h - 1))
    ymax = int(np.clip(np.ceil(box[:, 1].max()), 0, h - 1))
    q = (box - [xmin, ymin]).astype(np.int32).astype(np.float64)
    ys, xs = np.mgrid[0 : ymax - ymin + 1, 0 : xmax - xmin + 1]
    nxt = np.roll(q, -1, 0)
    cross = [(b[0] - a[0]) * (ys - a[1]) - (b[1] - a[1]) * (xs - a[0]) for a, b in zip(q, nxt)]
    mask = np.all([c >= 0 for c in cross], 0) | np.all([c <= 0 for c in cross], 0)
    if not mask.any():
        return 0.0
    return float(bitmap[ymin : ymax + 1, xmin : xmax + 1][mask].mean())


def _unclip(rect, box: np.ndarray, ratio: float):
    """pyclipper's rounded offset of the box by area*ratio/perimeter, then its min-area rect:
    for a rectangle that is the same rectangle grown by the offset on every side."""
    x, y = box[:, 0].astype(np.float64), box[:, 1].astype(np.float64)
    area = abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
    length = np.linalg.norm(box - np.roll(box, -1, 0), axis=1).sum()
    if length == 0:
        return None
    d = area * ratio / length
    c, u, v, (a, b) = rect
    return c, u, v, (a + 2 * d, b + 2 * d)

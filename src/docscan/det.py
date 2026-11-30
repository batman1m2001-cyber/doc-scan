"""PP-OCRv6 text detection (DBNet) — pre/post-processing ported from
PaddleOCR ppocr/postprocess/db_postprocess.py and the PaddleX DetResizeForTest op."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pyclipper

from .common import imagenet_chw, session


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
        threads: int = 0,
    ):
        self.sess = session(model, threads)
        self.limit_side_len, self.limit_type, self.max_side_limit = limit_side_len, limit_type, max_side_limit
        self.thresh, self.box_thresh, self.unclip_ratio = thresh, box_thresh, unclip_ratio
        self.min_size, self.max_candidates = min_size, max_candidates

    # ------------------------------------------------------------ resize ---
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
        return cv2.resize(img, (rw, rh)) if (rh, rw) != (h, w) else img

    # -------------------------------------------------------------- run ---
    def __call__(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (boxes Nx4x2 float32 clockwise from top-left, scores N)."""
        h, w = img.shape[:2]
        x = imagenet_chw(self._resize(img))[None]
        pred = self.sess.run(None, {"x": x})[0][0, 0]
        return self._boxes_from_bitmap(pred, pred > self.thresh, w, h)

    def _boxes_from_bitmap(self, pred, bitmap, dest_w, dest_h):
        height, width = bitmap.shape
        contours, _ = cv2.findContours((bitmap * 255).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        boxes, scores = [], []
        for contour in contours[: self.max_candidates]:
            points, sside = _mini_box(contour)
            if sside < self.min_size:
                continue
            score = _box_score_fast(pred, points)
            if score < self.box_thresh:
                continue
            expanded = _unclip(points, self.unclip_ratio)
            if len(expanded) != 1:
                continue
            box, sside = _mini_box(np.array(expanded[0]).reshape(-1, 1, 2))
            if sside < self.min_size + 2:
                continue
            box[:, 0] = np.clip(np.round(box[:, 0] / width * dest_w), 0, dest_w)
            box[:, 1] = np.clip(np.round(box[:, 1] / height * dest_h), 0, dest_h)
            boxes.append(box)
            scores.append(score)
        if not boxes:
            return np.zeros((0, 4, 2), np.float32), np.zeros(0, np.float32)
        return np.array(boxes, np.float32), np.array(scores, np.float32)


def _mini_box(contour) -> tuple[np.ndarray, float]:
    rect = cv2.minAreaRect(contour)
    pts = sorted(cv2.boxPoints(rect).tolist(), key=lambda p: p[0])
    i1, i4 = (0, 1) if pts[1][1] > pts[0][1] else (1, 0)
    i2, i3 = (2, 3) if pts[3][1] > pts[2][1] else (3, 2)
    return np.array([pts[i1], pts[i2], pts[i3], pts[i4]], np.float32), min(rect[1])


def _box_score_fast(bitmap: np.ndarray, box: np.ndarray) -> float:
    h, w = bitmap.shape
    xmin = int(np.clip(np.floor(box[:, 0].min()), 0, w - 1))
    xmax = int(np.clip(np.ceil(box[:, 0].max()), 0, w - 1))
    ymin = int(np.clip(np.floor(box[:, 1].min()), 0, h - 1))
    ymax = int(np.clip(np.ceil(box[:, 1].max()), 0, h - 1))
    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), np.uint8)
    cv2.fillPoly(mask, [(box - [xmin, ymin]).astype(np.int32)], 1)
    return cv2.mean(bitmap[ymin : ymax + 1, xmin : xmax + 1], mask)[0]


def _unclip(box: np.ndarray, ratio: float):
    area = cv2.contourArea(box)
    length = cv2.arcLength(box, True)
    if length == 0:
        return []
    offset = pyclipper.PyclipperOffset()
    offset.AddPath(box.round().astype(np.int64).tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    return offset.Execute(area * ratio / length)

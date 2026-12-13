"""Line cropping, reading order, deskew."""

from __future__ import annotations

import numpy as np

from .imgproc import homography, warp_perspective_cubic


def crop_box(img: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Perspective-crop a 4-point box into an upright rectangle (PaddleOCR get_rotate_crop_image)."""
    pts = box.astype(np.float32)
    w = int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3])))
    h = int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2])))
    w, h = max(w, 1), max(h, 1)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    out = warp_perspective_cubic(img, homography(pts, dst), (w, h))
    if h / w >= 1.5:  # vertical text box -> lay it down
        out = np.rot90(out)
    return np.ascontiguousarray(out)


def box_angle(box: np.ndarray) -> float:
    """Angle (degrees) of the box's top edge; positive = clockwise in image coords."""
    dx, dy = box[1] - box[0]
    return float(np.degrees(np.arctan2(dy, dx)))


def estimate_skew(boxes: np.ndarray, min_width: float = 80) -> float:
    """Median top-edge angle over wide boxes (wide boxes give a reliable angle)."""
    angles = [box_angle(b) for b in boxes if np.linalg.norm(b[1] - b[0]) >= min_width]
    return float(np.median(angles)) if angles else 0.0


def rotate_points(boxes: np.ndarray, shape: tuple[int, ...], angle: float) -> np.ndarray:
    """Rotate box points by `angle` degrees counter-clockwise around the image centre
    (i.e. the same transform cv2.getRotationMatrix2D(center, angle) applies to the image)."""
    h, w = shape[:2]
    a, b = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    cx, cy = w / 2, h / 2
    m = np.array([[a, b, (1 - a) * cx - b * cy], [-b, a, b * cx + (1 - a) * cy]])
    pts = boxes.reshape(-1, 2)
    return (pts @ m[:, :2].T + m[:, 2]).reshape(boxes.shape).astype(np.float32)


def rotate90(img: np.ndarray, degrees: int) -> np.ndarray:
    """Rotate clockwise by a multiple of 90 degrees."""
    return np.ascontiguousarray(np.rot90(img, k=-(degrees // 90) % 4))


def rotate90_points(pts: np.ndarray, shape: tuple[int, ...], degrees: int) -> np.ndarray:
    """Where points of an image of `shape` land after rotate90(image, degrees)."""
    p = pts.reshape(-1, 2).astype(np.float32)
    h, w = shape[:2]
    for _ in range((degrees // 90) % 4):  # quarter turns clockwise
        p = np.stack([h - p[:, 1], p[:, 0]], 1)
        h, w = w, h
    return p.reshape(pts.shape)


def group_lines(boxes: np.ndarray, overlap: float = 0.5) -> list[list[int]]:
    """Group box indices into text lines (top-to-bottom), each line sorted left-to-right.

    Two boxes are on the same line when their vertical ranges overlap by > `overlap`
    of the smaller box height."""
    if len(boxes) == 0:
        return []
    ys = boxes[:, :, 1]
    top, bot = ys.min(1), ys.max(1)
    cx = boxes[:, :, 0].mean(1)
    order = np.argsort((top + bot) / 2)
    lines: list[list[int]] = []
    spans: list[tuple[float, float]] = []
    for i in order:
        placed = False
        for li in range(len(lines) - 1, max(len(lines) - 4, -1), -1):  # only look at recent lines
            t, b = spans[li]
            inter = min(b, bot[i]) - max(t, top[i])
            if inter > overlap * min(b - t, bot[i] - top[i]):
                lines[li].append(i)
                spans[li] = (min(t, top[i]), max(b, bot[i]))
                placed = True
                break
        if not placed:
            lines.append([i])
            spans.append((top[i], bot[i]))
    return [sorted(line, key=lambda j: cx[j]) for line in lines]

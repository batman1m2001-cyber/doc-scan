"""The few OpenCV routines the pipeline needs, in numpy/scipy (same conventions as cv2).

Images are uint8 HxWx3 BGR, like cv2. Sub-pixel results can differ from cv2 by a grey level
(cv2 uses fixed-point weights and 1/32-pixel coordinate steps); the geometry is the same.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def _u8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------- resize ---
def _linear_taps(n_in: int, n_out: int):
    """cv2 INTER_LINEAR: half-pixel centres, edges clamped."""
    src = np.maximum((np.arange(n_out) + 0.5) * (n_in / n_out) - 0.5, 0)
    i0 = np.minimum(np.floor(src).astype(np.intp), n_in - 1)
    f = np.where(i0 >= n_in - 1, 0, src - i0).astype(np.float32)
    return i0, np.minimum(i0 + 1, n_in - 1), f


def resize_linear(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """cv2.resize(img, (w, h)) with the default bilinear interpolation."""
    w, h = size
    if img.shape[:2] == (h, w):
        return img
    y0, y1, fy = _linear_taps(img.shape[0], h)
    x0, x1, fx = _linear_taps(img.shape[1], w)
    fy = fy.reshape((-1,) + (1,) * (img.ndim - 1))
    fx = fx.reshape((1, -1) + (1,) * (img.ndim - 2))
    a = img.astype(np.float32)
    t = a[y0] * (1 - fy) + a[y1] * fy
    out = t[:, x0] * (1 - fx) + t[:, x1] * fx
    return _u8(out) if img.dtype == np.uint8 else out


def _area_matrix(n_in: int, n_out: int) -> np.ndarray:
    """Row j averages source pixels over [j*s, (j+1)*s), partial pixels weighted by coverage."""
    s = n_in / n_out
    start = np.arange(n_out)[:, None] * s
    i = np.arange(n_in)[None, :]
    cover = np.clip(np.minimum(i + 1, start + s) - np.maximum(i, start), 0, None)
    return (cover / s).astype(np.float32)


def resize_area(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """cv2.resize(..., interpolation=cv2.INTER_AREA) for shrinking (enlarging falls back to bilinear)."""
    w, h = size
    hi, wi = img.shape[:2]
    if h > hi or w > wi:
        return resize_linear(img, size)
    my, mx = _area_matrix(hi, h), _area_matrix(wi, w)
    a = img.astype(np.float32)
    t = (my @ a.reshape(hi, -1)).reshape(h, wi, -1)  # rows
    out = np.einsum("jw,hwc->hjc", mx, t).reshape((h, w) + img.shape[2:])  # columns
    return _u8(out) if img.dtype == np.uint8 else out


# ------------------------------------------------------------- colour, Otsu ---
def gray(img: np.ndarray) -> np.ndarray:
    """cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)."""
    if img.ndim == 2:
        return img
    return _u8(img[..., 0] * 0.114 + img[..., 1] * 0.587 + img[..., 2] * 0.299)


def otsu_ink(g: np.ndarray) -> np.ndarray:
    """cv2.threshold(g, 0, 1, THRESH_BINARY_INV + THRESH_OTSU)[1]: 1 where the pixel is dark."""
    p = np.bincount(g.ravel(), minlength=256).astype(np.float64) / g.size
    i = np.arange(256)
    q1 = np.cumsum(p)
    m1 = np.cumsum(i * p)
    q2 = 1 - q1
    ok = (np.minimum(q1, q2) >= 1.19e-7) & (np.maximum(q1, q2) <= 1 - 1.19e-7)
    with np.errstate(divide="ignore", invalid="ignore"):
        mu1 = m1 / q1
        mu2 = (m1[-1] - m1) / q2
        sigma = np.where(ok, q1 * q2 * (mu1 - mu2) ** 2, 0)
    t = int(np.argmax(sigma)) if sigma.max() > 0 else 0
    return (g <= t).astype(np.uint8)


# ------------------------------------------------------------------- warping ---
def homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """cv2.getPerspectiveTransform: the 3x3 matrix sending 4 src points onto 4 dst points."""
    a = np.zeros((8, 8))
    b = np.zeros(8)
    for k, ((x, y), (u, v)) in enumerate(zip(src.astype(np.float64), dst.astype(np.float64))):
        a[k] = [x, y, 1, 0, 0, 0, -u * x, -u * y]
        a[k + 4] = [0, 0, 0, x, y, 1, -v * x, -v * y]
        b[k], b[k + 4] = u, v
    return np.append(np.linalg.solve(a, b), 1).reshape(3, 3)


def _cubic(t: np.ndarray, a: float = -0.75) -> list[np.ndarray]:
    """cv2's bicubic weights for the 4 taps around a sample at fraction t."""
    w0 = ((a * (t + 1) - 5 * a) * (t + 1) + 8 * a) * (t + 1) - 4 * a
    w1 = ((a + 2) * t - (a + 3)) * t * t + 1
    w2 = ((a + 2) * (1 - t) - (a + 3)) * (1 - t) * (1 - t) + 1
    return [w0, w1, w2, 1 - w0 - w1 - w2]


def warp_perspective_cubic(img: np.ndarray, m: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """cv2.warpPerspective(img, m, size, flags=INTER_CUBIC, borderMode=BORDER_REPLICATE)."""
    w, h = size
    inv = np.linalg.inv(m)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    den = inv[2, 0] * xs + inv[2, 1] * ys + inv[2, 2]
    sx = (inv[0, 0] * xs + inv[0, 1] * ys + inv[0, 2]) / den
    sy = (inv[1, 0] * xs + inv[1, 1] * ys + inv[1, 2]) / den
    # cv2 snaps sample positions to 1/32 pixel
    qx, qy = np.rint(sx * 32).astype(np.int64), np.rint(sy * 32).astype(np.int64)
    ix, iy = qx >> 5, qy >> 5
    wx, wy = _cubic((qx & 31) / 32.0), _cubic((qy & 31) / 32.0)
    hi, wi = img.shape[:2]
    a = img.astype(np.float32)
    out = np.zeros((h, w) + img.shape[2:], np.float32)
    for dy in range(4):
        rows = np.clip(iy + dy - 1, 0, hi - 1)
        for dx in range(4):
            cols = np.clip(ix + dx - 1, 0, wi - 1)
            wgt = (wy[dy] * wx[dx]).astype(np.float32)
            out += a[rows, cols] * (wgt[..., None] if img.ndim == 3 else wgt)
    return _u8(out)


def remap_linear(img: np.ndarray, map_x: np.ndarray, map_y: np.ndarray, border: float = 255) -> np.ndarray:
    """cv2.remap(img, map_x, map_y, INTER_LINEAR, borderMode=BORDER_CONSTANT, borderValue=border)."""
    coords = np.stack([map_y, map_x])
    chans = img[..., None] if img.ndim == 2 else img
    out = np.stack(
        [
            ndimage.map_coordinates(
                chans[..., c].astype(np.float32), coords, order=1, mode="constant", cval=border, prefilter=False
            )
            for c in range(chans.shape[2])
        ],
        -1,
    )
    return _u8(out if img.ndim == 3 else out[..., 0])


def interp_matrix(n_in: int, n_out: int) -> np.ndarray:
    """Linear interpolation n_in -> n_out samples with align_corners (end samples on end pixels)."""
    pos = np.linspace(0, n_in - 1, n_out)
    i0 = np.minimum(np.floor(pos).astype(np.intp), n_in - 2) if n_in > 1 else np.zeros(n_out, np.intp)
    f = pos - i0
    m = np.zeros((n_out, n_in), np.float32)
    m[np.arange(n_out), i0] = 1 - f
    if n_in > 1:
        m[np.arange(n_out), i0 + 1] += f
    return m

"""A small ONNX interpreter in numpy: exactly the operators the doc-scan models use.

A model is <name>.json (graph: nodes with op, inputs, outputs, attributes) + <name>.npz
(weights), written by tools/onnx2np.py. Semantics follow the ONNX operator spec (opset 17-20).
Convolutions are a sum of one matrix product per kernel offset, so the work goes to BLAS.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.special import erf


class Net:
    def __init__(self, path: Path | str):
        path = Path(path)
        g = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        with np.load(path.with_suffix(".npz")) as w:
            arrays = {k: w[k] for k in w.files}
        self.consts = {name: arrays[key] for name, key in g["init"].items()}
        self.inputs, self.outputs = g["inputs"], g["outputs"]
        self.nodes = []
        for n in g["nodes"]:
            attr = {k: arrays[v["tensor"]] if isinstance(v, dict) else v for k, v in n["attr"].items()}
            self.nodes.append((OPS[n["op"]], n["in"], n["out"], attr))
        # free each intermediate after its last use (activations of a full page are large)
        last = {}
        for i, (_, ins, _, _) in enumerate(self.nodes):
            for name in ins:
                last[name] = i
        keep = set(self.outputs) | set(self.consts)
        self.drop = [
            [n for n in ins if last.get(n) == i and n not in keep] for i, (_, ins, _, _) in enumerate(self.nodes)
        ]

    def __call__(self, **feeds: np.ndarray) -> list[np.ndarray]:
        env = dict(self.consts)
        env.update(feeds)
        for (fn, ins, outs, attr), drop in zip(self.nodes, self.drop):
            res = fn(*[env[n] if n else None for n in ins], **attr)
            if not isinstance(res, tuple):
                res = (res,)
            for name, value in zip(outs, res):
                if name:
                    env[name] = value
            for name in drop:
                env.pop(name, None)
        return [env[n] for n in self.outputs]


# ------------------------------------------------------------------ convolution ---
def _same_upper(size: int, k: int, s: int, d: int) -> tuple[int, int]:
    out = -(-size // s)
    total = max(0, (out - 1) * s + (k - 1) * d + 1 - size)
    return total // 2, total - total // 2


def _pad_hw(x, kh, kw, strides, dilations, pads, auto_pad, value=0.0):
    sh, sw = strides
    dh, dw = dilations
    if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
        (t, b), (left, r) = _same_upper(x.shape[2], kh, sh, dh), _same_upper(x.shape[3], kw, sw, dw)
        if auto_pad == "SAME_LOWER":
            t, b, left, r = b, t, r, left
    else:
        t, left, b, r = pads
    if t or b or left or r:
        x = np.pad(x, ((0, 0), (0, 0), (t, b), (left, r)), constant_values=value)
    ho = (x.shape[2] - dh * (kh - 1) - 1) // sh + 1
    wo = (x.shape[3] - dw * (kw - 1) - 1) // sw + 1
    return x, ho, wo


def _taps(x, kh, kw, ho, wo, strides, dilations):
    """(i, j, x sampled at kernel offset (i, j)) for every offset: N x C x ho x wo views."""
    sh, sw = strides
    dh, dw = dilations
    for i in range(kh):
        for j in range(kw):
            yield i, j, x[:, :, i * dh : i * dh + sh * (ho - 1) + 1 : sh, j * dw : j * dw + sw * (wo - 1) + 1 : sw]


def conv(
    x, w, b=None, *, group=1, strides=(1, 1), dilations=(1, 1), pads=(0, 0, 0, 0), auto_pad="NOTSET", kernel_shape=None
):
    n, c = x.shape[:2]
    co, ci, kh, kw = w.shape
    x, ho, wo = _pad_hw(x, kh, kw, strides, dilations, pads, auto_pad)
    if group == 1:
        if kh == kw == 1 and tuple(strides) == (1, 1):
            y = np.matmul(w.reshape(co, ci), x.reshape(n, c, -1))
        else:
            # BLAS needs contiguous operands: w[:, :, i, j] is strided, so lay the kernel out kh x kw x co x ci
            wt = np.ascontiguousarray(w.transpose(2, 3, 0, 1))
            y = np.zeros((n, co, ho * wo), np.float32)
            for i, j, tap in _taps(x, kh, kw, ho, wo, strides, dilations):
                y += np.matmul(wt[i, j], tap.reshape(n, c, -1))
        y = y.reshape(n, co, ho, wo)
    elif group == c == co and ci == 1:  # depthwise
        y = np.zeros((n, c, ho, wo), np.float32)
        for i, j, tap in _taps(x, kh, kw, ho, wo, strides, dilations):
            y += tap * w[:, 0, i, j][None, :, None, None]
    else:
        raise NotImplementedError(f"conv with group={group}")
    if b is not None:
        y += b.reshape(1, -1, 1, 1)
    return y


def conv_transpose(x, w, b=None, *, group=1, strides=(1, 1), dilations=(1, 1), pads=(0, 0, 0, 0), **_):
    if group != 1 or tuple(dilations) != (1, 1):
        raise NotImplementedError("conv_transpose with groups/dilation")
    n, c, h, wd = x.shape
    _, co, kh, kw = w.shape
    sh, sw = strides
    y = np.zeros((n, co, (h - 1) * sh + kh, (wd - 1) * sw + kw), np.float32)
    flat = x.reshape(n, c, -1)
    wt = np.ascontiguousarray(w.transpose(2, 3, 1, 0))  # kh x kw x co x ci, contiguous for BLAS
    for i in range(kh):
        for j in range(kw):
            y[:, :, i : i + sh * (h - 1) + 1 : sh, j : j + sw * (wd - 1) + 1 : sw] += np.matmul(wt[i, j], flat).reshape(
                n, co, h, wd
            )
    t, left, bt, r = pads
    y = y[:, :, t : y.shape[2] - bt, left : y.shape[3] - r]
    if b is not None:
        y += b.reshape(1, -1, 1, 1)
    return y


def max_pool(
    x, *, kernel_shape, strides=(1, 1), pads=(0, 0, 0, 0), auto_pad="NOTSET", dilations=(1, 1), ceil_mode=0, **_
):
    if ceil_mode:
        raise NotImplementedError("max_pool ceil_mode")
    kh, kw = kernel_shape
    x, ho, wo = _pad_hw(x, kh, kw, strides, dilations, pads, auto_pad, value=-np.inf)
    y = None
    for _, _, tap in _taps(x, kh, kw, ho, wo, strides, dilations):
        y = tap.copy() if y is None else np.maximum(y, tap)
    return y


def avg_pool(x, *, kernel_shape, strides=(1, 1), pads=(0, 0, 0, 0), ceil_mode=0, count_include_pad=0, **_):
    if ceil_mode or any(pads):
        raise NotImplementedError("avg_pool with padding / ceil_mode")
    kh, kw = kernel_shape
    x, ho, wo = _pad_hw(x, kh, kw, strides, (1, 1), pads, "NOTSET")
    y = np.zeros(x.shape[:2] + (ho, wo), np.float32)
    for _, _, tap in _taps(x, kh, kw, ho, wo, strides, (1, 1)):
        y += tap
    return y / (kh * kw)


# ---------------------------------------------------------------------- resize ---
def _linear_matrix(n_in: int, n_out: int, mode: str) -> np.ndarray:
    """n_out x n_in matrix of 1-D linear interpolation weights."""
    o = np.arange(n_out, dtype=np.float64)
    if mode == "align_corners":
        src = o * (n_in - 1) / (n_out - 1) if n_out > 1 else np.zeros_like(o)
    elif mode == "asymmetric":
        src = o * n_in / n_out
    else:  # half_pixel
        src = (o + 0.5) * n_in / n_out - 0.5
    src = np.clip(src, 0, n_in - 1)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, n_in - 1)
    f = src - lo
    m = np.zeros((n_out, n_in))
    np.add.at(m, (np.arange(n_out), lo), 1 - f)
    np.add.at(m, (np.arange(n_out), hi), f)
    return m.astype(np.float32)


def resize(
    x,
    roi=None,
    scales=None,
    sizes=None,
    *,
    mode="nearest",
    coordinate_transformation_mode="half_pixel",
    nearest_mode="round_prefer_floor",
    axes=None,
    **_,
):
    h, w = x.shape[2:]
    if sizes is not None and len(sizes):
        oh, ow = (int(v) for v in sizes[-2:])
    else:
        sh, sw = (float(v) for v in scales[-2:])
        oh, ow = int(np.floor(h * sh)), int(np.floor(w * sw))
    if mode == "nearest":
        if coordinate_transformation_mode != "asymmetric" or nearest_mode != "floor":
            raise NotImplementedError("nearest resize other than asymmetric/floor")
        iy = np.minimum((np.arange(oh) * h / oh).astype(int), h - 1)
        ix = np.minimum((np.arange(ow) * w / ow).astype(int), w - 1)
        return x[:, :, iy][:, :, :, ix]
    my = _linear_matrix(h, oh, coordinate_transformation_mode)
    mx = _linear_matrix(w, ow, coordinate_transformation_mode)
    return np.matmul(np.matmul(my, x), mx.T)


# ------------------------------------------------------------------------- GRU ---
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def gru(
    x, w, r, b=None, sequence_lens=None, initial_h=None, *, hidden_size, direction="forward", linear_before_reset=0, **_
):
    """ONNX GRU, gates in z, r, h order. x: seq x batch x input."""
    seq, batch, _ = x.shape
    dirs = w.shape[0]
    hs = hidden_size
    y = np.zeros((seq, dirs, batch, hs), np.float32)
    y_h = np.zeros((dirs, batch, hs), np.float32)
    for d in range(dirs):
        wb, rb = (b[d, : 3 * hs], b[d, 3 * hs :]) if b is not None else (0.0, np.zeros(3 * hs, np.float32))
        xw = np.matmul(x, w[d].T) + wb  # seq x batch x 3H
        h = initial_h[d] if initial_h is not None else np.zeros((batch, hs), np.float32)
        steps = range(seq - 1, -1, -1) if (direction == "reverse" or d == 1) else range(seq)
        rz, rr, rh = r[d][:hs], r[d][hs : 2 * hs], r[d][2 * hs :]
        for t in steps:
            xz, xr, xh = xw[t, :, :hs], xw[t, :, hs : 2 * hs], xw[t, :, 2 * hs :]
            z = _sigmoid(xz + h @ rz.T + rb[:hs])
            rt = _sigmoid(xr + h @ rr.T + rb[hs : 2 * hs])
            if linear_before_reset:
                n = np.tanh(xh + rt * (h @ rh.T + rb[2 * hs :]))
            else:
                n = np.tanh(xh + (rt * h) @ rh.T + rb[2 * hs :])
            h = (1 - z) * n + z * h
            y[t, d] = h
        y_h[d] = h
    return y, y_h


# --------------------------------------------------------------------- the rest ---
def _axes(axes, rank):
    return tuple(int(a) % rank for a in np.atleast_1d(axes))


def _unsqueeze(x, axes):
    rank = x.ndim + len(np.atleast_1d(axes))
    for a in sorted(_axes(axes, rank)):
        x = np.expand_dims(x, a)
    return x


def _slice(x, starts, ends, axes=None, steps=None):
    axes = range(len(starts)) if axes is None else axes
    steps = [1] * len(starts) if steps is None else steps
    idx = [slice(None)] * x.ndim
    for s, e, a, st in zip(starts, ends, axes, steps):
        idx[int(a) % x.ndim] = slice(int(s), int(e), int(st))
    return x[tuple(idx)]


def _reshape(x, shape, allowzero=0):
    shape = [int(v) for v in shape]
    if not allowzero:
        shape = [x.shape[i] if v == 0 else v for i, v in enumerate(shape)]
    return x.reshape(shape)


def _softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def _gemm(a, b, c=None, alpha=1.0, beta=1.0, transA=0, transB=0):
    y = alpha * np.matmul(a.T if transA else a, b.T if transB else b)
    return y + beta * c if c is not None else y


def _batch_norm(x, scale, b, mean, var, epsilon=1e-5, **_):
    shape = (1, -1) + (1,) * (x.ndim - 2)
    k = (scale / np.sqrt(var + epsilon)).reshape(shape)
    return (x - mean.reshape(shape)) * k + b.reshape(shape)


def _pad(x, pads, constant_value=None, axes=None, mode="constant"):
    rank = x.ndim
    pads = [int(v) for v in pads]
    axes = range(rank) if axes is None else _axes(axes, rank)
    width = [(0, 0)] * rank
    for k, a in enumerate(axes):
        width[a] = (pads[k], pads[k + len(axes)])
    if mode == "constant":
        return np.pad(x, width, constant_values=0 if constant_value is None else constant_value)
    return np.pad(x, width, mode={"reflect": "reflect", "edge": "edge", "wrap": "wrap"}[mode])


OPS = {
    "Conv": conv,
    "ConvTranspose": conv_transpose,
    "MaxPool": max_pool,
    "AveragePool": avg_pool,
    "GlobalAveragePool": lambda x: x.mean(axis=(2, 3), keepdims=True),
    "BatchNormalization": _batch_norm,
    "Resize": resize,
    "GRU": gru,
    "Gemm": _gemm,
    "MatMul": np.matmul,
    "Add": np.add,
    "Mul": np.multiply,
    "Relu": lambda x: np.maximum(x, 0),
    "PRelu": lambda x, s: np.where(x < 0, x * s, x),
    "Sigmoid": _sigmoid,
    "Tanh": np.tanh,
    "HardSigmoid": lambda x, alpha=0.2, beta=0.5: np.clip(alpha * x + beta, 0, 1),
    "HardSwish": lambda x: x * np.clip(x / 6 + 0.5, 0, 1),
    "Gelu": lambda x, approximate="none": (0.5 * x * (1 + erf(x / np.sqrt(2)))).astype(np.float32),
    "Softmax": _softmax,
    "ReduceMean": lambda x, axes=None, keepdims=1, **_: x.mean(
        axis=None if axes is None else _axes(axes, x.ndim), keepdims=bool(keepdims)
    ),
    "Pad": _pad,
    "Reshape": _reshape,
    "Flatten": lambda x, axis=1: x.reshape(int(np.prod(x.shape[:axis])), -1),
    "Transpose": lambda x, perm=None: np.transpose(x, perm),
    "Concat": lambda *xs, axis: np.concatenate(xs, axis=axis),
    "Squeeze": lambda x, axes=None: np.squeeze(x, axis=None if axes is None else _axes(axes, x.ndim)),
    "Unsqueeze": _unsqueeze,
    "Shape": lambda x, **_: np.array(x.shape, np.int64),
    "Gather": lambda x, i, axis=0: np.take(x, i, axis=axis),
    "Slice": _slice,
    "Expand": lambda x, shape: np.broadcast_to(x, np.broadcast_shapes(x.shape, tuple(int(v) for v in shape))).copy(),
    "Tile": lambda x, reps: np.tile(x, [int(v) for v in reps]),
    "ConstantOfShape": lambda shape, value=None: np.full(
        [int(v) for v in shape],
        0.0 if value is None else value.reshape(-1)[0],
        dtype=np.float32 if value is None else value.dtype,
    ),
    "Constant": lambda value: value,
    "Identity": lambda x: x,
}

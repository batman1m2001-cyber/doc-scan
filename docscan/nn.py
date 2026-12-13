"""A small ONNX interpreter in numpy: exactly the operators the doc-scan models use.

A model is <name>.json (graph: nodes with op, inputs, outputs, attributes) + <name>.npz
(weights), written by tools/onnx2np.py. Semantics follow the ONNX operator spec (opset 17-20).
Convolutions are a sum of one matrix product per kernel offset, so the work goes to BLAS.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import expit

# ---------------------------------------------------------------- memory reuse ---
# A fresh large array costs more than the arithmetic that fills it: the OS hands out zeroed pages
# one fault at a time (~2 GB/s on Windows), and that also throttles several processes at once.
# So activations are recycled: when the interpreter drops an intermediate nobody else references,
# its buffer goes to a free list, and the next array of the same size takes it.
ARENA_MAX = 1 << 30  # bytes kept for reuse
ARENA_DEPTH = 3  # buffers kept per size: sizes nobody asks for again must not pile up
ARENA_MIN = 1 << 14  # elements; smaller arrays come cheaply from the heap
_FREE: dict[int, list] = {}
_free_bytes = 0


def _empty(shape) -> np.ndarray:
    """Uninitialised float32 array, from the free list when one of that size is there."""
    global _free_bytes
    shape = tuple(int(v) for v in shape)
    stack = _FREE.get(int(np.prod(shape)))
    if stack:
        a = stack.pop()
        _free_bytes -= a.nbytes
        a.shape = shape
        return a
    return np.empty(shape, np.float32)


def _release(a) -> None:
    """Give a buffer back. Only for arrays no one else holds (the caller checks that)."""
    global _free_bytes
    if (
        isinstance(a, np.ndarray)
        and a.dtype == np.float32
        and a.base is None
        and a.flags.owndata
        and a.flags.c_contiguous
        and a.size >= ARENA_MIN
        and _free_bytes + a.nbytes <= ARENA_MAX
    ):
        stack = _FREE.setdefault(a.size, [])
        if len(stack) < ARENA_DEPTH:
            stack.append(a)
            _free_bytes += a.nbytes


def _f32(x) -> bool:
    return isinstance(x, np.ndarray) and x.dtype == np.float32


THREADS = os.cpu_count() or 1  # for element-wise work on page-sized arrays; worker processes set 1
PAR_MIN = 1 << 21  # elements from which splitting across threads pays
_POOL = None


def _bands(h: int):
    """Row ranges, one per thread (numpy releases the GIL inside its loops, so threads do run in parallel)."""
    k = min(THREADS, h)
    edges = [h * i // k for i in range(k + 1)]
    return [(a, b) for a, b in zip(edges, edges[1:]) if b > a]


def _run(jobs):
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(THREADS)
    for f in [_POOL.submit(j) for j in jobs]:
        f.result()


def _big(x) -> bool:
    return THREADS > 1 and isinstance(x, np.ndarray) and x.ndim == 4 and x.size >= PAR_MIN and x.dtype == np.float32


BLOCK = 1 << 15  # elements per step of a multi-pass op: the passes then run inside the core's cache


def _blocks(x, a, b):
    """Row ranges inside [a, b) of about BLOCK elements each."""
    step = max(1, BLOCK // max(1, x.size // x.shape[2]))
    return [(r, min(b, r + step)) for r in range(a, b, step)]


def _unary(fn):
    """fn(x, out) over cache-sized row blocks, bands of them in parallel when x is page-sized.
    `inplace=True` (set by Net when nothing else reads x) overwrites x instead of filling a new buffer."""

    def op(x, inplace=False, **_):
        if not _f32(x):
            return fn(x, np.empty_like(x))
        out = x if inplace else _empty(x.shape)
        if x.ndim != 4:
            fn(x, out)
            return out

        def band(a, b):
            for r0, r1 in _blocks(x, a, b):
                fn(x[:, :, r0:r1], out[:, :, r0:r1])

        if _big(x):
            _run([lambda a=a, b=b: band(a, b) for a, b in _bands(x.shape[2])])
        else:
            band(0, x.shape[2])
        return out

    op.unary = True
    return op


def _binary(ufunc):
    def op(x, y):
        if _f32(y) and not (_f32(x) and x.size >= y.size):
            x, y = y, x  # add and multiply commute: x is the large operand
        if not (_f32(x) and _f32(y)) or y.ndim > x.ndim or np.broadcast_shapes(x.shape, y.shape) != x.shape:
            return ufunc(x, y)
        out = _empty(x.shape)
        if _big(x):
            whole = y.ndim < 3 or y.shape[-2] == 1  # y does not vary along the rows
            _run(
                [
                    lambda a=a, b=b: ufunc(x[:, :, a:b], y if whole else y[..., a:b, :], out=out[:, :, a:b])
                    for a, b in _bands(x.shape[2])
                ]
            )
        else:
            ufunc(x, y, out=out)
        return out

    return op


class Net:
    def __init__(self, path: Path | str):
        path = Path(path)
        g = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        with np.load(path.with_suffix(".npz")) as w:
            arrays = {k: w[k] for k in w.files}
        self.consts = {name: arrays[key] for name, key in g["init"].items()}
        self.inputs, self.outputs = g["inputs"], g["outputs"]
        nodes = []
        for n in g["nodes"]:
            attr = {k: arrays[v["tensor"]] if isinstance(v, dict) else v for k, v in n["attr"].items()}
            nodes.append([n["op"], list(n["in"]), list(n["out"]), attr])
        nodes = self._fold_constants(nodes)
        nodes = self._fuse_bias(nodes)
        self.nodes = [(OPS[op], ins, outs, attr) for op, ins, outs, attr in nodes]
        # free each intermediate after its last use (activations of a full page are large)
        last = {}
        for i, (_, ins, _, _) in enumerate(self.nodes):
            for name in ins:
                last[name] = i
        keep = set(self.outputs) | set(self.consts)
        self.drop = [
            [n for n in ins if last.get(n) == i and n not in keep] for i, (_, ins, _, _) in enumerate(self.nodes)
        ]
        # an activation whose input dies with it can overwrite that input
        self.inplace = [
            getattr(fn, "unary", False) and ins[0] in drop and ins.count(ins[0]) == 1
            for (fn, ins, _, _), drop in zip(self.nodes, self.drop)
        ]

    def _fold_constants(self, nodes):
        """Run once, at load, every node that only reads constants (bias reshapes, shape arithmetic)."""
        out = []
        for op, ins, outs, attr in nodes:
            if all(i == "" or i in self.consts for i in ins) and op not in ("Conv", "ConvTranspose", "GRU"):
                res = OPS[op](*[self.consts[i] if i else None for i in ins], **attr)
                for name, value in zip(outs, res if isinstance(res, tuple) else (res,)):
                    if name:
                        self.consts[name] = np.asarray(value)
            else:
                out.append([op, ins, outs, attr])
        return out

    def _fuse_bias(self, nodes):
        """Conv -> Add(per-channel constant) becomes the convolution's bias: one pass less over the activation."""
        uses: dict = {}
        for _, ins, _, _ in nodes:
            for i in ins:
                uses[i] = uses.get(i, 0) + 1
        made = {o: n for n in nodes for o in n[2]}
        dead = set()
        for k, (op, ins, outs, _) in enumerate(nodes):
            if op != "Add" or len(ins) != 2:
                continue
            for x, c in (ins, ins[::-1]):
                src = made.get(x)
                if (
                    src is not None
                    and src[0] in ("Conv", "ConvTranspose")
                    and c in self.consts
                    and uses[x] == 1
                    and x not in self.outputs
                    and (len(src[1]) < 3 or src[1][2] == "")
                ):
                    bias = self.consts[c]
                    channels = self.consts[src[1][1]].shape[0 if src[0] == "Conv" else 1] * (
                        src[3].get("group", 1) if src[0] == "ConvTranspose" else 1
                    )
                    if bias.size == channels and bias.shape[-3:] == (channels, 1, 1):
                        name = f"{outs[0]}/bias"
                        self.consts[name] = np.ascontiguousarray(bias.reshape(-1), np.float32)
                        src[1][:] = [src[1][0], src[1][1], name]
                        src[2][0] = outs[0]
                        made[outs[0]] = src
                        dead.add(k)
                        break
        return [n for k, n in enumerate(nodes) if k not in dead]

    def __call__(self, **feeds: np.ndarray) -> list[np.ndarray]:
        env = dict(self.consts)
        env.update(feeds)
        for (fn, ins, outs, attr), drop, inplace in zip(self.nodes, self.drop, self.inplace):
            if inplace:
                x = env[ins[0]]  # refs: env, x, getrefcount's argument
                ours = sys.getrefcount(x) == 3 and x.base is None and x.flags.owndata
                res = fn(x, inplace=ours, **attr)
                del x
            else:
                res = fn(*[env[n] if n else None for n in ins], **attr)
            if not isinstance(res, tuple):
                res = (res,)
            for name, value in zip(outs, res):
                if name:
                    env[name] = value
            for name in drop:
                value = env.pop(name, None)
                if value is not None and sys.getrefcount(value) == 2:  # ours alone: no view, no caller, not reused
                    _release(value)
            del res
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
        if _f32(x):
            h, wd = x.shape[2:]
            xp = _empty((x.shape[0], x.shape[1], h + t + b, wd + left + r))
            xp[:, :, :t], xp[:, :, t + h :], xp[:, :, :, :left], xp[:, :, :, left + wd :] = value, value, value, value
            xp[:, :, t : t + h, left : left + wd] = x
            x = xp
        else:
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


IM2COL_BYTES = 1 << 20  # column buffer per GEMM: stays in the core's cache (several processes share the RAM bus)


def _conv_im2col(x, w, ho, wo, strides, dilations):
    """One GEMM per chunk of images: (co x ci*kh*kw) @ (ci*kh*kw x images*ho*wo). One big product keeps
    BLAS busy; summing a product per kernel offset re-reads the output kh*kw times and is ~1.5x slower."""
    n = x.shape[0]
    co, ci, kh, kw = w.shape
    sh, dh = strides[0], dilations[0]
    k = ci * kh * kw
    w2 = w.reshape(co, k)
    rows = max(1, IM2COL_BYTES // (k * wo * 4))  # output rows of one image that fit the buffer
    per, block = (max(1, rows // ho), ho) if rows >= ho else (1, rows)  # whole images, or row blocks of one
    y = _empty((n, co, ho, wo))
    cols = out = None
    for s in range(0, n, per):
        for r0 in range(0, ho, block):
            r1 = min(ho, r0 + block)
            xs = x[s : s + per, :, r0 * sh : (r1 - 1) * sh + dh * (kh - 1) + 1]  # input rows these outputs read
            m, hr = xs.shape[0], r1 - r0
            if cols is None or cols.shape[3:5] != (m, hr):
                cols, out = np.empty((ci, kh, kw, m, hr, wo), np.float32), np.empty((co, m * hr * wo), np.float32)
            for i, j, tap in _taps(xs, kh, kw, hr, wo, strides, dilations):
                cols[:, i, j] = tap.transpose(1, 0, 2, 3)
            np.matmul(w2, cols.reshape(k, -1), out=out)
            y[s : s + m, :, r0:r1] = out.reshape(co, m, hr, wo).transpose(1, 0, 2, 3)
    return y


def conv(
    x, w, b=None, *, group=1, strides=(1, 1), dilations=(1, 1), pads=(0, 0, 0, 0), auto_pad="NOTSET", kernel_shape=None
):
    n, c = x.shape[:2]
    co, ci, kh, kw = w.shape
    x0 = x
    x, ho, wo = _pad_hw(x, kh, kw, strides, dilations, pads, auto_pad)
    if group == 1:
        if kh == kw == 1 and tuple(strides) == (1, 1):
            y = _empty((n, co, ho * wo))
            np.matmul(w.reshape(co, ci), x.reshape(n, c, -1), out=y)
            y.shape = (n, co, ho, wo)
        else:
            y = _conv_im2col(x, w, ho, wo, strides, dilations)
    elif group == c == co and ci == 1:  # depthwise
        y = _empty((n, c, ho, wo))
        bands = _bands(c) if THREADS > 1 and y.size >= PAR_MIN else [(0, c)]
        tmps = [np.empty((n, b - a, max(1, BLOCK // max(1, n * (b - a) * wo)), wo), np.float32) for a, b in bands]

        def channels(a, b, tmp):
            wk = [w[a:b, 0, i, j][None, :, None, None] for i in range(kh) for j in range(kw)]
            step = max(1, BLOCK // max(1, n * (b - a) * wo))
            sh, dh = strides[0], dilations[0]
            for r0 in range(0, ho, step):  # every tap of a block while it is in cache
                r1 = min(ho, r0 + step)
                xs = x[:, a:b, r0 * sh : (r1 - 1) * sh + dh * (kh - 1) + 1]
                ya, ta = y[:, a:b, r0:r1], tmp[:, :, : r1 - r0]
                for (i, j, tap), wt in zip(_taps(xs, kh, kw, r1 - r0, wo, strides, dilations), wk):
                    if i == j == 0:
                        np.multiply(tap, wt, out=ya)
                    else:
                        np.multiply(tap, wt, out=ta)
                        ya += ta

        if len(bands) > 1:
            _run([lambda a=a, b=b, t=t: channels(a, b, t) for (a, b), t in zip(bands, tmps)])
        else:
            channels(0, c, tmps[0])
    else:
        raise NotImplementedError(f"conv with group={group}")
    if x is not x0:
        _release(x)  # the padded copy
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
def _gelu(x, out):
    """0.5 x (1 + erf(x / sqrt 2)); `out` may be x itself.

    erf by Abramowitz & Stegun 7.1.26 (absolute error < 1.5e-7, float32 resolution) in numpy's own
    vectorised loops: scipy.special.erf is scalar code that keeps the GIL, so threads could not share it.
    With u = |x| / sqrt 2:  gelu = 0.5 (x + |x| (1 - poly(t) exp(-u^2))),  t = 1 / (1 + p u)."""
    ax = np.abs(x)
    t = ax * np.float32(0.3275911 / np.sqrt(2))
    t += 1
    np.reciprocal(t, out=t)
    q = t * np.float32(1.061405429)
    for c in (-1.453152027, 1.421413741, -0.284496736, 0.254829592):
        q += np.float32(c)
        q *= t
    np.square(ax, out=t)
    t *= np.float32(-0.5)
    np.exp(t, out=t)
    q *= t
    np.subtract(1, q, out=q)
    q *= ax
    q += x
    return np.multiply(q, np.float32(0.5), out=out)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


_GRU_WEIGHTS: dict = {}


def _gru_weights(w, r):
    """Transposed, contiguous GRU weights, prepared once per model (the decoder calls its GRU
    one step at a time, thousands of times a page)."""
    hit = _GRU_WEIGHTS.get((id(w), id(r)))
    if hit is None or hit[0] is not w or hit[1] is not r:  # keep w, r alive so their ids stay theirs
        wt = [np.ascontiguousarray(w[d].T) for d in range(w.shape[0])]
        hit = (w, r, wt, np.ascontiguousarray(r.transpose(0, 2, 1)))  # input x 3H, dirs x H x 3H
        _GRU_WEIGHTS[(id(w), id(r))] = hit
    return hit[2], hit[3]


def gru(
    x, w, r, b=None, sequence_lens=None, initial_h=None, *, hidden_size, direction="forward", linear_before_reset=0, **_
):
    """ONNX GRU, gates in z, r, h order. x: seq x batch x input.

    Both directions of a bidirectional GRU advance together (one batched product per step), and the
    three recurrent products of a step are one: the loop is sequential, so fewer, larger calls win."""
    seq, batch, _ = x.shape
    dirs, hs = w.shape[0], hidden_size
    back = [direction == "reverse" or d == 1 for d in range(dirs)]
    b = b if b is not None else np.zeros((dirs, 6 * hs), np.float32)
    wb, rb = b[:, None, : 3 * hs], b[:, None, 3 * hs :]  # dirs x 1 x 3H
    wt, rt_ = _gru_weights(w, r)
    xw = np.stack([_matmul(x[::-1] if back[d] else x, wt[d]) + wb[d] for d in range(dirs)], 1)  # seq x dirs x B x 3H
    h = initial_h.astype(np.float32) if initial_h is not None else np.zeros((dirs, batch, hs), np.float32)
    y = np.empty((seq, dirs, batch, hs), np.float32)
    for t in range(seq):
        xt = xw[t]
        if linear_before_reset:
            hr = np.matmul(h, rt_) + rb
            zr = expit(xt[..., : 2 * hs] + hr[..., : 2 * hs])
            n = np.tanh(xt[..., 2 * hs :] + zr[..., hs:] * hr[..., 2 * hs :])
        else:
            zr = expit(xt[..., : 2 * hs] + np.matmul(h, rt_[..., : 2 * hs]) + rb[..., : 2 * hs])
            n = np.tanh(xt[..., 2 * hs :] + np.matmul(zr[..., hs:] * h, rt_[..., 2 * hs :]) + rb[..., 2 * hs :])
        z = zr[..., :hs]
        h = n + z * (h - n)  # (1 - z) * n + z * h
        y[t] = h
    for d in range(dirs):
        if back[d]:
            y[:, d] = y[::-1, d].copy()
    return y, h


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


def _matmul(a, b):
    """np.matmul, but a stack of rows times one matrix is a single GEMM: numpy would loop over the
    stack with one tiny product per slice (seq x batch x K @ K x N ran at ~3 GFLOP/s)."""
    if b.ndim == 2 and a.ndim > 2:
        return (np.ascontiguousarray(a).reshape(-1, a.shape[-1]) @ b).reshape(a.shape[:-1] + b.shape[-1:])
    return np.matmul(a, b)


def _gemm(a, b, c=None, alpha=1.0, beta=1.0, transA=0, transB=0):
    y = np.matmul(a.T if transA else a, b.T if transB else b)
    if alpha != 1.0:
        y *= alpha
    return y + (c if beta == 1.0 else beta * c) if c is not None else y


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
    "MatMul": _matmul,
    "Add": _binary(np.add),
    "Mul": _binary(np.multiply),
    "Relu": _unary(lambda x, out: np.maximum(x, 0, out=out)),
    "PRelu": lambda x, s: np.where(x < 0, x * s, x),
    "Sigmoid": _sigmoid,
    "Tanh": np.tanh,
    "HardSigmoid": lambda x, alpha=0.2, beta=0.5: np.clip(alpha * x + beta, 0, 1),
    "HardSwish": lambda x: x * np.clip(x / 6 + 0.5, 0, 1),
    "Gelu": _unary(_gelu),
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

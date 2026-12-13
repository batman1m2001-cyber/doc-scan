"""Pages of scanned PDFs without a PDF renderer.

A scanned PDF page is one (or a few) images drawn onto the page. This module finds the page's
images, decodes them (JPEG/JPEG 2000/CCITT through Pillow, Flate in numpy) and pastes them where
the page's content stream draws them, on a white page of the size pdfium would render. Text and
vector graphics are not drawn: a page without images is an error.

Not supported: encrypted PDFs, JBIG2 and LZW images (each raises ValueError).
"""

from __future__ import annotations

import base64
import io
import math
import re
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image


class Name(str):
    """/Name"""


class Kw(str):
    """A bare keyword (content-stream operator, obj/stream/R...)."""


class Ref(tuple):
    """N G R"""


class Stream(dict):
    """A stream object: its dictionary, plus the raw (still encoded) bytes."""

    raw: bytes = b""


_TOKEN = re.compile(
    rb"(?P<ws>(?:[\s\x00]+|%[^\r\n]*)+)|(?P<dict><<|>>)|(?P<arr>[\[\]{}])"
    rb"|(?P<name>/[^\s\x00()<>\[\]{}/%]*)|(?P<num>[+-]?(?:\d+\.?\d*|\.\d+)(?![^\s\x00()<>\[\]{}/%]))"
    rb"|(?P<hex><[0-9A-Fa-f\s]*>)|(?P<lit>\()|(?P<kw>[^\s\x00()<>\[\]{}/%]+)"
)
_ESC = {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b", b"f": b"\f"}
_END = object()


class Lexer:
    def __init__(self, data: bytes, pos: int = 0):
        self.data, self.pos = data, pos

    def token(self):
        """(kind, value) of the next token, or (None, None) at the end."""
        while True:
            m = _TOKEN.match(self.data, self.pos)
            if not m:
                if self.pos >= len(self.data):
                    return None, None
                self.pos += 1  # stray byte
                continue
            self.pos = m.end()
            kind = m.lastgroup
            if kind == "ws":
                continue
            text = m.group()
            if kind == "lit":
                return "str", self._literal()
            if kind == "name":
                return "name", Name(
                    re.sub(rb"#([0-9A-Fa-f]{2})", lambda h: bytes([int(h[1], 16)]), text[1:]).decode("latin-1")
                )
            if kind == "num":
                return "num", float(text) if b"." in text else int(text)
            if kind == "hex":
                h = re.sub(rb"\s", b"", text[1:-1])
                return "str", bytes.fromhex((h + b"0" * (len(h) % 2)).decode())
            return kind, text.decode("latin-1")

    def _literal(self) -> bytes:
        out, depth, d = bytearray(), 1, self.data
        while self.pos < len(d):
            c = d[self.pos : self.pos + 1]
            self.pos += 1
            if c == b"\\":
                n = d[self.pos : self.pos + 1]
                self.pos += 1
                if n in _ESC:
                    out += _ESC[n]
                elif n and n in b"01234567":
                    o = re.match(rb"[0-7]{1,3}", d[self.pos - 1 : self.pos + 2]).group()
                    out.append(int(o, 8) & 255)
                    self.pos += len(o) - 1
                elif n == b"\r":
                    self.pos += d[self.pos : self.pos + 1] == b"\n"
                elif n != b"\n":
                    out += n
                continue
            if c == b"(":
                depth += 1
            elif c == b")":
                depth -= 1
                if not depth:
                    break
            out += c
        return bytes(out)

    def value(self, kind=None, v=None):
        """The next complete object (dict, list, number, Name, bytes, Ref, Kw...)."""
        if kind is None:
            kind, v = self.token()
        if kind == "num" and isinstance(v, int):
            save = self.pos
            k2, v2 = self.token()
            if k2 == "num" and isinstance(v2, int):
                k3, v3 = self.token()
                if k3 == "kw" and v3 == "R":
                    return Ref((v, v2))
            self.pos = save
            return v
        if kind == "dict" and v == "<<":
            out = {}
            while True:
                k, key = self.token()
                if k is None or (k == "dict" and key == ">>"):
                    return out
                out[key] = self.value()
        if kind == "arr" and v in "[{":
            out = []
            while True:
                k, item = self.token()
                if k is None or (k == "arr" and item in "]}"):
                    return out
                out.append(self.value(k, item))
        if kind in ("dict", "arr"):
            return _END
        if kind == "kw":
            return {"true": True, "false": False, "null": None}.get(v, Kw(v))
        return v


# ---------------------------------------------------------------- the file ---
_OBJ = re.compile(rb"(\d+)\s+(\d+)\s+obj\b")


class PDF:
    def __init__(self, path: Path | str):
        self.data = data = Path(path).read_bytes()
        if re.search(rb"/Encrypt\s*\d+\s+\d+\s+R", data):
            raise ValueError(f"{path}: encrypted PDFs are not supported")
        self.objects: dict[int, object] = {}
        pos = 0
        while m := _OBJ.search(data, pos):
            lex = Lexer(data, m.end())
            obj = lex.value()
            k, v = lex.token()
            pos = lex.pos
            if k == "kw" and v == "stream" and isinstance(obj, dict):
                start = lex.pos + (
                    2 if data[lex.pos : lex.pos + 2] == b"\r\n" else 1 if data[lex.pos : lex.pos + 1] in b"\r\n" else 0
                )
                n = obj.get("Length")
                end = (
                    start + n
                    if isinstance(n, int) and data[start + n : start + n + 30].lstrip().startswith(b"endstream")
                    else -1
                )
                if end < 0:
                    end = data.find(b"endstream", start)
                    end = len(data) if end < 0 else end
                s = Stream(obj)
                s.raw = data[start:end]
                if end != start + (
                    n if isinstance(n, int) else -1
                ):  # found by searching: drop the EOL before endstream
                    s.raw = (
                        s.raw[:-2]
                        if s.raw.endswith(b"\r\n")
                        else s.raw[:-1]
                        if s.raw.endswith((b"\n", b"\r"))
                        else s.raw
                    )
                obj, pos = s, end
            self.objects[int(m.group(1))] = obj  # a later definition (incremental update) wins
        for obj in list(self.objects.values()):  # objects compressed in object streams (PDF 1.5+)
            if isinstance(obj, Stream) and obj.get("Type") == "ObjStm":
                body = decode(self, obj)
                lex = Lexer(body)
                pairs = [lex.value() for _ in range(2 * int(obj["N"]))]
                for num, off in zip(pairs[::2], pairs[1::2]):
                    if num not in self.objects:
                        self.objects[num] = Lexer(body, int(self.get(obj["First"])) + off).value()
        self.pages = self._pages()

    def get(self, v):
        """Follow references."""
        seen = 0
        while isinstance(v, Ref) and seen < 32:
            v, seen = self.objects.get(v[0]), seen + 1
        return v

    def _pages(self) -> list[dict]:
        roots = [o for o in self.objects.values() if isinstance(o, dict) and o.get("Type") == "Catalog"]
        if not roots:
            raise ValueError("no PDF catalog found")
        pages: list[dict] = []

        def walk(node, inherited, depth=0):
            node = self.get(node)
            if not isinstance(node, dict) or depth > 64:
                return
            attrs = {**inherited, **{k: node[k] for k in ("Resources", "MediaBox", "CropBox", "Rotate") if k in node}}
            if node.get("Type") == "Pages" or "Kids" in node:
                for kid in self.get(node.get("Kids")) or []:
                    walk(kid, attrs, depth + 1)
            else:
                pages.append({**node, **attrs})

        walk(roots[-1].get("Pages"), {})
        return pages

    # ----------------------------------------------------------- rendering ---
    def render(self, index: int, dpi: int = 200) -> np.ndarray:
        """The page's images on a white page at `dpi`, as a BGR uint8 array."""
        page = self.pages[index]
        box = [float(self.get(v)) for v in self.get(page.get("CropBox") or page.get("MediaBox") or [0, 0, 612, 792])]
        x0, y0, x1, y1 = min(box[0], box[2]), min(box[1], box[3]), max(box[0], box[2]), max(box[1], box[3])
        k = dpi / 72
        # pdfium keeps page sizes as float32 and rounds the pixel size up
        w, h = (max(1, math.ceil(float(np.float32(s)) * k)) for s in (x1 - x0, y1 - y0))
        placed: list[tuple[Stream, list[float]]] = []
        self._run(self._content(page), self.get(page.get("Resources")) or {}, [1, 0, 0, 1, 0, 0], placed, 0)
        if not placed:
            raise ValueError(f"page {index + 1} has no images (this version reads scanned PDFs only)")
        canvas = np.full((h, w, 3), 255, np.uint8)
        for img_obj, (a, b, c, d, e, f) in placed:
            arr = image_rgb(self, img_obj)
            # image right (+u) and down (+v) directions on the raster (y grows downwards)
            if abs(a) + abs(d) >= abs(b) + abs(c):
                arr = arr[:: -1 if d < 0 else 1, :: -1 if a < 0 else 1]
            else:
                arr = arr.transpose(1, 0, 2)[:: -1 if b > 0 else 1, :: -1 if c > 0 else 1]
            corners = [(e + a * u + c * v, f + b * u + d * v) for u in (0, 1) for v in (0, 1)]
            rx = [(px - x0) * k for px, _ in corners]
            ry = [(y1 - py) * k for _, py in corners]
            left, top, right, bottom = round(min(rx)), round(min(ry)), round(max(rx)), round(max(ry))
            if right <= left or bottom <= top:
                continue
            if arr.shape[:2] != (bottom - top, right - left):
                arr = np.asarray(
                    Image.fromarray(np.ascontiguousarray(arr)).resize((right - left, bottom - top), Image.BILINEAR)
                )
            ct, cl = max(top, 0), max(left, 0)
            cb, cr = min(bottom, h), min(right, w)
            if cb > ct and cr > cl:
                canvas[ct:cb, cl:cr] = arr[ct - top : cb - top, cl - left : cr - left]
        rot = int(self.get(page.get("Rotate")) or 0) % 360
        canvas = np.rot90(canvas, -(rot // 90))  # /Rotate turns the page clockwise
        return np.ascontiguousarray(canvas[..., ::-1])  # RGB -> BGR

    def _content(self, page) -> bytes:
        c = self.get(page.get("Contents"))
        parts = c if isinstance(c, list) else [c]
        return b"\n".join(decode(self, self.get(p)) for p in parts if isinstance(self.get(p), Stream))

    def _run(self, content: bytes, resources: dict, ctm: list[float], placed: list, depth: int) -> None:
        """Interpret only q/Q/cm/Do: where each image is drawn."""
        xobjects = self.get(resources.get("XObject")) or {}
        stack, operands = [], []
        lex = Lexer(content)
        while True:
            kind, v = lex.token()
            if kind is None:
                return
            value = lex.value(kind, v)
            if not isinstance(value, Kw):
                operands.append(value)
                continue
            if value == "q":
                stack.append(ctm)
            elif value == "Q":
                ctm = stack.pop() if stack else ctm
            elif value == "cm" and len(operands) >= 6:
                ctm = _mul([float(x) for x in operands[-6:]], ctm)
            elif value == "Do" and operands and isinstance(operands[-1], Name):
                xo = self.get(xobjects.get(operands[-1]))
                if isinstance(xo, Stream) and xo.get("Subtype") == "Image":
                    placed.append((xo, ctm))
                elif isinstance(xo, Stream) and xo.get("Subtype") == "Form" and depth < 8:
                    m = [float(self.get(x)) for x in self.get(xo.get("Matrix")) or [1, 0, 0, 1, 0, 0]]
                    self._run(
                        decode(self, xo), self.get(xo.get("Resources")) or resources, _mul(m, ctm), placed, depth + 1
                    )
            elif value == "BI":  # inline image: skip its binary data
                end = re.compile(rb"\sEI(?=[\s\x00]|$)").search(content, lex.pos)
                lex.pos = end.end() if end else len(content)
            operands = []


def _mul(m: list[float], n: list[float]) -> list[float]:
    """PDF matrix product m x n ([a b c d e f] = [[a b 0] [c d 0] [e f 1]])."""
    a, b, c, d, e, f = m
    A, B, C, D, E, F = n
    return [a * A + b * C, a * B + b * D, c * A + d * C, c * B + d * D, e * A + f * C + E, e * B + f * D + F]


# ---------------------------------------------------------------- decoding ---
_IMAGE_FILTERS = {"DCTDecode", "DCT", "JPXDecode", "CCITTFaxDecode", "CCF", "JBIG2Decode"}


def _filters(pdf: PDF, s: Stream) -> list[tuple[str, dict]]:
    names = pdf.get(s.get("Filter"))
    names = [] if names is None else names if isinstance(names, list) else [names]
    parms = pdf.get(s.get("DecodeParms") or s.get("DP"))
    parms = parms if isinstance(parms, list) else [parms] * len(names)
    return [(str(pdf.get(n)), pdf.get(p) or {}) for n, p in zip(names, parms)]


def _unfilter(name: str, data: bytes) -> bytes:
    if name in ("FlateDecode", "Fl"):
        d = zlib.decompressobj()
        try:
            return d.decompress(data) + d.flush()
        except zlib.error:  # truncated/corrupt tail: keep what decoded
            return d.unconsumed_tail or b""
    if name in ("ASCIIHexDecode", "AHx"):
        h = re.sub(rb"[^0-9A-Fa-f]", b"", data.split(b">")[0])
        return bytes.fromhex((h + b"0" * (len(h) % 2)).decode())
    if name in ("ASCII85Decode", "A85"):
        body = re.sub(rb"\s", b"", data)
        body = body[2:] if body.startswith(b"<~") else body
        return base64.a85decode(body.split(b"~>")[0])
    if name in ("RunLengthDecode", "RL"):
        out, i = bytearray(), 0
        while i < len(data) and data[i] != 128:
            n = data[i]
            out += data[i + 1 : i + 2 + n] if n < 128 else data[i + 1 : i + 2] * (257 - n)
            i += n + 2 if n < 128 else 2
        return bytes(out)
    raise ValueError(f"unsupported PDF filter /{name}")


def decode(pdf: PDF, s: Stream) -> bytes:
    """A non-image stream's bytes (content, object stream, palette)."""
    data = s.raw
    for name, parms in _filters(pdf, s):
        if int(pdf.get(parms.get("Predictor", 1))) > 1:
            raise ValueError("predictors on non-image streams are not supported")
        data = _unfilter(name, data)
    return data


def _components(pdf: PDF, cs) -> tuple[str, int, np.ndarray | None]:
    """(family, number of components, palette for Indexed)."""
    cs = pdf.get(cs)
    if isinstance(cs, list):
        fam = str(pdf.get(cs[0]))
        if fam in ("ICCBased",):
            n = int(pdf.get(pdf.get(cs[1]).get("N", 3)))
            return {1: "DeviceGray", 3: "DeviceRGB", 4: "DeviceCMYK"}.get(n, "DeviceRGB"), n, None
        if fam in ("Indexed", "I"):
            base, nb, _ = _components(pdf, cs[1])
            lut = pdf.get(cs[3])
            lut = decode(pdf, lut) if isinstance(lut, Stream) else lut
            pal = np.frombuffer(lut, np.uint8)[: (int(pdf.get(cs[2])) + 1) * nb].reshape(-1, nb)
            return "Indexed", 1, _to_rgb(base, pal[None])[0]
        if fam in ("CalRGB", "Lab"):
            return "DeviceRGB", 3, None
        if fam in ("CalGray",):
            return "DeviceGray", 1, None
        if fam in ("Separation", "DeviceN"):
            n = len(pdf.get(cs[1])) if fam == "DeviceN" else 1
            return ("Separation" if n == 1 else "DeviceCMYK" if n == 4 else "DeviceRGB"), n, None
        return fam, 3, None
    name = str(cs) if cs is not None else "DeviceGray"
    return (
        {"G": "DeviceGray", "RGB": "DeviceRGB", "CMYK": "DeviceCMYK"}.get(name, name),
        {"DeviceGray": 1, "G": 1, "DeviceCMYK": 4, "CMYK": 4}.get(name, 3),
        None,
    )


def _to_rgb(family: str, x: np.ndarray) -> np.ndarray:
    """Samples HxWxN uint8 -> RGB uint8."""
    if family in ("DeviceGray", "Separation"):
        g = x[..., 0] if family == "DeviceGray" else 255 - x[..., 0]  # Separation: 1 = full ink
        return np.repeat(g[..., None], 3, -1)
    if family == "DeviceCMYK":
        c = x.astype(np.float32)
        return np.rint((255 - c[..., :3]) * (255 - c[..., 3:4]) / 255).astype(np.uint8)
    return x[..., :3]


def _png(width: int, height: int, depth: int, n: int, zdata: bytes) -> bytes:
    """Wrap a Flate stream with PNG predictors into a PNG file (same row filters), so Pillow unfilters it."""

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    ctype = {1: 0, 2: 4, 3: 2, 4: 6}[n]
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, depth, ctype, 0, 0, 0))
        + chunk(b"IDAT", zdata)
        + chunk(b"IEND", b"")
    )


def _tiff_g34(data: bytes, width: int, height: int, k: int) -> bytes:
    """Wrap CCITT G3/G4 data into a one-strip TIFF (WhiteIsZero), so Pillow decodes it."""
    tags = [
        (256, 4, width),
        (257, 4, height),
        (258, 3, 1),
        (259, 3, 4 if k < 0 else 3),
        (262, 3, 0),
        (273, 4, 0),
        (277, 3, 1),
        (278, 4, height),
        (279, 4, len(data)),
    ]
    if k >= 0:
        tags.append((292, 4, 1 if k > 0 else 0))
    tags.sort()
    ifd_size = 2 + 12 * len(tags) + 4
    offset = 8 + ifd_size
    body = struct.pack("<H", len(tags))
    for tag, typ, val in tags:
        val = offset if tag == 273 else val
        body += struct.pack("<HHI", tag, typ, 1) + (struct.pack("<HH", val, 0) if typ == 3 else struct.pack("<I", val))
    return b"II*\x00" + struct.pack("<I", 8) + body + b"\x00\x00\x00\x00" + data


def image_rgb(pdf: PDF, s: Stream) -> np.ndarray:
    """An image XObject as RGB uint8 HxWx3 (soft masks ignored)."""
    width, height = int(pdf.get(s["Width"])), int(pdf.get(s["Height"]))
    filters = _filters(pdf, s)
    last, parms = filters[-1] if filters else ("", {})
    mask = bool(pdf.get(s.get("ImageMask")))
    family, n, palette = ("DeviceGray", 1, None) if mask else _components(pdf, s.get("ColorSpace"))
    bpc = 1 if mask else int(pdf.get(s.get("BitsPerComponent", 8)))
    dec = [float(pdf.get(v)) for v in pdf.get(s.get("Decode")) or []]
    inverted = len(dec) >= 2 and dec[0] > dec[1]
    data = s.raw
    for name, p in filters[:-1] if last in _IMAGE_FILTERS else []:
        data = _unfilter(name, data)

    if last in ("DCTDecode", "DCT", "JPXDecode"):
        im = Image.open(io.BytesIO(data))
        im.load()
        rgb = np.asarray(im.convert("RGB"))
        return 255 - rgb if inverted and im.mode in ("L", "RGB") else rgb
    if last in ("CCITTFaxDecode", "CCF"):
        k = int(pdf.get(parms.get("K", 0)))
        cols = int(pdf.get(parms.get("Columns", 1728)))
        im = Image.open(io.BytesIO(_tiff_g34(data, cols, height, k)))
        g = np.asarray(im.convert("L"))[:height, :width]
        if bool(pdf.get(parms.get("BlackIs1", False))) != inverted:
            g = 255 - g
        return np.repeat(g[..., None], 3, -1)
    if last in ("JBIG2Decode",):
        raise ValueError("JBIG2 images are not supported")

    # raw samples (Flate or no filter), maybe with PNG predictors
    pred = int(pdf.get(parms.get("Predictor", 1))) if last in ("FlateDecode", "Fl") else 1
    if pred >= 10:
        im = Image.open(io.BytesIO(_png(width, height, bpc, n, data)))
        x = np.asarray(im)
        if x.dtype == bool:  # 1-bit
            x = x.astype(np.uint8)
        elif x.dtype != np.uint8:  # 16-bit grey
            x = (x.astype(np.uint32) >> 8).astype(np.uint8)
        elif bpc in (2, 4):  # Pillow scales 2/4-bit samples to 0..255: back to raw values
            x = x // (255 // ((1 << bpc) - 1))
        x = x.reshape(height, width, n)
    else:
        if filters:
            if pred > 1:
                raise ValueError("TIFF predictor images are not supported")
            for name, _ in filters:
                data = _unfilter(name, data)
        stride = (width * n * bpc + 7) // 8
        raw = np.frombuffer(data[: stride * height].ljust(stride * height, b"\0"), np.uint8).reshape(height, stride)
        if bpc == 8:
            x = raw[:, : width * n].reshape(height, width, n)
        elif bpc == 16:
            x = raw[:, : width * n * 2].reshape(height, width, n, 2)[..., 0]
        else:
            bits = np.unpackbits(raw, axis=1)[:, : width * n * bpc].reshape(height, width * n, bpc)
            x = (
                (bits * (1 << np.arange(bpc - 1, -1, -1, dtype=np.uint8)))
                .sum(-1)
                .astype(np.uint8)
                .reshape(height, width, n)
            )
    if palette is not None:
        return palette[np.minimum(x[..., 0], len(palette) - 1)]
    if bpc < 8:
        x = (x.astype(np.uint16) * 255 // ((1 << bpc) - 1)).astype(np.uint8)
    if inverted:
        x = 255 - x
    return _to_rgb(family, x)

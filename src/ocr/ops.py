"""The OCR steps. Each op takes and returns one page's state; images stay numpy arrays
in memory between ops (only the last op's JSON answer is recorded)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from operonx import op

from ._geometry import crop_box, estimate_skew, group_lines, rotate90, rotate90_points, rotate_points
from ._io import DOC_EXTS, count_pages, load_page
from ._resources import model
from ._unwarp import map_points

_NO_MAPS = np.zeros((0, 0, 2), np.float32)


def page_items(source: Path | str):
    """One job item per page of a PDF/image, or of every PDF/image under a folder."""
    source = Path(source)
    files = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.suffix.lower() in DOC_EXTS)
    for f in files:
        name = f.name if source.is_file() else f.relative_to(source).as_posix()
        for i in range(count_pages(f)):
            yield {"id": f"{name}#{i + 1}", "path": str(f), "page": i}


@op(bound="cpu")
def read_page(path: str, page: int = 0, dpi: int = 200) -> dict:
    return {"img": load_page(path, page, dpi)}


@op(bound="cpu")
def fix_orientation(img, enabled: bool = True, model_key: str = "ocr:doc_ori") -> dict:
    """Undo a 90/180/270 page rotation."""
    rotation = model(model_key)(img)[0] if enabled else 0
    return {"img": rotate90(img, -rotation) if rotation else img, "rotation": int(rotation)}


@op(bound="cpu")
def unwarp_page(img, enabled: bool = False, model_key: str = "ocr:uvdoc") -> dict:
    """Flatten a curled/photographed page (UVDoc). `maps` sends flat points back to the input."""
    if not enabled:
        return {"img": img, "maps": _NO_MAPS}
    flat, maps = model(model_key)(img)
    return {"img": flat, "maps": maps}


@op(bound="cpu")
def detect_text(img, model_key: str = "ocr:det") -> dict:
    boxes, _ = model(model_key)(img)
    return {"boxes": boxes, "skew": estimate_skew(boxes)}


@op(bound="cpu")
def recognise_text(img, boxes, textline_ori: bool = False, model_key: str = "ocr:vietocr",
                   textline_key: str = "ocr:textline_ori") -> dict:
    crops = [crop_box(img, b) for b in boxes]
    if textline_ori and crops:
        flipped = model(textline_key)(crops) > 0.9
        crops = [np.ascontiguousarray(c[::-1, ::-1]) if f else c for c, f in zip(crops, flipped)]
    res = model(model_key)(crops) if crops else []
    return {"texts": [t for t, _ in res], "scores": [float(s) for _, s in res]}


@op
def assemble_page(id: str, path: str, source, img, rotation: int, maps, boxes, skew: float,
                  texts: list, scores: list, page: int = 0, deskew_min_angle: float = 0.3) -> dict:
    """The page's JSON answer. `box` is on the processed page (upright, flattened);
    `src_box` is the same word on the input page.

    A graph input an item leaves out arrives as None, which binds the op's default:
    so ops repeat the graph's defaults (page=0, enabled flags)."""
    # skew is only removed from the coordinates, so line grouping works on level boxes
    level = rotate_points(boxes, img.shape, skew) if abs(skew) >= deskew_min_angle else boxes
    src = map_points(boxes, maps) if maps.size else boxes
    if rotation:
        src = rotate90_points(src, img.shape, rotation)
    words = [{"box": b.round(1).tolist(), "src_box": s.round(1).tolist(), "text": t, "score": round(sc, 4)}
             for b, s, t, sc in zip(boxes, src, texts, scores)]
    lines = [" ".join(texts[i] for i in line if texts[i]) for line in group_lines(level)]
    return {
        "id": id, "path": path, "page": page,
        "width": int(source.shape[1]), "height": int(source.shape[0]),
        "rotation": rotation, "skew": round(float(skew), 2), "unwarped": bool(maps.size),
        "text": "\n".join(lines), "lines": lines, "words": words,
    }

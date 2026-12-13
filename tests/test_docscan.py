import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from docscan.geometry import rotate90, rotate90_points
from docscan.imgproc import homography, otsu_ink, resize_linear
from docscan.io import count_pages, load_page
from docscan.pipeline import MODELS, OCR, list_documents, ocr_document

needs_models = pytest.mark.skipif(not (MODELS / "vietocr_encoder.npz").exists(), reason="models not installed")


def _page(text: str = "HELLO 2026", size=(900, 400)) -> Image.Image:
    im = Image.new("RGB", size, "white")
    ImageDraw.Draw(im).text((60, 140), text, fill="black", font=_page_font())
    return im


def _page_font():
    try:
        return ImageFont.load_default(size=90)
    except (TypeError, OSError):  # Pillow without FreeType
        pytest.skip("needs a scalable font")


@pytest.mark.parametrize("degrees", [0, 90, 180, 270])
def test_rotate90_points_follows_the_image(degrees):
    img = np.zeros((40, 70), np.uint8)
    img[10, 50] = 255
    pt = np.array([[50.5, 10.5]], np.float32)  # pixel centre
    y, x = np.argwhere(rotate90(img, degrees) == 255)[0]
    assert np.allclose(rotate90_points(pt, img.shape, degrees), [[x + 0.5, y + 0.5]])


def test_homography_maps_the_corners():
    src = np.array([[10, 5], [90, 12], [95, 40], [8, 33]], np.float32)
    dst = np.array([[0, 0], [80, 0], [80, 30], [0, 30]], np.float32)
    m = homography(src, dst)
    p = np.c_[src, np.ones(4)] @ m.T
    assert np.allclose(p[:, :2] / p[:, 2:], dst, atol=1e-6)


def test_resize_and_otsu():
    img = np.zeros((20, 40, 3), np.uint8)
    img[:, 20:] = 200
    r = resize_linear(img, (20, 10))
    assert r.shape == (10, 20, 3) and r[0, 0, 0] == 0 and r[0, -1, 0] == 200
    assert otsu_ink(img[..., 0])[:, :20].all() and not otsu_ink(img[..., 0])[:, 20:].any()


@pytest.mark.parametrize("mode", ["RGB", "L", "1", "P"])
def test_pdf_pages_are_their_images(tmp_path, mode):
    """Pillow writes RGB/L as JPEG, 1-bit as CCITT G4 or hex, P as an indexed image."""
    im = _page()
    im.convert(mode).save(tmp_path / "a.pdf", resolution=100)
    im.save(tmp_path / "b.pdf", save_all=True, append_images=[im.rotate(90, expand=True)], resolution=100)
    page = load_page(tmp_path / "a.pdf", dpi=100)
    assert page.shape == (400, 900, 3)
    expected = np.asarray(im.convert(mode).convert("RGB"))[..., ::-1].astype(int)
    assert np.abs(page.astype(int) - expected).mean() < 4
    assert count_pages(tmp_path / "b.pdf") == 2
    assert load_page(tmp_path / "b.pdf", 1, dpi=50).shape == (450, 200, 3)


def _flate_pdf(path: Path, img: np.ndarray) -> None:
    """A one-page PDF whose image is Flate with PNG 'Up' predictors, drawn upside down by its matrix."""
    h, w = img.shape[:2]
    rows = [b"\x02" + (img[y].astype(np.int16) - (img[y - 1] if y else 0)).astype(np.uint8).tobytes() for y in range(h)]
    data = zlib.compress(b"".join(rows))
    content = f"q {w} 0 0 -{h} 0 {h} cm /Im0 Do Q".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w} {h}] /Resources << /XObject << /Im0 5 0 R >> >> "
        f"/Contents 4 0 R >>".encode(),
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB /BitsPerComponent 8 "
        f"/Filter /FlateDecode /DecodeParms << /Predictor 12 /Colors 3 /Columns {w} >> /Length {len(data)} >>".encode()
        + b"\nstream\n"
        + data
        + b"\nendstream",
    ]
    out = b"%PDF-1.4\n" + b"".join(b"%d 0 obj\n" % (i + 1) + o + b"\nendobj\n" for i, o in enumerate(objs))
    path.write_bytes(out + b"trailer << /Root 1 0 R >>\n%%EOF\n")


def test_pdf_flate_predictor_and_flip(tmp_path):
    img = np.random.default_rng(0).integers(0, 256, (30, 50, 3), dtype=np.uint8)
    _flate_pdf(tmp_path / "f.pdf", img)
    page = load_page(tmp_path / "f.pdf", dpi=72)
    assert np.array_equal(page, img[::-1, :, ::-1])  # flipped by the matrix, RGB -> BGR


def test_list_documents(tmp_path):
    Image.new("RGB", (10, 10), "white").save(tmp_path / "a.png")
    (tmp_path / "notes.txt").write_text("x")
    assert list_documents(tmp_path) == [(tmp_path / "a.png", "a.png")]


@needs_models
def test_the_flow_reads_a_page(tmp_path):
    _page().save(tmp_path / "p.png")
    (res,) = list(ocr_document(tmp_path / "p.png", OCR()))
    assert res["id"] == "p.png#1" and "HELLO" in res["text"]
    assert res["words"][0]["src_box"] == res["words"][0]["box"]


@needs_models
def test_worker_processes_read_the_same_text(tmp_path):
    im = Image.new("RGB", (900, 500), "white")
    font = _page_font()
    ImageDraw.Draw(im).text((60, 60), "HELLO 2026", fill="black", font=font)
    ImageDraw.Draw(im).text((60, 280), "DOC SCAN 47", fill="black", font=font)
    im.save(tmp_path / "p.png")
    alone, pooled = OCR(workers=1), OCR(workers=2)
    try:
        (a,) = list(ocr_document(tmp_path / "p.png", alone))
        (b,) = list(ocr_document(tmp_path / "p.png", pooled))
    finally:
        pooled.close()
    assert len(a["words"]) == 2 and a["text"] == b["text"] and "HELLO" in a["text"]

import asyncio

import cv2
import numpy as np
import pytest
from operonx.app.jobs import Job

from _shared.config import ROOT
from ocr import ocr_page, page_items
from ocr._geometry import rotate90, rotate90_points

needs_models = pytest.mark.skipif(not (ROOT / "data/models/vietocr/encoder.onnx").exists(), reason="models not built")


@pytest.mark.parametrize("degrees", [0, 90, 180, 270])
def test_rotate90_points_follows_the_image(degrees):
    img = np.zeros((40, 70), np.uint8)
    img[10, 50] = 255
    pt = np.array([[50.5, 10.5]], np.float32)  # pixel centre
    y, x = np.argwhere(rotate90(img, degrees) == 255)[0]
    assert np.allclose(rotate90_points(pt, img.shape, degrees), [[x + 0.5, y + 0.5]])


def test_page_items_lists_every_page(tmp_path):
    cv2.imwrite(str(tmp_path / "a.png"), np.full((10, 10, 3), 255, np.uint8))
    assert list(page_items(tmp_path)) == [{"id": "a.png#1", "path": str(tmp_path / "a.png"), "page": 0}]


@needs_models
def test_the_flow_reads_a_page(tmp_path):
    page = np.full((400, 900, 3), 255, np.uint8)
    cv2.putText(page, "HELLO 2026", (60, 220), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 6)
    cv2.imwrite(str(tmp_path / "p.png"), page)
    items = [{"id": "p", "path": str(tmp_path / "p.png")}]
    run = asyncio.run(Job("t", graph=ocr_page, items=items, key="id", record_dir=tmp_path / "rec").run())
    assert run.status == "ok"
    res = run.results["p"]
    assert "HELLO" in res["text"] and res["words"][0]["src_box"] == res["words"][0]["box"]


@needs_models
def test_every_model_in_resources_yaml_loads(resources):
    for key in ("ocr:det", "ocr:doc_ori", "ocr:textline_ori", "ocr:uvdoc", "ocr:vietocr"):
        assert resources.get(key) is resources.get(key)  # built once, cached

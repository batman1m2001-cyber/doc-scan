# doc-scan

CPU OCR for scanned and photographed Vietnamese documents (PDF / images). Pure ONNX Runtime — no
paddlepaddle, no torch — wired as an [operonx](https://github.com/batman1m2001-cyber/Operonx) graph.

```
read_page → fix_orientation (0/90/180/270) → unwarp_page (UVDoc, optional)
          → detect_text (PP-OCRv6) → recognise_text (VietOCR; long lines split at word gaps)
          → assemble_page (words with box + src_box, lines, text)
```

## Setup

```bash
uv sync                                   # behind a mirror: UV_INDEX_URL=https://... uv sync
uv run python scripts/fetch_models.py     # models from the GitHub release (142 MB, SHA256-checked)
```

Without direct downloads: get `doc-scan-models-v1.zip` from the
[models-v1 release](https://github.com/batman1m2001-cyber/doc-scan/releases/tag/models-v1) in a
browser, then `uv run python scripts/fetch_models.py --zip doc-scan-models-v1.zip`.

Models are not in git; they live in `data/models/` (or point `DOCSCAN_MODELS` elsewhere). Each one is a
key in `resources.yaml` (`ocr:det`, `ocr:doc_ori`, `ocr:textline_ori`, `ocr:uvdoc`, `ocr:vietocr`,
`ocr:vietocr_int8`): path, threads, and for VietOCR the encoder file.

```
data/models/
  det_tiny.onnx          PP-OCRv6 tiny det            1.7 MB
  doc_ori.onnx           PP-LCNet_x1_0_doc_ori        6.8 MB
  textline_ori.onnx      PP-LCNet_x0_25_textline_ori  1.0 MB  (only with textline_ori=true)
  uvdoc.onnx             UVDoc (grid head)           31.6 MB  (only with unwarp=true)
  vietocr/encoder.onnx   VietOCR vgg_seq2seq         84   MB
  vietocr/encoder.int8.onnx  static int8 (optional)  24   MB  (rec_model=ocr:vietocr_int8)
  vietocr/decoder.onnx                                5   MB
  vietocr/vocab.json
```

## Run

```bash
uv run operonx run ocr                                      # every page under data/inbox/
DOCSCAN_INPUT=scan.pdf uv run operonx run ocr               # one file (or a folder)
uv run operonx run ocr --set unwarp=true --set dpi=300      # flatten photographed/curled pages
uv run operonx run ocr --resume                             # skip pages already done
```

One line per page in `out/ocr.jsonl`: `text`, `lines`, `words` (`box` on the processed page,
`src_box` on the input page, `text`, `score`), `rotation`, `skew`, `unwarped`.
Graph inputs: `dpi` (200), `doc_ori` (true), `unwarp` (false), `textline_ori` (false),
`det_model` (`ocr:det`), `rec_model` (`ocr:vietocr`) — e.g. `--set rec_model='"ocr:vietocr_int8"'`.

From Python:

```python
import asyncio
import operonx
from operonx import Operon
from ocr import ocr_page   # with src/ on the path

operonx.bootstrap(resources="resources.yaml")   # the ocr: models

out = asyncio.run(Operon(ocr_page, params={"id": None, "path": None}).run(inputs={"id": "a", "path": "scan.pdf"}))
print(out["text"])
```

## Notes

- ~5–7 s/page at 200 dpi on a 6-core i7 (detection ~1.3 s, VietOCR ~4–5.5 s, UVDoc ~0.7 s).
- VietOCR was trained on lines ≤ 512 px wide at 32 px height; longer lines are split at word gaps.
- `AGENTS.md` is the guide for coding assistants; `uv run operonx check` verifies the project.

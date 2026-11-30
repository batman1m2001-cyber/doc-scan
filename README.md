# doc-scan

CPU OCR for scanned Vietnamese documents (PDF / images). Pure ONNX Runtime — no paddlepaddle, no torch.

```
page → page orientation (0/90/180/270) → PP-OCRv6 text detection → skew estimate
     → perspective crop per line → long lines split at word gaps
     → VietOCR recognition ── low confidence + CJK? → PP-OCRv6 rec fallback
     → JSON (boxes, text, score, engine) + plain text
```

## Setup

```bash
uv sync
```

Models are not in git. Put them in `models/` (or point `DOCSCAN_MODELS` elsewhere):

```
models/
  det_tiny.onnx          PP-OCRv6 tiny det            1.7 MB
  doc_ori.onnx           PP-LCNet_x1_0_doc_ori        6.8 MB
  textline_ori.onnx      PP-LCNet_x0_25_textline_ori  1.0 MB  (only with --textline-ori)
  rec_small.onnx         PP-OCRv6 small rec          21   MB  (fallback; no Vietnamese tone marks)
  rec_small.dict.txt
  vietocr/encoder.onnx   VietOCR vgg_seq2seq         84   MB
  vietocr/decoder.onnx                                5   MB
  vietocr/vocab.json
```

## Run

```bash
uv run docscan input.pdf -o output          # --vis, --textline-ori, --no-doc-ori, --dpi 200, -q
```

```python
from docscan.common import load_pages
from docscan.pipeline import OCRPipeline

ocr = OCRPipeline()
for page in load_pages("input.pdf"):
    result, upright_img = ocr(page)          # optional: progress=lambda stage, done, total: ...
    print("\n".join(result.lines))
```

Output: `output/<name>.json` (per page: words with 4-point box, text, score, engine; grouped lines; timings)
and `output/<name>.txt`.

## Notes

- ~6–7 s/page at 200 dpi on a 6-core i7 (detection ~1.3 s, VietOCR ~5.5 s).
- VietOCR was trained on lines ≤ 512 px wide at 32 px height; longer lines are split at word gaps.

# doc-scan

CPU OCR for scanned and photographed Vietnamese documents (PDF / images).

It needs only **Python 3.11+ with numpy, scipy and Pillow**, which Anaconda already includes.
There is nothing to install: no pip, no uv, no onnxruntime, no OpenCV, no DLLs. The neural networks
run on a small numpy interpreter (`docscan/nn.py`), so it is slower than a native runtime
(about 30 s per page) but produces the same results.

```
read page (PDF/image) → fix rotation (0/90/180/270) → flatten page (UVDoc, optional)
  → find text lines (PP-OCRv6) → read them (VietOCR) → text + words with boxes
```

## Setup (once)

1. Download the code from <https://github.com/batman1m2001-cyber/doc-scan/archive/refs/heads/slim.zip>
   (this is the `slim` branch) and unzip it, for example to `C:\doc-scan`.
2. Download the models: `doc-scan-models-v2.zip` (122 MB) from the
   [models-v2 release](https://github.com/batman1m2001-cyber/doc-scan/releases/tag/models-v2).
3. Open **Anaconda Prompt**, then:

```bat
cd C:\doc-scan
python scripts\fetch_models.py --zip %USERPROFILE%\Downloads\doc-scan-models-v2.zip
```

The installer checks the zip's SHA256 and unpacks it into `data\models\`. Without `--zip`, it
downloads the zip itself.

## Use

```bat
python ocr.py scan.pdf                    :: text -> out\scan.pdf.txt
python ocr.py scan.pdf -o scan.txt        :: text to a file of your choice
python ocr.py C:\scans                    :: every PDF/image in a folder (and its subfolders)
python ocr.py photo.jpg --unwarp          :: photographed or curled page: flatten it first
python ocr.py scan.pdf -o scan.jsonl      :: JSON per page: lines, words, boxes, scores
python ocr.py --help                      :: all options
```

In a text output, pages are separated by a form feed character. `ocr.py` works from any folder,
e.g. `python C:\doc-scan\ocr.py scan.pdf`. In Jupyter, use `!python C:\doc-scan\ocr.py scan.pdf`.

From Python:

```python
import sys; sys.path.insert(0, r"C:\doc-scan")
from docscan import ocr_document

for page in ocr_document("scan.pdf"):
    print(page["text"])
```

Each page answer has these fields:

| Field | Meaning |
|---|---|
| `id`, `path`, `page` | which file and page the answer is for |
| `text`, `lines` | the page's text, and the same text as a list of lines |
| `words` | each word with `box` (on the processed page), `src_box` (on the input page), `text`, `score` |
| `rotation` | the detected page rotation |
| `skew` | the detected skew |
| `unwarped` | whether the page was flattened |

## What it reads

- **Images:** PNG, JPEG, BMP, TIFF (multi-page), WebP. The camera's EXIF rotation is applied.
- **PDF:** scanned PDFs, meaning pages that are images. Supported image encodings are JPEG,
  JPEG 2000, CCITT fax, Flate and indexed colours.
- **Not supported:**
  - PDFs made of text and vector graphics with no image: such a page is reported and skipped.
  - Encrypted PDFs.
  - JBIG2-compressed images.

## Layout

```
ocr.py              the command line (python ocr.py ...)
docscan/
  pipeline.py       one page: orientation → unwarp → detect → recognise → answer
  nn.py             numpy interpreter for the networks (json graph + npz weights)
  pdf.py            reads scanned PDF pages (no PDF library)
  imgproc.py        the OpenCV routines the pipeline needs, in numpy/scipy
  det.py cls.py rec.py unwarp.py geometry.py io.py
scripts/fetch_models.py   model installer (standard library only)
tests/              python -m pytest
```

These are the models in `data/models/` (set `DOCSCAN_MODELS` to keep them elsewhere):

| Name | Model | Size |
|---|---|---|
| `det` | PP-OCRv6 tiny text detection | 1.8 MB |
| `doc_ori` | PP-LCNet page orientation | 6.8 MB |
| `textline_ori` | PP-LCNet text-line orientation (`--textline-ori`) | 1.0 MB |
| `uvdoc` | UVDoc page unwarping (`--unwarp`) | 31.7 MB |
| `vietocr_encoder` + `vietocr_decoder` + `vietocr_vocab.json` | VietOCR vgg_seq2seq | 89 MB |

Each model is a `.json` file (graph) plus a `.npz` file (weights).
They were converted from the ONNX models with `tools/onnx2np.py`, which is not part of the runtime.

## Notes

- VietOCR was trained on lines up to 512 px wide at 32 px height. Longer lines are split at
  word gaps.
- Accuracy compared with the ONNX Runtime + OpenCV version (`main` branch), on the first 24 pages
  of the synthetic benchmark: CER 7.0% here vs 8.8% on `main`. No page was worse by more than
  0.5 points.

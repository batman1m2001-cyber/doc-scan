"""doc-scan: CPU OCR for scanned Vietnamese documents.

`operonx run ocr` OCRs every page under DOCSCAN_INPUT (default data/inbox):
    read_page -> fix_orientation -> unwarp_page -> detect_text -> recognise_text -> assemble_page
operonx.toml only points the CLIs at `APP`.
"""

from operonx.app import Application

from app.ocr import JOBS

APP = Application(
    "doc-scan",
    description="CPU OCR for scanned Vietnamese documents: PP-OCRv6 + UVDoc + VietOCR on ONNX Runtime.",
    jobs=JOBS,
)

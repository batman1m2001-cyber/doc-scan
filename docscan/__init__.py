"""CPU OCR for scanned Vietnamese documents, on numpy + scipy + Pillow only.

    from docscan import OCR, ocr_document
    for page in ocr_document("scan.pdf"):
        print(page["text"])
"""

from .pipeline import OCR, ocr_document

__all__ = ["OCR", "ocr_document"]

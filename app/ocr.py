"""How the OCR feature is exposed: a job, one run per page.

The logic is src/ocr/; this file only says who runs it."""

from operonx.app.jobs import Job

from _shared.config import INPUT, OUT
from ocr import ocr_page, page_items


def pages():
    """Every page of DOCSCAN_INPUT (a file or a folder)."""
    yield from page_items(INPUT)


JOBS = [
    Job(
        "ocr",
        graph=ocr_page,
        items=pages,
        key="id",  # resumable: `operonx run ocr --resume` skips done pages
        output=OUT / "ocr.jsonl",
        concurrency=1,  # the models already use every core
        description="OCR every page under DOCSCAN_INPUT (default data/inbox) into out/ocr.jsonl.",
    ),
]

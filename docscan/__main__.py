"""python ocr.py INPUT [-o OUT] [--unwarp] [--textline-ori] [--no-doc-ori] [--dpi 200]

INPUT is a PDF/image or a folder of them. The text goes to OUT (default out/<input name>.txt),
pages separated by a form feed; an OUT ending in .jsonl gets one JSON answer per page instead
(words with their boxes and scores).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .pipeline import MODELS, OCR, ROOT, list_documents, ocr_document


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python ocr.py", description="OCR scanned Vietnamese documents (CPU).")
    ap.add_argument("input", type=Path, help="a PDF/image, or a folder of them")
    ap.add_argument("-o", "--out", type=Path, help="output .txt or .jsonl (default out/<input name>.txt)")
    ap.add_argument("--dpi", type=int, default=200, help="PDF pages are drawn at this resolution (default 200)")
    ap.add_argument("--unwarp", action="store_true", help="flatten curled/photographed pages (UVDoc)")
    ap.add_argument("--textline-ori", action="store_true", help="fix upside-down text lines")
    ap.add_argument("--no-doc-ori", action="store_true", help="skip the page rotation check")
    ap.add_argument("--models", type=Path, default=MODELS, help=f"model folder (default {MODELS})")
    args = ap.parse_args(argv)

    if not args.input.exists():
        print(f"not found: {args.input}", file=sys.stderr)
        return 1
    docs = list_documents(args.input)
    if not docs:
        print(f"no PDF/image found in {args.input}", file=sys.stderr)
        return 1
    if not (args.models / "vietocr_encoder.npz").exists():
        print(f"models missing in {args.models}: unzip the doc-scan-slim release zip", file=sys.stderr)
        return 1
    out = args.out or ROOT / "out" / f"{args.input.resolve().name}.txt"
    ocr = OCR(args.models)
    options = dict(doc_ori=not args.no_doc_ori, unwarp=args.unwarp, textline_ori=args.textline_ori)
    as_json = out.suffix.lower() == ".jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with out.open("w", encoding="utf-8") as f:
        first = True
        for path, name in docs:
            t = time.perf_counter()
            try:
                for page in ocr_document(path, ocr, args.dpi, name, **options):
                    if as_json:
                        f.write(json.dumps(page, ensure_ascii=False) + "\n")
                    else:
                        f.write(("" if first else "\f\n") + page["text"] + "\n")
                    f.flush()
                    first = False
                    print(f"{page['id']}: {len(page['lines'])} lines, {time.perf_counter() - t:.0f}s", file=sys.stderr)
                    t = time.perf_counter()
            except ValueError as e:  # unreadable/unsupported file: say so and go on
                failed += 1
                print(f"{name}: SKIPPED: {e}", file=sys.stderr)
    print(f"done -> {out}", file=sys.stderr)
    return 1 if failed == len(docs) else 0


if __name__ == "__main__":
    sys.exit(main())

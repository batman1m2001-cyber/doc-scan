"""What every feature reads: the project's folders and its settings. The
environment is read here and nowhere else."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"  # what runs read, and what they keep
OUT = ROOT / "out"  # what runs write; safe to delete

# the models are resources.yaml keys (`ocr:` category, src/ocr/_resources.py)
INPUT = Path(os.environ.get("DOCSCAN_INPUT") or DATA / "inbox")  # a PDF/image, or a folder of them

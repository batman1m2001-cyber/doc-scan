"""What every feature reads: the project's folders and its settings. The
environment is read here and nowhere else."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"  # what runs read, and what they keep
OUT = ROOT / "out"  # what runs write; safe to delete

MODELS = Path(os.environ.get("DOCSCAN_MODELS") or DATA / "models")  # the ONNX models (not in git)
INPUT = Path(os.environ.get("DOCSCAN_INPUT") or DATA / "inbox")  # a PDF/image, or a folder of them
THREADS = int(os.environ.get("DOCSCAN_THREADS") or 0)  # ONNX Runtime intra-op threads; 0 = its default

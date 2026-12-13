"""OCR scanned Vietnamese documents:  python ocr.py scan.pdf   (python ocr.py --help for options).

Needs only numpy, scipy and Pillow (all in Anaconda) and the models in data/models
(python scripts/fetch_models.py). Runs from any folder: nothing to install.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from docscan.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())

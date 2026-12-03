#!/usr/bin/env python3
"""Submit CVBench to the Gemini Batch API (see evaluation/batch.py).

    python evaluation/gemini/submit_batch.py -c gemini_25_flash --dry_run --limit 5   # write requests only
    python evaluation/gemini/submit_batch.py -c gemini_25_flash
    python evaluation/gemini/submit_batch.py -c gemini_25_flash --retry_failed   # send failed requests again
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.batch import submit_main  # noqa: E402
from evaluation.gemini import common  # noqa: E402

if __name__ == "__main__":
    submit_main(common)

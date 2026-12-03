#!/usr/bin/env python3
"""Collect the Gemini Batch API results of CVBench and score them (see evaluation/batch.py).

    python evaluation/gemini/process_batch.py -c gemini_25_flash              # wait, download and score
    python evaluation/gemini/process_batch.py -c gemini_25_flash --no_wait    # check once
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.batch import process_main  # noqa: E402
from evaluation.gemini import common  # noqa: E402

if __name__ == "__main__":
    process_main(common)

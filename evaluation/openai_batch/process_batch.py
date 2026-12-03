#!/usr/bin/env python3
"""Collect the OpenAI Batch API results of CVBench and score them (see evaluation/batch.py).

    python evaluation/openai_batch/process_batch.py -c gpt_5              # wait, download and score
    python evaluation/openai_batch/process_batch.py -c gpt_5 --no_wait    # check once
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.batch import process_main  # noqa: E402
from evaluation.openai_batch import common  # noqa: E402

if __name__ == "__main__":
    process_main(common)

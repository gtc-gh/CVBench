#!/usr/bin/env python3
"""Submit CVBench to the OpenAI Batch API (see evaluation/batch.py).

    python evaluation/openai_batch/submit_batch.py -c gpt_5 --dry_run --limit 5   # write requests only
    python evaluation/openai_batch/submit_batch.py -c gpt_5
    python evaluation/openai_batch/submit_batch.py -c gpt_5 --retry_failed   # send failed requests again
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.batch import submit_main  # noqa: E402
from evaluation.openai_batch import common  # noqa: E402

if __name__ == "__main__":
    submit_main(common)

#!/usr/bin/env python3
"""Token usage and estimated cost of a Gemini batch run, from its downloaded results.

    python evaluation/gemini/calculate_cost.py -c gemini_25_flash
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.batch import MANIFEST, run_dirs  # noqa: E402
from evaluation.common import load_config  # noqa: E402

# Batch API prices (50% of the standard prices), USD per 1M tokens; output includes thinking tokens
BATCH_PRICING_PER_1M = {
    "gemini-2.5-flash": {"input": 0.15, "output": 1.25},
    "gemini-2.5-flash-lite": {"input": 0.05, "output": 0.20},
}


def calculate_cost_from_logs(logs_dir: Path, model_name: str) -> Dict[str, Any]:
    manifest = json.loads((logs_dir / MANIFEST).read_text(encoding="utf-8"))
    outputs = [logs_dir / job["output"] for job in manifest["jobs"] if job.get("downloaded")]
    if not outputs:
        raise FileNotFoundError(f"No downloaded results in {logs_dir}; run process_batch.py first")
    rates = BATCH_PRICING_PER_1M.get(model_name, BATCH_PRICING_PER_1M["gemini-2.5-flash"])
    stats: Dict[str, Dict[str, int]] = {}
    for path in outputs:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            usage = (item.get("response") or {}).get("usageMetadata") or {}
            if not usage:
                continue
            s = stats.setdefault(str(item.get("key", "")).split("_")[0], dict.fromkeys(
                ("count", "prompt", "text", "image", "answer", "thought"), 0))
            s["count"] += 1
            s["prompt"] += usage.get("promptTokenCount") or 0
            s["answer"] += usage.get("candidatesTokenCount") or 0
            s["thought"] += usage.get("thoughtsTokenCount") or 0
            for detail in usage.get("promptTokensDetails") or []:
                kind = "text" if detail.get("modality") == "TEXT" else "image"
                s[kind] += detail.get("tokenCount") or 0
    total_in = sum(s["prompt"] for s in stats.values())
    total_out = sum(s["answer"] + s["thought"] for s in stats.values())
    cost = (total_in * rates["input"] + total_out * rates["output"]) / 1e6
    print(f"{model_name}: ${rates['input']}/1M input, ${rates['output']}/1M output tokens (Batch API)")
    for split, s in sorted(stats.items()):
        print(f"  {split}: {s['count']:,} requests; input {s['prompt']:,} tokens (text {s['text']:,}, images "
              f"{s['image']:,}); output {s['answer'] + s['thought']:,} tokens (answers {s['answer']:,}, "
              f"thinking {s['thought']:,})")
    print(f"  total: {total_in:,} input and {total_out:,} output tokens, about ${cost:.2f}")
    return {"model_name": model_name, "total_input_tokens": total_in, "total_output_tokens": total_out,
            "estimated_cost_usd": round(cost, 2), "rates": rates, "split_stats": stats}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-c", "--config", default="gemini_25_flash", help="Config name in evaluation/configs or a path.")
    config = load_config(parser.parse_args().config)
    calculate_cost_from_logs(run_dirs(config)[0], config["model"]["name"])


if __name__ == "__main__":
    main()

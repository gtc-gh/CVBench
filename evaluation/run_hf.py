#!/usr/bin/env python3
"""Evaluate an open multimodal model on CVBench with Hugging Face Transformers.

For models vLLM does not support, and a fallback for machines where vLLM does not run
(for example tensor-parallel errors). It answers one question at a time, with the model
spread over the given GPUs (``device_map="auto"``), and uses the same prompts, images,
answer parsing, checkpoints and result files as ``run_vllm.py``. Results go to
``results/<run_name>_hf/``.

Examples::

    python evaluation/run_hf.py -c qwen25_vl_7b                  # all visible GPUs
    python evaluation/run_hf.py -c qwen25_vl_7b --gpus 0,1 --limit 20
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.common import (extract_unparsed, load_config, load_samples, make_record, sample_key,  # noqa: E402
                               save_results)
from evaluation.run_vllm import check_images, load_processor, open_run, prepare_input, read_checkpoints  # noqa: E402


def stop_tokens(tokenizer, generation_config):
    """(end-of-answer token ids, padding id): the tokenizer's end of turn and whatever the
    model's generation config lists (some list only the end of text, not the end of turn)."""
    configured = generation_config.eos_token_id
    configured = configured if isinstance(configured, (list, tuple)) else [configured]
    eos = sorted({int(token) for token in [tokenizer.eos_token_id, *configured] if token is not None})
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (eos[0] if eos else None)
    return eos, pad


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-c", "--config", default="qwen25_vl_7b", help="Config name in evaluation/configs or a path.")
    parser.add_argument("--eval_type", choices=("all", "spatial", "temporal"), default="all")
    parser.add_argument("--limit", type=int, default=0, help="Only the first N questions (for a quick test).")
    parser.add_argument("--gpus", help="Comma-separated GPU ids (default: CUDA_VISIBLE_DEVICES or all GPUs).")
    parser.add_argument("--run_name", help="Override the run name (default: output.run_name + '_hf').")
    args = parser.parse_args()

    config = load_config(args.config)
    inference = config["inference"]
    config["output"]["run_name"] = args.run_name or config["output"]["run_name"] + "_hf"
    samples = load_samples(config, args.eval_type, args.limit)
    if not samples:
        sys.exit("no questions selected")
    check_images(samples, inference)
    logs_dir, results_dir = open_run(config)

    completed = read_checkpoints(logs_dir)
    pending = [(s, x) for s, x in samples if sample_key(s, x) not in completed]
    print(f"Model {config['model']['name']}: {len(samples) - len(pending)} questions done, {len(pending)} to go")
    if pending:
        if args.gpus:
            os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForImageTextToText

        name = config["model"]["name"]
        # the repository as a local folder: some processors with their own code only load from one
        source = name if Path(name).is_dir() else snapshot_download(name, revision=config["model"].get("revision"))
        processors = {}

        def processor_of(split):
            key = json.dumps((inference.get("processor_kwargs") or {}).get(split) or {}, sort_keys=True)
            if key not in processors:
                processors[key] = load_processor(config, split, source)
            return processors[key]

        model = AutoModelForImageTextToText.from_pretrained(
            source, dtype=getattr(torch, inference.get("dtype", "bfloat16")), device_map="auto",
            trust_remote_code=bool(config["model"].get("trust_remote_code", False))).eval()
        eos, pad = stop_tokens(processor_of(pending[0][0]).tokenizer, model.generation_config)
        max_tokens = int(inference.get("max_tokens", 16))
        options = config["prompts"]["options"]
        checkpoint = logs_dir / f"predictions.{time.strftime('%Y%m%d-%H%M%S')}.hf.jsonl"
        start = time.time()
        with open(checkpoint, "a", encoding="utf-8") as stream:
            for done, (split, sample) in enumerate(pending, 1):
                processor = processor_of(split)
                item = prepare_input(split, sample, config, processor)
                batch = processor(text=[item["prompt"]], images=item["multi_modal_data"]["image"],
                                  return_tensors="pt")
                if batch["input_ids"].shape[1] + max_tokens > int(inference["max_model_len"]):
                    sys.exit(f"{sample_key(split, sample)}: the prompt has {batch['input_ids'].shape[1]} tokens, "
                             f"which does not fit max_model_len ({inference['max_model_len']})")
                batch = batch.to(model.device)
                with torch.inference_mode():
                    out = model.generate(**batch, max_new_tokens=max_tokens, do_sample=False,
                                         eos_token_id=eos, pad_token_id=pad)
                new_tokens = out[0, batch["input_ids"].shape[1]:]
                raw = processor.decode(new_tokens, skip_special_tokens=True)
                record = make_record(split, sample, raw, int(batch["input_ids"].shape[1]), len(new_tokens), options)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                if done % 20 == 0 or done == len(pending):
                    print(f"{done}/{len(pending)} done, {done / (time.time() - start):.2f} questions/s", flush=True)
        completed = read_checkpoints(logs_dir)

    missing = [sample_key(s, x) for s, x in samples if sample_key(s, x) not in completed]
    if missing:
        sys.exit(f"{len(missing)} questions have no prediction")
    records = [completed[sample_key(s, x)] for s, x in samples]
    extract_unparsed(records, config, logs_dir / "fallback_extractions.jsonl")
    save_results(records, results_dir, config)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Evaluate an open multimodal model on CVBench with vLLM, on every GPU at once.

The questions are split across copies of the model (data parallel), each running
on ``--tp`` GPUs (tensor parallel): ``--gpus 0,1,2,3 --tp 1`` runs four copies. Each
copy hands vLLM chunks of requests (bounded by ``--chunk`` questions and
``--chunk_images`` images), so its scheduler batches them continuously, while a
background thread loads the images of the next chunk. Every copy appends its
predictions to its own checkpoint in ``logs/<run_name>/``; an interrupted run resumes
where it stopped, and the parent process merges the checkpoints into
``results/<run_name>/all_predictions.csv`` and ``final_metrics.json``.

Each image is resized to 796 x 448 and preceded by its label (``view1``, or ``Frame 3,
view1`` with frames numbered from 1 as in the questions); temporal questions use at most
``max_frames`` evenly spaced frames per clip. Answers the rule-based parser cannot read
are read by ``fallback_extractor_model`` (Gemini-2.5-Flash-Lite, needs ``GEMINI_API_KEY``).
The optional settings of the newer configs are described in ``evaluation/README.md``.

Examples::

    python evaluation/run_vllm.py -c qwen25_vl_7b --check          # check the images, no GPU
    python evaluation/run_vllm.py -c qwen25_vl_7b                  # all GPUs, one model copy per GPU
    python evaluation/run_vllm.py -c qwen25_vl_7b --gpus 0,1,2,3 --tp 2   # two copies on two GPUs each
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.common import (extract_unparsed, image_references, load_config, load_samples,  # noqa: E402
                               make_record, render_question, resolve_repo_path, sample_key, save_results)

# settings that change the predictions (parallelism and chunking do not)
SIGNATURE_KEYS = ("max_frames", "max_images", "target_size", "max_model_len", "max_tokens", "temperature", "dtype")
# optional settings that change the predictions too; part of the run signature only when set
OPTIONAL_SIGNATURE_KEYS = ("chat_template_kwargs", "system_in_user", "images_first", "processor_kwargs", "vllm_kwargs")
IMAGE_LABELS = "view<k>; Frame <n, from 1>, view<k>"   # part of the run signature


def detect_gpus() -> List[str]:
    if os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
        return [g.strip() for g in os.environ["CUDA_VISIBLE_DEVICES"].split(",") if g.strip()]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
        return [line.strip() for line in out.splitlines() if line.strip()]
    except (OSError, subprocess.CalledProcessError):
        return []


def check_images(samples, inference) -> None:
    for split, sample in samples:
        refs = image_references(split, sample, int(inference["max_frames"]))
        if len(refs) > int(inference["max_images"]):
            raise ValueError(f"{sample_key(split, sample)} has {len(refs)} images, more than max_images")
        for _, path in refs:
            if not path.is_file():
                raise FileNotFoundError(f"{sample_key(split, sample)}: missing {path} "
                                        "(build the images first, see data_preparation/README.md)")


# ---------------------------------------------------------------------------- worker

def build_messages(split: str, sample: Dict[str, Any], config: Dict[str, Any]):
    """(chat messages, image paths in the order the model gets them) of one question.

    By default every image follows its label (``view1:``, ``Frame 3, view1:``) and the system
    prompt has its own message. ``images_first`` is for chat templates that put the images
    before the text and number them: all images, then one text that names them
    (``Image 5: Frame 2, view1``) and asks the question. ``system_in_user`` is for chat
    templates without a system role: the system prompt opens the user text.
    """
    inference = config["inference"]
    references = image_references(split, sample, int(inference["max_frames"]))
    system = config["prompts"]["big_model_system_prompt"].strip()
    question = render_question(sample, config["prompts"]["user_instruction_template"])
    if inference.get("images_first"):
        names = "\n".join(f"Image {index}: {label}" for index, (label, _) in enumerate(references, 1))
        content = [{"type": "image", "image": str(path)} for _, path in references]
        content.append({"type": "text", "text": f"{names}\n\n{question}"})
    else:
        content = []
        for label, path in references:
            content.append({"type": "text", "text": f"{label}:"})
            content.append({"type": "image", "image": str(path)})
        content.append({"type": "text", "text": question})
    if not inference.get("system_in_user"):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
    else:
        first_text = next(part for part in content if part["type"] == "text")
        first_text["text"] = f"{system}\n\n{first_text['text']}"
        messages = [{"role": "user", "content": content}]
    return messages, [path for _, path in references]


def prepare_input(split: str, sample: Dict[str, Any], config: Dict[str, Any], processor: Any) -> Dict[str, Any]:
    from PIL import Image

    inference = config["inference"]
    size = tuple(inference["target_size"])
    messages, paths = build_messages(split, sample, config)
    images = []
    for path in paths:
        with Image.open(path) as source:
            images.append(source.resize(size, Image.Resampling.LANCZOS).convert("RGB"))
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           **(inference.get("chat_template_kwargs") or {}))
    return {"prompt": prompt, "multi_modal_data": {"image": images}}


def load_processor(config: Dict[str, Any], split: str = "", source: str = "") -> Any:
    """The model's processor; ``source`` is a local copy of the model repository, if any."""
    from transformers import AutoProcessor

    kwargs = dict((config["inference"].get("processor_kwargs") or {}).get(split) or {})
    if not source and config["model"].get("revision"):
        kwargs["revision"] = config["model"]["revision"]
    return AutoProcessor.from_pretrained(source or config["model"]["name"],
                                         trust_remote_code=bool(config["model"].get("trust_remote_code", False)),
                                         **kwargs)


def make_batches(shard: List[Any], chunk: int, chunk_images: int, max_frames: int) -> List[List[Any]]:
    """Split a shard into chunks of at most ``chunk`` questions and ``chunk_images`` images.

    vLLM preprocesses every request of a chunk before it starts, so the host memory a chunk
    needs grows with its number of images (a temporal question has up to 32, a spatial one 4).
    """
    batches, current, images = [], [], 0
    for item in shard:
        count = len(image_references(item[0], item[1], max_frames))
        if current and (len(current) >= chunk or images + count > chunk_images):
            batches.append(current)
            current, images = [], 0
        current.append(item)
        images += count
    if current:
        batches.append(current)
    return batches


def auto_chunk_images(copies: int, max_images: int, cap: int = 512, mb_per_image: int = 8) -> int:
    """Images per chunk that fit in a quarter of the free host memory, shared by the copies.

    About 8 MB per image covers the decoded image, its pixel tensor in vLLM and the
    prefetched next chunk. Capped at ``cap``; never below one question (``max_images``).
    """
    try:
        with open("/proc/meminfo", encoding="ascii") as stream:
            free_kb = next(int(line.split()[1]) for line in stream if line.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError):
        return max(max_images, 256)
    budget = free_kb // 1024 // 4 // max(copies, 1) // mb_per_image
    return max(max_images, min(cap, budget))


def worker(rank: int, gpus: List[str], shard: List[Any], config: Dict[str, Any], checkpoint: str,
           chunk: int, chunk_images: int, image_workers: int, max_num_seqs: int) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
    # torch.compile would otherwise start one compile process per CPU core in every copy
    # (about 0.4 GB each, kept for the whole run); compiled kernels are cached anyway.
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    from vllm import LLM, SamplingParams

    inference = config["inference"]
    width, height = map(int, inference["target_size"])
    processor = load_processor(config)
    llm = LLM(model=config["model"]["name"], revision=config["model"].get("revision"),
              dtype=inference.get("dtype", "bfloat16"),
              trust_remote_code=bool(config["model"].get("trust_remote_code", False)),
              tensor_parallel_size=len(gpus), gpu_memory_utilization=float(inference.get("gpu_memory_utilization", 0.9)),
              max_model_len=int(inference["max_model_len"]), max_num_seqs=max_num_seqs,
              limit_mm_per_prompt={"image": {"count": int(inference["max_images"]), "width": width, "height": height}},
              mm_processor_cache_gb=0,  # every image is used once: a cache only costs memory
              **(inference.get("vllm_kwargs") or {}))
    sampling = SamplingParams(temperature=float(inference.get("temperature", 0.0)),
                              max_tokens=int(inference.get("max_tokens", 16)))
    pool = ThreadPoolExecutor(image_workers)

    def prepare(batch):
        return list(pool.map(lambda item: prepare_input(item[0], item[1], config, processor), batch))

    batches = make_batches(shard, chunk, chunk_images, int(inference["max_frames"]))
    ahead = ThreadPoolExecutor(1)
    nxt = ahead.submit(prepare, batches[0]) if batches else None
    done, start = 0, time.time()
    for b, batch in enumerate(batches):
        inputs = nxt.result()
        nxt = ahead.submit(prepare, batches[b + 1]) if b + 1 < len(batches) else None
        outputs = llm.generate(inputs, sampling_params=sampling, use_tqdm=False)
        if len(outputs) != len(batch):
            raise RuntimeError("vLLM returned a different number of outputs than inputs")
        with open(checkpoint, "a", encoding="utf-8") as stream:
            for (split, sample), output in zip(batch, outputs):
                record = make_record(split, sample, output.outputs[0].text, len(output.prompt_token_ids or []),
                                     len(output.outputs[0].token_ids or []), config["prompts"]["options"])
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        done += len(batch)
        rate = done / (time.time() - start)
        print(f"[copy {rank} on GPU {','.join(gpus)}] {done}/{len(shard)} done, {rate:.2f} questions/s", flush=True)


# ---------------------------------------------------------------------------- main

def read_checkpoints(logs_dir: Path) -> Dict[str, Dict[str, Any]]:
    completed = {}
    for path in sorted(logs_dir.glob("predictions*.jsonl")):
        # a copy stopped while writing (Ctrl-C, out of memory) can leave its last line cut,
        # possibly inside a multi-byte character; that question is simply run again
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if number < len(lines):
                    raise ValueError(f"{path}: line {number} is not valid JSON") from None
                print(f"{path}: ignoring its incomplete last line (the question runs again)", flush=True)
                continue
            completed[record["sample_key"]] = record
    return completed


# arguments run_vllm.py passes to vllm.LLM itself: inference.vllm_kwargs must not repeat them
LLM_ARGUMENTS = {"model", "revision", "dtype", "trust_remote_code", "tensor_parallel_size", "gpu_memory_utilization",
                 "max_model_len", "max_num_seqs", "limit_mm_per_prompt", "mm_processor_cache_gb"}


def check_options(config: Dict[str, Any]) -> None:
    """Stop early on optional settings that would only fail, or be ignored, once the model is loading."""
    inference = config["inference"]
    clash = sorted(set(inference.get("vllm_kwargs") or {}) & LLM_ARGUMENTS)
    if clash:
        sys.exit(f"inference.vllm_kwargs repeats {clash}, which run_vllm.py sets itself; use the inference keys")
    unknown = sorted(set(inference.get("processor_kwargs") or {}) - {"spatial", "temporal"})
    if unknown:
        sys.exit(f"inference.processor_kwargs is given per split (spatial: {{...}}, temporal: {{...}}), not {unknown}")


def open_run(config: Dict[str, Any]):
    """logs/ and results/ folders of a run; refuses to resume a run made with other settings."""
    check_options(config)
    inference = config["inference"]
    run_name = config["output"]["run_name"]
    logs_dir = resolve_repo_path(config["output"].get("logs_dir", "logs")) / run_name
    results_dir = resolve_repo_path(config["output"].get("results_dir", "results")) / run_name
    logs_dir.mkdir(parents=True, exist_ok=True)
    # Predictions are stored per question, so runs with --limit / --eval_type share them: the
    # signature covers the settings and the whole benchmark, not the selected questions.
    settings = {k: inference.get(k) for k in SIGNATURE_KEYS}
    settings.update({k: inference[k] for k in OPTIONAL_SIGNATURE_KEYS if inference.get(k)})
    signature_data = {"model": config["model"]["name"], "inference": settings,
                      **({"revision": config["model"]["revision"]} if config["model"].get("revision") else {}),
                      "image_labels": IMAGE_LABELS, "prompts": config["prompts"],
                      "annotations_sha256": hashlib.sha256(json.dumps(load_samples(config), sort_keys=True,
                                                                      ensure_ascii=False).encode("utf-8")).hexdigest()}
    signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True).encode()).hexdigest()
    signature_path = logs_dir / "run_signature.json"
    has_predictions = any(logs_dir.glob("predictions*.jsonl"))
    if signature_path.is_file() and has_predictions:
        if json.loads(signature_path.read_text())["sha256"] != signature:
            sys.exit(f"{logs_dir} holds predictions made with other settings or annotations; "
                     "use another --run_name or delete that folder")
    elif has_predictions:
        sys.exit(f"{logs_dir} holds predictions without a run signature; use another --run_name")
    else:   # nothing predicted yet: (re)write the signature
        signature_path.write_text(json.dumps({"sha256": signature, "settings": signature_data}, indent=2))
    return logs_dir, results_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-c", "--config", default="qwen25_vl_7b", help="Config name in evaluation/configs or a path.")
    parser.add_argument("--eval_type", choices=("all", "spatial", "temporal"), default="all")
    parser.add_argument("--limit", type=int, default=0, help="Only the first N questions (for a quick test).")
    parser.add_argument("--gpus", help="Comma-separated GPU ids (default: CUDA_VISIBLE_DEVICES or all GPUs).")
    parser.add_argument("--tp", type=int, help="GPUs per model copy (default: tensor_parallel_size of the config).")
    parser.add_argument("--chunk", type=int, default=256, help="At most this many questions handed to vLLM at a time per copy.")
    parser.add_argument("--chunk_images", type=int,
                        help="At most this many images per chunk, which bounds the host memory of each copy "
                             "(default: from the free memory, at most 512).")
    parser.add_argument("--max_num_seqs", type=int, default=32, help="Sequences vLLM runs together per copy.")
    parser.add_argument("--image_workers", type=int, default=8, help="Threads loading images per copy.")
    parser.add_argument("--max_frames", type=int, help="Override the config's max_frames per clip.")
    parser.add_argument("--run_name", help="Override output.run_name.")
    parser.add_argument("--check", action="store_true", help="Only check that every image exists; no GPU.")
    args = parser.parse_args()

    config = load_config(args.config)
    inference = config["inference"]
    if args.max_frames is not None:
        inference["max_frames"] = args.max_frames
    if args.run_name:
        config["output"]["run_name"] = args.run_name
    samples = load_samples(config, args.eval_type, args.limit)
    if not samples:
        sys.exit("no questions selected")
    check_images(samples, inference)
    if args.check:
        print(f"Checked {len(samples)} questions and their images; no model was loaded")
        return

    if inference.get("processor_kwargs"):
        sys.exit("inference.processor_kwargs is only read by run_hf.py; run this config with it")
    logs_dir, results_dir = open_run(config)

    completed = read_checkpoints(logs_dir)
    wanted = {sample_key(s, x) for s, x in samples}
    pending = [(s, x) for s, x in samples if sample_key(s, x) not in completed]
    print(f"Model {config['model']['name']}: {len(wanted & set(completed))} questions done, {len(pending)} to go")
    if pending:
        gpus = args.gpus.split(",") if args.gpus else detect_gpus()
        tp = args.tp or int(inference.get("tensor_parallel_size", 1))
        if not gpus or len(gpus) < tp:
            sys.exit(f"need at least {tp} GPU(s), found {gpus or 'none'}")
        groups = [gpus[i * tp:(i + 1) * tp] for i in range(len(gpus) // tp)]
        shards = [pending[i::len(groups)] for i in range(len(groups))]
        chunk_images = args.chunk_images or auto_chunk_images(len(groups), int(inference["max_images"]))
        print(f"{len(groups)} model copies ({tp} GPU(s) each): " + "; ".join(",".join(g) for g in groups)
              + f"; chunks of at most {args.chunk} questions and {chunk_images} images", flush=True)
        ctx = mp.get_context("spawn")
        procs = []
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for rank, (group, shard) in enumerate(zip(groups, shards)):
            if not shard:
                continue
            p = ctx.Process(target=worker, args=(rank, group, shard, config,
                                                 str(logs_dir / f"predictions.{stamp}.copy{rank}.jsonl"),
                                                 args.chunk, chunk_images, args.image_workers, args.max_num_seqs))
            p.start()
            procs.append(p)
        try:
            for p in procs:
                p.join()
        except KeyboardInterrupt:
            for p in procs:
                p.terminate()
            sys.exit("interrupted; run the same command again to resume")
        failed = [p.exitcode for p in procs if p.exitcode]
        if failed:
            sys.exit(f"{len(failed)} model copies failed; their finished questions are kept, run again to resume")
        completed = read_checkpoints(logs_dir)

    missing = wanted - set(completed)
    if missing:
        sys.exit(f"{len(missing)} questions have no prediction")
    records = [completed[sample_key(s, x)] for s, x in samples]
    extract_unparsed(records, config, logs_dir / "fallback_extractions.jsonl")
    save_results(records, results_dir, config)


if __name__ == "__main__":
    main()

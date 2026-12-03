"""Batch API workflow shared by the Gemini (``evaluation/gemini``) and OpenAI (``evaluation/openai_batch``) evaluators.

``submit_batch.py`` writes the requests of the selected questions to ``logs/<run_name>/batch_input_<k>.jsonl``
(at most ``batch.max_requests`` requests and ``batch.max_file_mb`` MB per file), uploads them and starts one
batch job per file; ``manifest.json`` records the jobs, and an interrupted submission resumes when run again.
Every request holds all images of the question (the four views, or every frame of the four clips, frame by
frame), resized to 796 x 448 and without labels, then the question.

``process_batch.py`` waits for the jobs, downloads their results to ``batch_output_<k>.jsonl``, reads the answer
letters (rule-based parser, then ``fallback_extractor_model`` for answers it cannot read) and writes
``results/<run_name>/all_predictions.csv`` and ``final_metrics.json``. A request that failed counts as wrong;
``submit_batch.py --retry_failed`` sends the failed requests again, and the next ``process_batch.py`` uses them.

A provider module (``evaluation/gemini/common.py``, ``evaluation/openai_batch/common.py``) defines NAME, FOLDER,
KEY_ENV, DEFAULT_CONFIG and make_client, build_request, start_job, job_state, download, parse_result.
"""

import argparse
import base64
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from evaluation.common import (extract_unparsed, image_references, load_config, load_samples, make_record,
                               resolve_repo_path, sample_key, save_results)

MANIFEST = "manifest.json"
EXTRACTIONS = "fallback_extractions.jsonl"


# ---------------------------------------------------------------------------- helpers

def encode_image(path: Path, config: Dict[str, Any]) -> str:
    """The image resized to batch.target_size, as base64 JPEG."""
    from PIL import Image

    batch = config["batch"]
    if not path.is_file():
        raise FileNotFoundError(f"missing {path} (build the images first, see data_preparation/README.md)")
    with Image.open(path) as img:
        resized = img.resize(tuple(batch.get("target_size", [796, 448])), Image.LANCZOS).convert("RGB")
        buf = io.BytesIO()
        resized.save(buf, format="JPEG", quality=int(batch.get("image_quality", 90)))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def failure(error: str) -> Dict[str, Any]:
    return {"raw": "", "thought": "", "input_tokens": 0, "output_tokens": 0, "error": error or "failed"}


def run_dirs(config: Dict[str, Any]):
    run_name = config["output"]["run_name"]
    return (resolve_repo_path(config["output"].get("logs_dir", "logs")) / run_name,
            resolve_repo_path(config["output"].get("results_dir", "results")) / run_name)


def annotations_sha256(config: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(load_samples(config), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_manifest(path: Path, force: bool = False) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if "jobs" not in manifest:
        if force:
            return None
        sys.exit(f"{path} was written by an earlier version of the evaluation code: use another "
                 "output.run_name, or pass --force to submit_batch.py to start a new run")
    return manifest


def save_manifest(path: Path, manifest: Dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def with_retries(what: str, fn, attempts: int = 3):
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:  # network errors, rate limits
            if attempt == attempts:
                raise
            print(f"{what} failed ({exc}); trying again", flush=True)
            time.sleep(5 * attempt)


def api_key_of(provider, config: Dict[str, Any], api_key: Optional[str]) -> str:
    key = api_key or os.getenv(provider.KEY_ENV) or config["model"].get("api_key")
    if not key:
        sys.exit(f"Missing {provider.NAME} API key: set {provider.KEY_ENV} or pass --api_key")
    return key


def check_images(samples: List[Any], config: Dict[str, Any]) -> None:
    max_frames = int(config["batch"].get("max_frames", 0))
    missing = [path for split, sample in samples for _, path in image_references(split, sample, max_frames)
               if not path.is_file()]
    if missing:
        sys.exit(f"{len(missing)} images are missing, e.g. {missing[0]}; build them first "
                 "(see data_preparation/README.md)")


def write_inputs(provider, samples: List[Any], config: Dict[str, Any], logs_dir: Path, first: int = 1):
    """Write the requests into as few files as the limits allow; returns the jobs of the manifest."""
    max_bytes = int(float(config["batch"].get("max_file_mb", 180)) * 2 ** 20)
    max_requests = int(config["batch"].get("max_requests", 50_000))
    jobs, stream, size = [], None, 0
    try:
        for i, (split, sample) in enumerate(samples, 1):
            line = (json.dumps(provider.build_request(split, sample, config), ensure_ascii=False) + "\n").encode()
            if len(line) > max_bytes:
                raise ValueError(f"{sample_key(split, sample)}: one request is larger than batch.max_file_mb")
            if stream is None or size + len(line) > max_bytes or len(jobs[-1]["keys"]) >= max_requests:
                if stream:
                    stream.close()
                name = f"batch_input_{first + len(jobs)}.jsonl"
                stream, size = (logs_dir / name).open("wb"), 0
                jobs.append({"file": name, "keys": [], "job": None})
            stream.write(line)
            size += len(line)
            jobs[-1]["keys"].append(sample_key(split, sample))
            if i % 200 == 0 or i == len(samples):
                print(f"prepared {i}/{len(samples)} requests", flush=True)
    finally:
        if stream:
            stream.close()
    return jobs


def clear_run(logs_dir: Path) -> None:
    """Remove the files of an earlier run, so that none of its results can be read again."""
    for path in [logs_dir / MANIFEST, logs_dir / EXTRACTIONS, *logs_dir.glob("batch_input_*.jsonl"),
                 *logs_dir.glob("batch_output_*.jsonl")]:
        if path.is_file():
            path.unlink()


# ---------------------------------------------------------------------------- submit

def start_jobs(provider, config: Dict[str, Any], manifest_path: Path, manifest: Dict[str, Any], key: str) -> None:
    client = provider.make_client(key)
    for job in manifest["jobs"]:
        if job["job"]:
            continue
        path = manifest_path.parent / job["file"]
        print(f"{job['file']}: uploading {path.stat().st_size / 2 ** 20:.1f} MB ({len(job['keys'])} requests)",
              flush=True)
        name = f"{manifest['run_name']}_{Path(job['file']).stem}"
        job["job"] = with_retries(f"starting the job of {job['file']}",
                                  lambda: provider.start_job(client, path, config, name))
        save_manifest(manifest_path, manifest)   # after every job, in case of an error
        print(f"{job['file']}: batch job {job['job']}", flush=True)


def submit(provider, args) -> None:
    config = load_config(args.config)
    logs_dir, _ = run_dirs(config)
    manifest_path = logs_dir / MANIFEST
    manifest = read_manifest(manifest_path, force=args.force)
    started = bool(manifest) and any(job["job"] for job in manifest["jobs"])

    if args.retry_failed:
        if not manifest or not all(job.get("downloaded") for job in manifest["jobs"]):
            sys.exit(f"Collect the results of every job first: python evaluation/{provider.FOLDER}/process_batch.py "
                     f"-c {args.config}")
        results = collect_results(provider, logs_dir, manifest)
        failed = [(s, x) for s, x in run_samples(config, manifest)
                  if (results.get(sample_key(s, x)) or failure("no result"))["error"]]
        if not failed:
            print("No request failed; nothing to send again.")
            return
        check_images(failed, config)
        jobs = write_inputs(provider, failed, config, logs_dir, first=len(manifest["jobs"]) + 1)
        for job in jobs:
            job["retry"] = True
        print(f"Sending {len(failed)} failed request(s) again in {len(jobs)} job(s)")
        if args.dry_run:
            print("Dry run: nothing was uploaded.")
            return
        manifest["jobs"] += jobs
        save_manifest(manifest_path, manifest)
    elif (started and not args.force and not args.dry_run and any(not job["job"] for job in manifest["jobs"])
          and (manifest["eval_type"], manifest["limit"]) == (args.eval_type, args.limit)):
        print(f"Resuming the submission of {manifest_path}")
    elif started and not args.force:
        sys.exit(f"{manifest_path} holds submitted jobs: collect them with python evaluation/{provider.FOLDER}/"
                 f"process_batch.py -c {args.config}, or pass --force to start a new run (that run is discarded)")
    else:
        samples = load_samples(config, args.eval_type, args.limit)
        if not samples:
            sys.exit("no questions selected")
        check_images(samples, config)
        logs_dir.mkdir(parents=True, exist_ok=True)
        clear_run(logs_dir)
        manifest = {"provider": provider.NAME, "run_name": config["output"]["run_name"],
                    "model": config["model"]["name"], "eval_type": args.eval_type, "limit": args.limit,
                    "annotations_sha256": annotations_sha256(config), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "jobs": write_inputs(provider, samples, config, logs_dir)}
        save_manifest(manifest_path, manifest)
        print(f"{len(samples)} requests in {len(manifest['jobs'])} file(s) under {logs_dir}")
        if args.dry_run:
            print("Dry run: nothing was uploaded.")
            return

    key = api_key_of(provider, config, args.api_key)
    start_jobs(provider, config, manifest_path, manifest, key)
    print(f"Submitted; collect the results with: python evaluation/{provider.FOLDER}/process_batch.py -c {args.config}")
    if args.wait:
        process(provider, config, args.config, key, wait=True)


# ---------------------------------------------------------------------------- process

def collect_results(provider, logs_dir: Path, manifest: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Result of every request key in the downloaded outputs; a later answer replaces an earlier failure."""
    results: Dict[str, Dict[str, Any]] = {}
    for job in manifest["jobs"]:
        if not job.get("downloaded"):
            continue
        for line in (logs_dir / job["output"]).read_text(encoding="utf-8").splitlines():
            if line.strip():
                key, result = provider.parse_result(json.loads(line))
                if key not in results or results[key]["error"]:
                    results[key] = result
    return results


def run_samples(config: Dict[str, Any], manifest: Dict[str, Any]) -> List[Any]:
    keys = {key for job in manifest["jobs"] if not job.get("retry") for key in job["keys"]}
    samples = [(s, x) for s, x in load_samples(config, manifest["eval_type"], manifest["limit"])
               if sample_key(s, x) in keys]
    if len(samples) != len(keys):
        sys.exit("The annotations no longer hold every question of this run; submit it again")
    return samples


def process(provider, config: Dict[str, Any], config_arg: str, api_key: Optional[str] = None,
            wait: bool = True, poll: Optional[int] = None) -> bool:
    """Download the results of every finished job and score the run; False if jobs are still running."""
    logs_dir, results_dir = run_dirs(config)
    manifest_path = logs_dir / MANIFEST
    manifest = read_manifest(manifest_path)
    if manifest is None:
        sys.exit(f"No manifest at {manifest_path}; run submit_batch.py first")
    if manifest.get("provider") != provider.NAME:
        sys.exit(f"{manifest_path} belongs to a {manifest.get('provider')} run")
    if not all(job["job"] for job in manifest["jobs"]):
        sys.exit(f"Some request files of {manifest_path} were not submitted (dry run or interrupted submission): "
                 f"run python evaluation/{provider.FOLDER}/submit_batch.py -c {config_arg}")
    poll = poll or int(config["batch"].get("poll_interval_sec", 60))
    client, last = None, None
    while True:
        for job in [j for j in manifest["jobs"] if not j.get("downloaded")]:
            client = client or provider.make_client(api_key_of(provider, config, api_key))
            job["state"], finished = with_retries(f"checking {job['job']}", lambda: provider.job_state(client, job["job"]))
            if finished:
                job["output"] = job["file"].replace("batch_input", "batch_output")
                with_retries(f"downloading {job['job']}",
                             lambda: provider.download(client, job["job"], logs_dir / job["output"]))
                job["downloaded"] = True
                save_manifest(manifest_path, manifest)
                print(f"{job['file']}: {job['state']}, results downloaded", flush=True)
        running = [j for j in manifest["jobs"] if not j.get("downloaded")]
        if not running:
            break
        status = ", ".join(f"{j['file']}: {j['state']}" for j in running)
        if status != last:
            print(time.strftime("%H:%M:%S"), status, flush=True)
            last = status
        if not wait:
            print("Batch jobs are still running; run this command again later.")
            return False
        time.sleep(poll)

    if manifest.get("annotations_sha256") != annotations_sha256(config):
        print("WARNING: the annotations changed after the requests were sent; the answers are scored "
              "against the current annotations")
    results = collect_results(provider, logs_dir, manifest)
    options = config["prompts"]["options"]
    records = []
    for split, sample in run_samples(config, manifest):
        r = results.get(sample_key(split, sample)) or failure("no result")
        records.append(make_record(split, sample, r["raw"], r["input_tokens"], r["output_tokens"], options,
                                   thought=r["thought"], error=r["error"]))
    key = api_key or os.getenv(provider.KEY_ENV) or config["model"].get("api_key")
    extract_unparsed(records, config, logs_dir / EXTRACTIONS, {provider.KEY_NAME: key} if key else None)
    failed = sum(1 for r in records if r["error"])
    if failed:
        print(f"WARNING: {failed} request(s) failed and count as wrong; send them again with "
              f"python evaluation/{provider.FOLDER}/submit_batch.py -c {config_arg} --retry_failed, "
              "then run this command again")
    save_results(records, results_dir, config)
    return True


# ---------------------------------------------------------------------------- command line

def submit_main(provider) -> None:
    parser = argparse.ArgumentParser(description=f"Submit CVBench to the {provider.NAME} Batch API.")
    parser.add_argument("-c", "--config", default=provider.DEFAULT_CONFIG, help="Config name in evaluation/configs or a path.")
    parser.add_argument("--eval_type", choices=("all", "spatial", "temporal"), default="all")
    parser.add_argument("--limit", type=int, default=0, help="Only the first N questions (for a quick test).")
    parser.add_argument("--api_key", help=f"API key (default: {provider.KEY_ENV}).")
    parser.add_argument("--dry_run", action="store_true", help="Write the request files without uploading them.")
    parser.add_argument("--force", action="store_true", help="Start a new run even if this run has submitted jobs.")
    parser.add_argument("--retry_failed", action="store_true", help="Send the requests that failed again.")
    parser.add_argument("--wait", action="store_true", help="After submitting, wait for the results and score them.")
    submit(provider, parser.parse_args())


def process_main(provider) -> None:
    parser = argparse.ArgumentParser(description=f"Collect and score the {provider.NAME} Batch API results of CVBench.")
    parser.add_argument("-c", "--config", default=provider.DEFAULT_CONFIG, help="Config name in evaluation/configs or a path.")
    parser.add_argument("--api_key", help=f"API key (default: {provider.KEY_ENV}).")
    parser.add_argument("--no_wait", action="store_true", help="Check the jobs once and exit if they are running.")
    parser.add_argument("--poll", type=int, help="Seconds between status checks (default: batch.poll_interval_sec).")
    args = parser.parse_args()
    process(provider, load_config(args.config), args.config, args.api_key, wait=not args.no_wait, poll=args.poll)

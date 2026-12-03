"""OpenAI Batch API: requests, jobs and results of CVBench (the workflow is in evaluation/batch.py)."""

import json
from pathlib import Path
from typing import Any, Dict, Tuple

from evaluation.batch import encode_image, failure
from evaluation.common import image_references, render_question, sample_key

NAME, FOLDER, KEY_NAME, KEY_ENV, DEFAULT_CONFIG = "OpenAI", "openai_batch", "openai", "OPENAI_API_KEY", "gpt_5"
ENDPOINT = "/v1/chat/completions"
DONE = {"completed", "failed", "expired", "cancelled"}


def make_client(api_key: str):
    from openai import OpenAI

    return OpenAI(api_key=api_key)


def build_request(split: str, sample: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    """One line of a batch input file: every image of the question, then the question."""
    prompts, model = config["prompts"], config["model"]
    detail = config["batch"].get("image_detail", "auto")
    content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encode_image(path, config),
                                                   "detail": detail}}
               for _, path in image_references(split, sample, int(config["batch"].get("max_frames", 0)))]
    content.append({"type": "text", "text": render_question(sample, prompts["user_instruction_template"])})
    body = {"model": model["name"],
            "messages": [{"role": "system", "content": prompts["big_model_system_prompt"].strip()},
                         {"role": "user", "content": content}]}
    for key in ("temperature", "reasoning_effort", "max_completion_tokens"):   # unset ones keep the API defaults
        if model.get(key) is not None:
            body[key] = model[key]
    return {"custom_id": sample_key(split, sample), "method": "POST", "url": ENDPOINT, "body": body}


def start_job(client, path: Path, config: Dict[str, Any], display_name: str) -> str:
    with path.open("rb") as stream:
        file_id = client.files.create(file=stream, purpose="batch").id
    return client.batches.create(input_file_id=file_id, endpoint=ENDPOINT, completion_window="24h",
                                 metadata={"run": display_name}).id


def job_state(client, job_id: str) -> Tuple[str, bool]:
    status = client.batches.retrieve(job_id).status
    return status, status in DONE


def download(client, job_id: str, path: Path) -> None:
    """Result lines of a finished job: its output file and its error file."""
    batch = client.batches.retrieve(job_id)
    texts = [client.files.content(file_id).text for file_id in (batch.output_file_id, batch.error_file_id) if file_id]
    if not texts:
        print(f"{job_id}: {batch.status} without results", flush=True)
    path.write_text("".join(t if t.endswith("\n") else t + "\n" for t in texts if t), encoding="utf-8")


def parse_result(item: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    key, response = str(item.get("custom_id", "")), item.get("response") or {}
    if item.get("error") or response.get("status_code") != 200:
        return key, failure(json.dumps(item.get("error") or response.get("body") or "no response"))
    body = response.get("body") or {}
    raw = ((body.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    usage = body.get("usage") or {}
    return key, {"raw": raw, "thought": "", "input_tokens": usage.get("prompt_tokens") or 0,
                 "output_tokens": usage.get("completion_tokens") or 0, "error": ""}

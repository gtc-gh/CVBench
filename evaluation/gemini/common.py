"""Gemini Batch API: requests, jobs and results of CVBench (the workflow is in evaluation/batch.py)."""

import json
from pathlib import Path
from typing import Any, Dict, Tuple

from evaluation.batch import encode_image, failure
from evaluation.common import image_references, render_question, sample_key

NAME, FOLDER, KEY_NAME, KEY_ENV, DEFAULT_CONFIG = "Gemini", "gemini", "gemini", "GEMINI_API_KEY", "gemini_25_flash"
TERMINAL_STATES = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}


def make_client(api_key: str):
    from google import genai

    return genai.Client(api_key=api_key)


def build_request(split: str, sample: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
    """One line of a batch input file: every image of the question, then the question."""
    prompts, model = config["prompts"], config["model"]
    parts = [{"inlineData": {"mimeType": "image/jpeg", "data": encode_image(path, config)}}
             for _, path in image_references(split, sample, int(config["batch"].get("max_frames", 0)))]
    parts.append({"text": render_question(sample, prompts["user_instruction_template"])})
    return {
        "key": sample_key(split, sample),
        "request": {
            "contents": [{"role": "user", "parts": parts}],
            "system_instruction": {"parts": [{"text": prompts["big_model_system_prompt"].strip()}]},
            "generation_config": {"temperature": float(model.get("temperature", 0.0)),
                                  "thinking_config": {"include_thoughts": bool(model.get("include_thoughts", True))}},
        },
    }


def start_job(client, path: Path, config: Dict[str, Any], display_name: str) -> str:
    from google.genai import types

    uploaded = client.files.upload(file=str(path), config=types.UploadFileConfig(display_name=display_name,
                                                                                 mime_type="application/jsonl"))
    return client.batches.create(model=config["model"]["name"], src=uploaded.name,
                                 config={"display_name": display_name}).name


def job_state(client, job_id: str) -> Tuple[str, bool]:
    state = client.batches.get(name=job_id).state.name
    return state, state in TERMINAL_STATES


def download(client, job_id: str, path: Path) -> None:
    """Result lines of a finished job (answers and per-request errors); none if the job failed."""
    job = client.batches.get(name=job_id)
    data = b""
    if job.state.name == "JOB_STATE_SUCCEEDED" and job.dest and job.dest.file_name:
        data = client.files.download(file=job.dest.file_name)
    else:
        print(f"{job_id}: {job.state.name} without results ({job.error})", flush=True)
    path.write_bytes(data)


def parse_result(item: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    key, response = str(item.get("key", "")), item.get("response")
    if item.get("error") or not response:
        return key, failure(json.dumps(item.get("error") or "no response"))
    raw = thought = ""
    candidates = response.get("candidates") or []
    for part in ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []:
        if part.get("thought"):
            thought += part.get("text", "")
        elif part.get("text"):
            raw += part["text"]
    usage = response.get("usageMetadata") or response.get("usage_metadata") or {}
    return key, {"raw": raw, "thought": thought, "input_tokens": usage.get("promptTokenCount") or 0,
                 "output_tokens": (usage.get("candidatesTokenCount") or 0) + (usage.get("thoughtsTokenCount") or 0),
                 "error": ""}

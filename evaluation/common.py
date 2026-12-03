"""Shared configuration, prompt, answer and result helpers for CVBench evaluators."""

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml


REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = REPO_ROOT / "evaluation" / "configs"
DEFAULT_EXTRACTOR = "gemini-2.5-flash-lite"
SINGLE_ANSWER_REGEX = re.compile(r"^\s*[\[(]?\s*([A-E])\s*[\])\s.!]*$", re.IGNORECASE)
FINAL_ANSWER_REGEX = re.compile(
    r"\bfinal\s+(?:answer|choice|option)\s*(?:is\s+|[:=]\s*)?"
    r"[\s*$\[(]*(?:\\boxed\s*\{\s*)?([A-E])\b",
    re.IGNORECASE,
)


def resolve_config_path(config_input: Any) -> Path:
    path = Path(str(config_input).strip())
    if path.is_file():
        return path.resolve()
    repo_candidate = (REPO_ROOT / path).resolve()
    if repo_candidate.is_file():
        return repo_candidate
    name = path.name
    if not name.endswith((".yaml", ".yml")):
        candidate = CONFIGS_DIR / f"{name}.yaml"
        if candidate.is_file():
            return candidate
    candidate = CONFIGS_DIR / name
    return candidate if candidate.is_file() else repo_candidate


def resolve_repo_path(path_str: str, base_dir: Optional[Path] = None) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else ((base_dir or REPO_ROOT) / path).resolve()


def load_config(config_input: Any) -> Dict[str, Any]:
    path = resolve_config_path(config_input)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if "prompts" not in config:
        prompts_path = resolve_config_path(config.get("prompts_config", "prompts.yaml"))
        if not prompts_path.is_file():
            raise FileNotFoundError(f"Prompts configuration file not found: {prompts_path}")
        with prompts_path.open(encoding="utf-8") as stream:
            prompts_data = yaml.safe_load(stream) or {}
        config["prompts"] = prompts_data.get("prompts", prompts_data)
    return config


def render_question(sample: Dict[str, Any], template: str) -> str:
    answers = sample.get("answers", {})
    return template.format(
        question=sample.get("question", ""),
        **{f"opt{letter}": answers.get(letter, "") for letter in "ABCDE"},
    ).strip()


def parse_letter(output_text: str, options: List[str]) -> str:
    if not output_text:
        return "Invalid"
    text = output_text.strip()
    allowed = {option.upper() for option in options}
    single = SINGLE_ANSWER_REGEX.fullmatch(text)
    if single:
        answer = single.group(1).upper()
        return answer if answer in allowed else "Invalid"
    final_answers = [match.group(1).upper() for match in FINAL_ANSWER_REGEX.finditer(text)]
    if final_answers:
        return final_answers[-1] if final_answers[-1] in allowed else "Invalid"
    return "Invalid"


# ---------------------------------------------------------------------------- samples

def sample_key(split: str, sample: Dict[str, Any]) -> str:
    return f"{split}_sample_{sample['number']}"


def load_samples(config: Dict[str, Any], eval_type: str = "all", limit: int = 0) -> List[Any]:
    """[(split, sample)] of the selected splits, in annotation order."""
    selected = []
    for split in ("spatial", "temporal"):
        if eval_type not in ("all", split):
            continue
        with resolve_repo_path(config["data"][f"{split}_json"]).open(encoding="utf-8") as stream:
            selected.extend((split, sample) for sample in json.load(stream))
    if limit and limit > 0:
        selected = selected[:limit]
    keys = [sample_key(split, sample) for split, sample in selected]
    if len(set(keys)) != len(keys):
        raise ValueError("Annotation sample keys are not unique")
    return selected


def selected_frames(sample: Dict[str, Any], max_frames: int):
    """(frame index from 0, {view: path}) of at most max_frames evenly spaced frames of a clip;
    (None, {view: path}) for a spatial sample."""
    views = sample["views"]
    if isinstance(views, dict):
        yield None, views
        return
    if not isinstance(views, list) or not views:
        raise ValueError(f"Sample {sample.get('number')} has no frames")
    if max_frames > 0 and len(views) > max_frames:
        indices = [0] if max_frames == 1 else \
            [round(i * (len(views) - 1) / (max_frames - 1)) for i in range(max_frames)]
    else:
        indices = range(len(views))
    for index in indices:
        frame = views[index]
        yield frame.get("frame_id", index), frame["views"]


def image_references(split: str, sample: Dict[str, Any], max_frames: int) -> List[Any]:
    """[(label, image path)] in the order the images are given to the model.

    Labels are ``view1``..``view4``, and ``Frame <n>, view<k>`` for clips, with the frames
    numbered from 1 as in the questions ("from frame 1 to frame 10").
    """
    references = []
    for frame_id, views in selected_frames(sample, max_frames):
        for view_name, relative_path in sorted(views.items()):
            label = f"Frame {frame_id + 1}, {view_name}" if split == "temporal" else view_name
            references.append((label, resolve_repo_path(relative_path)))
    if not references:
        raise ValueError(f"Sample {sample_key(split, sample)} has no images")
    return references


# ---------------------------------------------------------------------------- answers

def make_record(split: str, sample: Dict[str, Any], raw: str, input_tokens: int, output_tokens: int,
                options: List[str], thought: str = "", error: str = "") -> Dict[str, Any]:
    """One row of all_predictions.csv; ``error`` says why a request got no answer."""
    raw = (raw or "").strip()
    pred = parse_letter(raw, options)
    gt = str(sample["gt_answer"]).strip().upper()
    return {
        "sample_key": sample_key(split, sample), "split": split, "number": sample["number"],
        "folder": sample.get("folder"), "question_type": sample.get("question_type"),
        "question_subtype": sample.get("question_subtype"), "question_name": sample.get("question_name"),
        "initial_pred": pred, "pred_answer": pred, "gt_answer": gt, "correct": int(pred == gt),
        "raw_response": raw, "thought": (thought or "").strip(), "error": error or "",
        "input_tokens": int(input_tokens or 0), "output_tokens": int(output_tokens or 0),
    }


def extractor_model(config: Dict[str, Any]) -> str:
    return config["model"].get("fallback_extractor_model") or DEFAULT_EXTRACTOR


def make_extractor(model: str, config: Dict[str, Any], api_keys: Optional[Dict[str, str]] = None,
                   attempts: int = 3) -> Optional[Callable[[str], str]]:
    """raw model output -> answer letter, asking ``model`` (a Gemini or an OpenAI model);
    None, with a message, if its API key or package is missing."""
    provider, env = ("gemini", "GEMINI_API_KEY") if model.startswith("gemini") else ("openai", "OPENAI_API_KEY")
    key = (api_keys or {}).get(provider) or os.getenv(env)
    if not key:
        print(f"{env} is not set: {model} cannot read the answers that the rule-based parser could not")
        return None
    options = config["prompts"]["options"]
    system = config["prompts"]["extractor_system_prompt"].strip()
    try:
        if provider == "gemini":
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=key)

            def ask(message: str) -> str:
                response = client.models.generate_content(
                    model=model, contents=message,
                    config=types.GenerateContentConfig(system_instruction=system, temperature=0.0))
                return response.text or ""
        else:
            from openai import OpenAI

            client = OpenAI(api_key=key)

            def ask(message: str) -> str:
                response = client.chat.completions.create(
                    model=model, messages=[{"role": "system", "content": system}, {"role": "user", "content": message}])
                return response.choices[0].message.content or ""
    except ImportError as exc:
        print(f"{exc}: pip install {'google-genai' if provider == 'gemini' else 'openai'} to use {model}")
        return None

    def extract(raw: str) -> str:
        message = (f"Model Output Text:\n{raw}\n\n"
                   f"Please extract the single letter answer ({', '.join(options)}) from the text above.")
        for attempt in range(attempts):
            try:
                return parse_letter(ask(message), options)
            except Exception:  # network errors, rate limits
                if attempt == attempts - 1:
                    raise
                time.sleep(2 * (attempt + 1))
        return "Invalid"

    return extract


def extract_unparsed(records: List[Dict[str, Any]], config: Dict[str, Any], cache_path: Path,
                     api_keys: Optional[Dict[str, str]] = None, workers: int = 4) -> None:
    """Second stage of the answer extraction: ``fallback_extractor_model`` reads the answers the
    rule-based parser could not. Its answers are kept in ``cache_path``, so a rerun only asks for
    new ones; without its API key those answers stay Invalid (wrong)."""
    todo = [r for r in records if r["initial_pred"] == "Invalid" and r["raw_response"] and not r["error"]]
    if not todo:
        return
    model = extractor_model(config)
    cache: Dict[Any, str] = {}
    if cache_path.is_file():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                if item.get("model") == model:
                    cache[(item["sample_key"], item["raw_response"])] = item["pred_answer"]
    need = [r for r in todo if (r["sample_key"], r["raw_response"]) not in cache]
    extract = make_extractor(model, config, api_keys) if need else None
    if extract:
        print(f"Asking {model} for {len(need)} answer(s) the rule-based parser could not read", flush=True)

        def run(record):
            try:
                return record, extract(record["raw_response"])
            except Exception as exc:
                print(f"{record['sample_key']}: {model} failed ({exc})", flush=True)
                return record, None

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(workers) as pool, cache_path.open("a", encoding="utf-8") as stream:
            for record, letter in pool.map(run, need):
                if letter is not None:
                    cache[(record["sample_key"], record["raw_response"])] = letter
                    stream.write(json.dumps({"sample_key": record["sample_key"], "model": model, "pred_answer": letter,
                                             "raw_response": record["raw_response"]}, ensure_ascii=False) + "\n")
    for record in todo:
        letter = cache.get((record["sample_key"], record["raw_response"]))
        if letter:
            record["pred_answer"], record["correct"] = letter, int(letter == record["gt_answer"])
    unread = sum(1 for r in todo if (r["sample_key"], r["raw_response"]) not in cache)
    if unread:
        print(f"WARNING: {unread} answer(s) were not read by {model} and count as wrong; "
              "run the same command again to retry")


def save_results(records: List[Dict[str, Any]], results_dir: Path, config: Dict[str, Any]) -> Dict[str, Any]:
    """Write all_predictions.csv and final_metrics.json (overall and per-task accuracy)."""
    import pandas as pd

    results_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df["full_task_key"] = (df["question_type"].fillna("") + " - " + df["question_subtype"].fillna("")
                           + " - " + df["question_name"].fillna(""))
    df.to_csv(results_dir / "all_predictions.csv", index=False)
    metrics = {
        "model_name": config["model"]["name"],
        "overall_accuracy": float(df["correct"].mean()),
        "accuracy_per_question_type": df.groupby("question_type")["correct"].mean().to_dict(),
        "accuracy_per_question_subtype": df.groupby("question_subtype")["correct"].mean().to_dict(),
        "accuracy_per_full_task_combination": df.groupby("full_task_key")["correct"].mean().to_dict(),
        "distribution_per_question_type": df["question_type"].value_counts().to_dict(),
        "distribution_per_question_subtype": df["question_subtype"].value_counts().to_dict(),
        "distribution_per_full_task_combination": df["full_task_key"].value_counts().to_dict(),
        "total_count": len(df),
        "correct_count": int(df["correct"].sum()),
        "failed_count": int((df["error"] != "").sum()),
        "extracted_count": int(((df["initial_pred"] == "Invalid") & (df["pred_answer"] != "Invalid")).sum()),
        "invalid_count": int((df["pred_answer"] == "Invalid").sum()),
        "fallback_extractor_model": extractor_model(config),
        "total_input_tokens": int(df["input_tokens"].sum()),
        "total_output_tokens": int(df["output_tokens"].sum()),
        "inference_settings": config.get("inference") or config.get("batch", {}),
    }
    with (results_dir / "final_metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(metrics, stream, indent=2, ensure_ascii=False)
    print(f"Evaluated {len(df)} samples; accuracy: {metrics['overall_accuracy']:.2%}; results in {results_dir}")
    return metrics

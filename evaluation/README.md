# CVBench evaluation

All evaluators use the prompts in `configs/prompts.yaml`, resize every image to
796 × 448 and write `results/<run_name>/all_predictions.csv` and `final_metrics.json`.
Run the commands from the repository root after preparing `data/` (see the main README).

Answers are read in two stages: a rule-based parser, then `fallback_extractor_model`
(Gemini-2.5-Flash-Lite) for the answers it cannot read. The second stage needs
`GEMINI_API_KEY` only when such answers exist; without it they count as wrong.

## Open models with vLLM

```bash
pip install -r evaluation/requirements-vllm.txt
python evaluation/run_vllm.py -c qwen25_vl_7b --check            # all images present? (no GPU)
python evaluation/run_vllm.py -c qwen25_vl_7b                    # every GPU, one model copy each
python evaluation/run_vllm.py -c qwen25_vl_3b --gpus 0,1 --tp 1  # chosen GPUs
```

| Option | Meaning |
|---|---|
| `-c NAME` | Config in `configs/` (see the table of models below) or a path. |
| `--eval_type all\|spatial\|temporal` | Which questions to run. |
| `--limit N` | Only the first N questions (quick test). |
| `--gpus 0,1` / `--tp N` | GPUs to use and GPUs per model copy. |
| `--chunk_images N` | Images per chunk; the default follows the free memory (at most 512). |

Each image is preceded by its label (`view1`, or `Frame 3, view1` for clips, with frames
numbered from 1 as in the questions); clips are sampled to `max_frames` (8) evenly spaced
frames. An interrupted run resumes when the same command is run again. To evaluate another
model, copy `configs/qwen25_vl_7b.yaml` and change `model.name` and `output.run_name`.

| Config | Model | Run with | Notes |
|---|---|---|---|
| `qwen25_vl_3b`, `qwen25_vl_7b` | Qwen2.5-VL | `run_vllm.py` | |
| `qwen35_9b`, `qwen35_27b`, `qwen35_35b_a3b` | Qwen3.5 | `run_vllm.py` | thinking off |
| `qwen36_27b`, `qwen36_35b_a3b` | Qwen3.6 | `run_vllm.py` | thinking off |
| `qwen38_27b`, `qwen38_flash_next` | Qwen3.8 | `run_vllm.py` | thinking off; Flash-Next needs four 80 GB GPUs |
| `qwen4_35b_a3b` | Qwen4 | `run_vllm.py` | thinking off; vLLM 0.36 or newer |
| `llava_ov2_8b` | LLaVA-OneVision-2 | `run_vllm.py` | |
| `llava_ov25_4b`, `llava_ov25_9b` | LLaVA-OneVision-2.5 | `run_hf.py` | Transformers 5.17 |
| `molmo2_8b`, `molmo3_8b` | Molmo2, Molmo3 | `run_hf.py` | Transformers 5.26 or newer |

The newer configs set a few optional keys: `model.revision` (the model repository is pinned
to the revision the results were made with), `model.trust_remote_code` (models that bring
their own code), `inference.chat_template_kwargs`
(`enable_thinking: false`: all models answer directly, without a thinking phase),
`inference.vllm_kwargs` (more arguments of `vllm.LLM`), and for Molmo `system_in_user`,
`images_first` and `processor_kwargs`: its chat template has no system role and takes all
images before the text, so the text names them (`Image 5: Frame 2, view1`), and Molmo3 reads
the images of a clip question (up to 32) with one crop each to fit its 16k-token context.

If the first run fails with `nvcc fatal: Unknown option` or a Ninja build error, put a
CUDA toolkit 12.8 or newer first on `PATH` (vLLM compiles some kernels on first use).

## Open models with Transformers

For models vLLM does not support, or if vLLM does not run on your machine (for example
tensor-parallel errors), use Hugging Face Transformers instead. It is slower (one question
at a time, the model spread over the given GPUs) and takes the same configs; results go to
`results/<run_name>_hf/`.

```bash
pip install -r evaluation/requirements-hf.txt
python evaluation/run_hf.py -c qwen25_vl_7b --gpus 0,1
```

## Gemini and OpenAI with the Batch APIs

Both work the same way and send the same requests: every image of the question (every
frame of the four clips for temporal questions), then the question.

```bash
pip install -r evaluation/requirements-gemini.txt
export GEMINI_API_KEY=...
python evaluation/gemini/submit_batch.py -c gemini_25_flash    # upload and start the batch jobs
python evaluation/gemini/process_batch.py -c gemini_25_flash   # wait, download and score

pip install -r evaluation/requirements-openai.txt
export OPENAI_API_KEY=...
python evaluation/openai_batch/submit_batch.py -c gpt_5
python evaluation/openai_batch/process_batch.py -c gpt_5
```

| `submit_batch.py` option | Meaning |
|---|---|
| `--dry_run --limit 5` | Write the requests of 5 questions to `logs/<run_name>/` without sending them. |
| `--retry_failed` | Send the requests that failed again (after `process_batch.py`), then run `process_batch.py` again. |
| `--force` | Start a new run under the same `run_name` (the earlier one is discarded). |

Failed requests count as wrong until they are sent again. `process_batch.py --no_wait`
checks the jobs once. `gemini/calculate_cost.py -c gemini_25_flash` reports the token
usage and estimated cost of a Gemini run.

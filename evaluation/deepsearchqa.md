# DeepSearchQA · 100 questions

Web Baseline and both Search as Code (SAC) runs used **DeepSeek-V4.1-Flash-1214** with `reasoning_effort` set to `high`. All three runs answered the same 37 single-answer and 63 set-answer questions.

The judge used the same model (`deepseek-flash`) with thinking disabled, temperature 0 and the same prompt across all runs.

| Metric | Web Baseline | SAC `759bfd9` | SAC `887b438` |
| --- | ---: | ---: | ---: |
| F1 | 88.99% | 92.60% | **93.58%** |
| Precision | 88.15% | 92.55% | 93.23% |
| Recall | 91.26% | 93.58% | 94.83% |
| Fully correct | 75% | 84% | 84% |
| Cached input tokens / question | 1,111,615 | 498,424 | 554,486 |
| Uncached input tokens / question | 56,453 | 29,128 | 27,296 |
| Output tokens / question | 9,921 | 9,567 | 9,104 |
| Total tokens / question | 1,177,989 | 537,119 | 590,885 |
| Cumulative time | 234.3 min | 197.3 min | 193.5 min |
| Median time per question | 80.1 s | 95.5 s | 71.7 s |

F1 rose by **0.97 percentage points** from the previous SAC run, calculated before rounding. Set-answer F1 rose from 94.61% to 96.15%. Single-answer F1 held at 89.19%. Both runs answered 84 questions fully correctly.

## Run conditions

All runs use `scoring/flash_001`. Token counts, costs and times cover only the final 100 answers per run and exclude judging and discarded attempts.

- Web Baseline used run ID `web_baseline_100_001`.
- SAC `759bfd9` (`sac_100_001_merged`) kept 96 answers from a 60-step run and retried cases 68, 89, 92 and 96 with a 1,000-step limit.
- SAC `887b438` (`sac_100_002`) allowed 1,000 steps per question. Case 59 restarted after an interruption. Case 75 succeeded on retry after an API timeout.

The latest run added PDF extraction and changed the step budget, so this comparison cannot isolate the effect of PDF support.

## Cost estimates

The batch recorded model cost estimates of $1.32 for `759bfd9` and $1.12 for `887b438`, excluding search and fetch charges.

The original comparison used [DeepSeek’s off-peak rates](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) and ¥5 per 1,000 successful Search (text) or Fetch API requests. Those historical estimates are separate from the batch estimates above.

| Estimated cost | Web Baseline | SAC `759bfd9` |
| --- | ---: | ---: |
| Model | ¥11.84 | ¥7.74 |
| Search and fetch | ¥18.69 | ¥13.31 |
| Total | ¥30.53 | ¥21.05 |

## Run the benchmark

Follow the [setup instructions](../README.md#quick-start) to configure the model and API keys. To use the model from the runs above, set `LLM_MODEL=deepseek/deepseek-flash` in `.env`.

Run these commands from the banso-psa repository root. Adjust `eval_dir` to point to your banso-dsh checkout.

The batch reads the answer hash from `source.json` and sends only the question to each fresh agent. Answering and judging incur API charges.

```bash
eval_dir=../dsh/banso-dsh/evaluation
run="$PWD/runs/deepsearchqa/sac_100_003"

uv run --extra search python -m evaluation.batch \
  --input "$eval_dir/data/deepsearchqa/derived/cases_100.jsonl" \
  --output "$run" \
  --max-steps 1000
```

Add `--resume` to continue an interrupted batch with the same inputs, model and step limit. Recorded failures are kept.

Each row in `results.jsonl` contains `id`, `answer_type`, `status`, `raw_answer`, `session_id` and `error`, plus per-run `steps`, `prompt_tokens`, `completion_tokens`, `cached_tokens`, `cost_usd` and `duration_s`. Find each trace at `traces/<session_id>/events.jsonl`.

After the batch finishes, run the existing judge and scorer from the same shell.

```bash
(
  cd "$eval_dir" &&
  uv run python -m banso_eval.deepsearchqa.judge --run "$run" --output flash_001 &&
  uv run python -m banso_eval.deepsearchqa.score --run "$run" --judge flash_001
)
```

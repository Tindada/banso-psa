# DeepSearchQA · 100 questions

We used the [banso-dsh evaluation tools](https://github.com/Tindada/banso-dsh/tree/dev/evaluation) to prepare the 100-question subset, run Web Baseline, and score all four runs. We ran the three Banso PSA versions with [evaluation/batch.py](batch.py).

All four runs used **DeepSeek-V4.1-Flash-1214** with `reasoning_effort` set to `high`. The shared set contained 37 single-answer and 63 set-answer questions.

The judge used the same model (`deepseek-flash`) with thinking disabled, temperature 0 and the same prompt across all runs.

## Full 100-question runs

| Metric | Web Baseline | Banso PSA `759bfd9` | Banso PSA `887b438` | Banso PSA `d3d36a9` |
| --- | ---: | ---: | ---: | ---: |
| F1 | 88.99% | 92.60% | **93.58%** | 92.73% |
| Precision | 88.15% | 92.55% | 93.23% | 92.10% |
| Recall | 91.26% | 93.58% | 94.83% | 94.30% |
| Fully correct | 75% | 84% | 84% | 82% |
| Cached input tokens / question | 1,111,615 | 498,424 | 554,486 | 452,915 |
| Uncached input tokens / question | 56,453 | 29,128 | 27,296 | 25,839 |
| Output tokens / question | 9,921 | 9,567 | 9,104 | 8,897 |
| Total tokens / question | 1,177,989 | 537,119 | 590,885 | 487,651 |
| Cumulative time | 234.3 min | 197.3 min | 193.5 min | 191.4 min |
| Median time per question | 80.1 s | 95.5 s | 71.7 s | 86.5 s |

Compared with `887b438`, `d3d36a9` used 17.5% fewer tokens per question and scored 0.84 percentage points lower on F1, calculated before rounding. Single-answer F1 held at 89.19%. Set-answer F1 fell from 96.15% to 94.81%.

## Run conditions

All runs use `scoring/flash_001`. Token counts, costs and times cover the final 100 answers of each full run. They exclude judging, discarded attempts and the additional subset runs.

- Web Baseline used run ID `web_baseline_100_001`.
- Banso PSA `759bfd9` (`sac_100_001_merged`) kept 96 answers from a 60-step run and retried cases 68, 89, 92 and 96 with a 1,000-step limit.
- Banso PSA `887b438` (`sac_100_002`) allowed 1,000 steps per question. Case 59 restarted after an interruption. Case 75 succeeded on retry after an API timeout.
- Banso PSA `d3d36a9` (`sac_100_003`) allowed 1,000 steps per question. All 100 answers completed without a case retry.

The changes in `887b438` included PDF extraction and a higher step limit. The changes in `d3d36a9` included revised prompt guidance, selected `html` and `urllib.parse` functions, and a higher Monty suspension limit. Each comparison covers several changes.

## Repeated evaluation

For `d3d36a9`, we combined the full run with four additional runs each of the [12-question prompt subset](deepsearchqa_prompt_12.json) and the [20-question rerun subset](deepsearchqa_rerun_20.json). The two subsets are disjoint. Only the `current` configuration from the prompt study contributes to this estimate. All runs used the same model, reasoning effort, 1,000-step limit and judge settings.

| Metric | Full run | Repeated estimate |
| --- | ---: | ---: |
| F1 | 92.73% | 93.36% |
| Precision | 92.10% | 92.86% |
| Recall | 94.30% | 94.67% |
| Fully correct | 82.00% | 84.40% |

We averaged each repeated question’s five scores and kept the original scores for the remaining 68 questions, giving all 100 questions equal weight. The estimate covers 228 attempts, including one empty answer scored as zero.

Repeating only selected questions may make the estimate optimistic.

## Cost estimates

We applied [DeepSeek Flash off-peak rates](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) to all four full runs regardless of execution time. Per million tokens, cached input costs ¥0.02, uncached input ¥1 and output ¥4. [Search](https://api-docs.deepseek.com/zh-cn/guides/search/) and [Fetch](https://api-docs.deepseek.com/zh-cn/guides/fetch/) each cost ¥5 per 1,000 successful API requests that return results or page content.

| Cost per 100 questions | Web Baseline | Banso PSA `759bfd9` | Banso PSA `887b438` | Banso PSA `d3d36a9` |
| --- | ---: | ---: | ---: | ---: |
| Model | ¥11.837 | ¥7.737 | ¥7.480 | ¥7.049 |
| Search | ¥16.170 | ¥10.165 | ¥8.790 | ¥8.865 |
| Fetch | ¥2.520 | ¥3.145 | ¥3.920 | ¥2.530 |
| **Total** | **¥30.53** | **¥21.05** | **¥20.19** | **¥18.44** |

Totals use unrounded costs. Web Baseline logs search results by batch, so we counted every query in each nonempty batch. This may overestimate its search cost when individual queries returned no results.

## Run the benchmark

Follow the [setup instructions](../README.md#quick-start) to configure the model and API keys. To use the model from the runs above, set `LLM_MODEL=deepseek/deepseek-flash` and `LLM_REASONING_EFFORT=high` in `.env`.

Use the [`dev` branch of banso-dsh](https://github.com/Tindada/banso-dsh/tree/dev) and set `DEEPSEEK_API_KEY` in its `evaluation/.env` for the judge.

Run the commands from the `banso-psa` repository root. The example assumes both repositories share a parent directory. If you cloned `banso-dsh` elsewhere, adjust `eval_dir` accordingly.

The batch reads the answer hash from `source.json` and sends only the question to each fresh agent. Answering and judging incur API charges.

```bash
eval_dir=../banso-dsh/evaluation
run="$PWD/runs/deepsearchqa/sac_100_004"

(
  cd "$eval_dir" &&
  uv run python scripts/prepare_deepsearchqa.py \
    --selection scripts/deepsearchqa_100.json \
    --output data/deepsearchqa/derived/cases_100.jsonl
)

uv run --extra search python -m evaluation.batch \
  --input "$eval_dir/data/deepsearchqa/derived/cases_100.jsonl" \
  --output "$run" \
  --max-steps 1000 \
  --concurrency 8
```

`--concurrency 8` runs up to eight questions at once. Omit it for serial execution. Use one batch process per output directory.

To resume, add `--resume` with the same inputs, model, step limit and concurrency. The batch skips saved results, including failures, and restarts unfinished questions.

The summary shows elapsed time for this invocation and cumulative time across all saved results.

Each row in `results.jsonl` contains `id`, `answer_type`, `status`, `raw_answer`, `session_id` and `error`, plus per-run `steps`, `prompt_tokens`, `completion_tokens`, `cached_tokens`, `cost_usd` and `duration_s`. Find each trace at `traces/<session_id>/events.jsonl`.

After the batch finishes, run the existing judge and scorer from the same shell.

```bash
(
  cd "$eval_dir" &&
  uv run python -m banso_eval.deepsearchqa.judge --run "$run" --output flash_001 &&
  uv run python -m banso_eval.deepsearchqa.score --run "$run" --judge flash_001
)
```

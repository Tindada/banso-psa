# DeepSearchQA · 100 questions

DeepSeek-V4.1-Flash-1214 answered 37 single-answer and 63 set-answer questions. `deepseek-flash` judged both runs.

| Metric | Web Baseline | SAC `759bfd9` (uncapped¹) |
| --- | ---: | ---: |
| F1 | 88.99% | 92.60% (+3.61 pp) |
| Precision | 88.15% | 92.55% |
| Recall | 91.26% | 93.58% |
| Fully correct | 75% | 84% (+9.00 pp) |
| Cached input / question | 1,111,615 | 498,424 (-55.16%) |
| Uncached input / question | 56,453 | 29,128 (-48.40%) |
| Output / question | 9,921 | 9,567 |
| Total tokens / question | 1,177,989 | 537,119 (-54.40%) |
| Model cost | ¥11.84 | ¥7.74 |
| Search and fetch cost | ¥18.69 | ¥13.31 |
| Estimated total cost | ¥30.53 | ¥21.05 |
| Cumulative time | 234.3 min | 197.3 min |
| Median time per question | 80.1 s | 95.5 s |

¹ SAC includes 96 original answers (60-step limit) and four retries (cases 68, 89, 92, 96, with a 1,000-step safety limit). Token counts, costs and time exclude the four failed attempts and judging.

Cost estimates use [DeepSeek’s official rates](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/) for off-peak model usage and ¥5 per 1,000 successful Search (text) or Fetch API requests.

Both runs (`web_baseline_100_001` and `sac_100_001_merged`) use `scoring/flash_001`.

## Run the benchmark

Run these commands from the browser-agent repository root. Adjust `eval_dir` to point to your banso-dsh checkout.

The batch reads the answer hash from `source.json` and sends only the question to each fresh agent. Answering and judging incur API charges.

```bash
eval_dir=../dsh/banso-dsh/evaluation
run="$PWD/runs/deepsearchqa/sac_10_001"
uv run --extra search python -m evaluation.batch \
  --input "$eval_dir/data/deepsearchqa/derived/cases_10.jsonl" --output "$run"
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

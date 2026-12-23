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

# NRP teacher trial: results and recommendation

Status 2026-10-23 07:15 UTC: 9 of 10 full runs complete; kimi at 136/200 (still running, about a day left; its row is partial and will be updated).

One reasoning trace per prompt from every chat model on NRP's free LLM service (`ellm.nrp-nautilus.io`), on the
pilots' 200 prompts (100 DeepScaleR + 100 Sim2Reason, prompts sha `7d884df6…`), graded by the pilots' unchanged
`grade.py` (sha `e0970dbc…`), so the rows line up with the gpt-oss-120b and DeepSeek V4.1 Flash pilots of 2026-10-07.
Each model ran with its HF-recommended sampling and its strongest reasoning setting (server default max/xhigh; gpt-oss
`reasoning_effort: high`). Workers and max_tokens follow NRP fair use: per-user concurrency cap, and all in-flight
requests within 35% of the served context (`models/<model>/manifest.json`). Raw responses with timing and every failed
attempt: `models/<model>/responses/`; graded traces: `models/<model>/traces.jsonl`. Results stay on this machine
(nothing was uploaded anywhere; only the prompts were sent to NRP).

## Recommendation

**No NRP model can supply about 10k traces per domain for five domains by early December within fair use.** Measured
throughput is 8–30 traces per hour per model, so 10k traces take 2–7 weeks for one domain. The binding limits:

- **The gateway closes every request at 20 minutes.** A trace can be at most about 1,200 s × decode speed long. GLM-5.3
  (37 tok/s) lost 65 of 200 traces to the cut, including 20 DeepScaleR; Qwen3.8-Flash-Next (32 tok/s) 62; Kimi (17 tok/s)
  about half of its Sim2Reason traces so far. A cut trace has no final answer and is useless for SFT.
- **Concurrency:** 2 per user for kimi, glm-5 and deepseek-v4-flash; the 35%-of-context rule allows only 1 request at a
  time for the 131k-context models (kimi, gpt-oss) and for minimax-m2 and gemma at their max_tokens.
- **NRP-wide stream resets** every 20–60 minutes drop every in-flight request; retries cost up to 5.7 h of generation per
  model in this trial.

Kimi/GLM-class candidates (all free; "days per 10k" at the measured rate, one model):

| model | DeepScaleR | Sim2Reason | cut at 20 min | traces/h | days per 10k | verdict |
|---|---|---|---|---|---|---|
| GLM-5.3 (glm-5) | 65 | 25 | 65/200 | 11.6 | 36 | not viable at max effort: too slow per request, a third of traces cut |
| Kimi-K2.7-Code (kimi) | 72 | 5/36 so far | 26/136 so far (19 of 36 Sim2Reason) | 8.2 | 51 | not viable: 17 tok/s, 1 request at a time; a code-tuned variant |
| DeepSeek-V4-Flash (deepseek-v4-flash) | 71 | **40** | 0 | 23.7 | 18 | best quality and no cuts, but DeepSeek lineage like the R1 first teacher; experimental vision checkpoint; capped at 2 concurrent |
| MiniMax-M2.7 (minimax-m2) | **76** | 22 | 3/200 | 13.4 | 31 | the only viable non-DeepSeek large model; 1 worker (2 only with max_tokens ≈ 32k, which would truncate 9% of DeepScaleR and 35% of Sim2Reason traces) |
| Qwen3.8-Flash-Next (qwen3) | 76 | 22 | 62/200 | 11.8 | 35 | not viable at default xhigh effort: most Sim2Reason traces cut |

1. **If the second teacher must be a free Kimi/GLM-class model, use MiniMax-M2.7.** It is the only one that runs on NRP
   without heavy truncation and is not DeepSeek lineage (DeepScaleR 76/100, tied with Qwen3.8-Flash-Next for the best
   large-model score; Sim2Reason 22/100). At about 13 traces/h, math alone (10k) takes about a month; all five domains do not fit before early December.
   DeepSeek-V4-Flash is the stronger model on the physics subset but adds little teacher diversity next to R1.
2. **For Kimi/GLM-class at 50k traces, ask NRP for a higher-volume session.** The fair-use page says SDSC/Internet2
   affiliates get twice the limits and can arrange higher-volume sessions (Nautilus Support, AI/ML channel). Without it,
   GLM-5.3 and Kimi are not usable at this scale on NRP.
3. **Otherwise use a paid API for volume.** The pilots cost $0.48 (gpt-oss, OpenRouter) and $2.29 (DeepSeek V4.1 Flash,
   DeepSeek API) per 200 traces, about $24 and $115 per 10k mixed math/physics traces, and finished in minutes. GLM/Kimi
   API prices were not checked.
4. **Next step, if useful:** `openr1-sample/prompts.jsonl` holds 100 OpenR1-Math-220k `default` problems (revision
   e4e141ec, verifiable answer, at least one math-verified R1 trace) ready to run on the chosen teacher with the same
   harness, so the comparison is on the study's own math pool rather than DeepScaleR/Sim2Reason.

Other models, for completeness: **Qwen3.8-27B** (qwen3-small) has the best Sim2Reason score after DeepSeek-V4-Flash
(DeepScaleR 74, Sim2Reason 34, 97 tok/s with speculative decoding, 20 traces/h, long traces of 25k tokens on average)
but is Qwen family, like the Qwen3.5-4B student. **Gemma-4-31B** has the best DeepScaleR score (78/100), no
truncation and short traces (7.7k tokens on average: cheap SFT examples), and is Gemma family, like the Gemma 4
26B-A4B student. **gpt-oss-120b** on NRP is the fastest per request (139 tok/s) but its 131k context limits max_tokens
to 43k (DeepScaleR 71 vs 76 on OpenRouter with 118k). gemma-small (12B; NRP serves it with thinking off, and thinking
on returns an empty message) and gemma-small-e4b (16k context; 64 of 200 truncated) are not teacher candidates.

Caveats: one sample per prompt, so a 100-prompt subset accuracy has a 95% interval of about ±9 points. Decode speeds,
and therefore 20-minute cuts, depend on NRP load. Lower reasoning effort (GLM-5.3 `high`/`low`, Qwen3.8 `medium`)
might avoid the cut and was not tested. Sim2Reason includes 33 synthetic_test and 2 IPhO rows: fine for comparison,
not for training.

## Results

Truncated = finish_reason `length` (max_tokens) + gateway cuts at 1,200 s (partial text kept, not retried). Tokens per
sample include an estimate for cut traces (stream chunks / the model's chunks-per-token ratio). Reasoning tokens marked
"est" are estimated from the character share when the server does not report them (gemma, kimi; NRP gpt-oss reports
0). traces/h = completed traces per hour while the model had a request in flight, at the listed workers.

<!-- table:start -->
Generated 2026-10-23 07:13 UTC by aggregate.py.

### Full runs (200 prompts: 100 DeepScaleR + 100 Sim2Reason) and the 2026-10-07 pilots

| model | served weights | DeepScaleR | Sim2Reason | extraction failures (DS / S2R) | truncated: max_tokens + 20-min cut | latency median / p90 (s) | tokens per sample: mean / median / p90 | reasoning tokens mean | decode tok/s | workers × max_tokens | traces/h | retries (generation lost) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| glm-5 | GLM-5.3-NVFP4 | 65/100 | 25/100 | 20 / 51 | 0 + 65 | 510 / 1,201 | 18,351 / 7,884 / 48,240 | 17,956 est | 37 | 2 × 131,072 | 11.6 | 19 (3.1 h) |
| kimi | Kimi-K2.7-Code | 72/100 | 5/36 | 7 / 27 | 0 + 26 | 201 / 1,201 | 7,155 / 3,407 / 19,668 | 6,915 est | 17 | 1 × 43,008 | 8.2 | 19 (2.0 h) |
| deepseek-v4-flash | DeepSeek-V4-Flash-Vision-Exp | 71/100 | 40/100 | 0 / 19 | 0 + 0 | 219 / 692 | 22,470 / 16,574 / 53,635 | 22,267 | 80 | 2 × 131,072 | 23.7 | 11 (0.9 h) |
| minimax-m2 | MiniMax-M2.7 | 76/100 | 22/100 | 2 / 11 | 4 + 3 | 135 / 709 | 18,200 / 9,498 / 46,033 | 17,792 est | 78 | 1 × 67,584 | 13.4 | 6 (0.8 h) |
| qwen3 | Qwen3.8-Flash-Next-FP8 | 76/100 | 22/100 | 2 / 63 | 0 + 62 | 498 / 1,201 | 14,255 / 10,079 / 34,774 | 13,967 est | 32 | 2 × 131,072 | 11.8 | 27 (5.7 h) |
| qwen3-small | Qwen3.8-27B | 74/100 | 34/100 | 1 / 18 | 0 + 11 | 143 / 814 | 25,274 / 12,094 / 63,309 | 24,813 est | 97 | 2 × 131,072 | 20.1 | 16 (2.8 h) |
| gpt-oss | gpt-oss-120b | 71/100 | 20/100 | 3 / 14 | 9 + 0 | 59 / 336 | 13,763 / 7,380 / 36,311 | 13,269 est | 139 | 1 × 43,008 | 29.5 | 3 (0.1 h) |
| gemma | gemma-4-31B-it-qat-w4a16-ct | 78/100 | 31/100 | 0 / 3 | 0 + 0 | 138 / 250 | 7,652 / 8,044 / 12,928 | 6,685 est | 60 | 1 × 87,040 | 22.6 | 2 (0.1 h) |
| gemma-small | gemma-4-12B-it-qat-w4a16-ct | 65/100 | 28/100 | 1 / 5 | 0 + 5 | 22 / 62 | 3,416 / 1,292 / 3,850 | 0 est | 68 | 1 × 87,040 | 54.7 | 1 (0.2 h) |
| gemma-small-e4b | gemma-4-E4B-it | 29/100 | 7/100 | 63 / 67 | 64 + 0 | 70 / 87 | 3,738 / 4,172 / 5,120 | 0 | 60 | 1 × 5,120 | 57.3 | 0 |
| gpt-oss-120b @OpenRouter (pilot) | gpt-oss-120b | 76/100 | 26/100 | 1 / 11 | 0 + 0 | 195 / 788 | 14,099 / 7,516 / 35,311 | 11,153 | 42 | – × 117,964 | – | 0 |
| DeepSeek-V4.1-Flash @DeepSeek API (pilot) | deepseek-flash | 70/100 | 42/100 | 1 / 11 | 1 + 0 | 31 / 208 | 19,059 / 6,854 / 51,475 | 18,833 | 243 | – × 262,144 | – | 0 |

### Duplicate aliases (5-prompt smoke only; same served weights as a model above)

| model | served weights | DeepScaleR | Sim2Reason | extraction failures (DS / S2R) | truncated: max_tokens + 20-min cut | latency median / p90 (s) | tokens per sample: mean / median / p90 | reasoning tokens mean | decode tok/s | workers × max_tokens | traces/h | retries (generation lost) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma-vl | gemma-4-31B-it-qat-w4a16-ct | 1/3 | 1/2 | 0 / 0 | 0 + 0 | 191 / 589 | 7,160 / 4,874 / 12,665 | 5,945 est | 26 | 1 × 87,040 | 11.3 | 0 |
| gemma4-12b | gemma-4-12B-it-qat-w4a16-ct | 2/3 | 1/2 | 0 / 0 | 0 + 0 | 26 / 51 | 1,587 / 1,220 / 2,437 | 0 est | 49 | 1 × 87,040 | 109.8 | 0 |
| gemma4-small | gemma-4-12B-it-qat-w4a16-ct | 2/3 | 1/2 | 0 / 0 | 0 + 0 | 37 / 55 | 1,638 / 1,629 / 2,438 | 0 est | 45 | 1 × 87,040 | 94.9 | 0 |
| qwen3-vl | Qwen3.8-Flash-Next-FP8 | 3/3 | 1/2 | 0 / 1 | 0 + 1 | 236 / 1,156 | 15,944 / 9,961 / 32,248 | 15,502 est | 29 | 2 × 131,072 | 7.9 | 0 |
<!-- table:end -->

## Serving details found during the run

- Duplicate aliases: gemma4-small and gemma4-12b = gemma-small (gemma-4-12B-it-qat-w4a16-ct); qwen3-vl = qwen3
  (Qwen3.8-Flash-Next-FP8); gemma-vl = gemma (gemma-4-31B-it-qat-w4a16-ct). Smoke only.
- Served contexts (probe): 1,000,000 (qwen3, qwen3-small), 1,048,576 (glm-5, deepseek-v4-flash), 262,144 (gemma
  family), 204,800 (minimax-m2), 131,072 (kimi, gpt-oss), 16,384 (gemma-small-e4b).
- Disk filled briefly on this VM around 2026-10-23 03:34 (another job) and stopped the status heartbeat of the kimi
  and qwen3 runs; no response was lost. run.py's heartbeat now survives write errors.
- Full log of changes and findings: STATUS.md.

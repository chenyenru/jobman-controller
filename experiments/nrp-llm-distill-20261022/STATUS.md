# NRP teacher trial (2026-10-22)

Goal: 1 trace per prompt from every chat model on NRP's managed LLM service, on the 200 pilot prompts
(100 DeepScaleR + 100 Sim2Reason, sha 7d884df6…), graded by the pilots' unchanged `grade.py` (sha e0970dbc…).
Per sample: latency, TTFT, prompt/completion/reasoning tokens, finish reason, extracted answer, correctness,
and every failed attempt.

## State (2026-10-23 07:20 UTC)

- **Results and recommendation: comparison.md.** 9 of 10 full runs complete; kimi at 136/200, still running
  (unit `nrp-distill-kimi`, restarted 06:46 after a completed trace to pick up the heartbeat fix; about a day left).
  When it finishes: `./grade_all.sh`, then update kimi's row and the status line in comparison.md.
- Duplicate aliases (smoke only; served `model` field): gemma4-small and gemma4-12b = gemma-small
  (google/gemma-4-12B-it-qat-w4a16-ct); qwen3-vl = qwen3 (Qwen/Qwen3.8-Flash-Next-FP8); gemma-vl = gemma
  (google/gemma-4-31B-it-qat-w4a16-ct). gemma-small-e4b = google/gemma-4-E4B-it, served with a 16,384-token context.

## Findings during the run

- **The NRP gateway closes every request at 1200 s.** glm-5 and qwen3-small streams broke at 1201.3 s on the same
  prompt. A trace is therefore capped at about 1200 s x decode speed (kimi ~18 tok/s: ~21k tokens).
  run.py change (12:22): a stream that breaks after 1190 s is saved as a completed sample with
  finish_reason "gateway_timeout" and its partial text, and is not retried (seeded requests would regenerate the same
  trace). aggregate.py counts it as truncated. Responses written after the change carry `run_py_sha256`; the
  manifests' `code_sha256.run.py` refers to the earlier run.py. All units were restarted at 12:22 (in-flight
  requests were rerun; no saved response was lost).
- gemma-small (12B) and its aliases serve with thinking **off** by default, contrary to the NRP card. With
  `chat_template_kwargs.enable_thinking: true` the server returned an empty message after 932 completion tokens
  (probes/thinking-gemma-small-kw.json), so thinking-on is unusable there; the runs keep the default. gemma (31B)
  thinks by default.
- NRP gpt-oss reports usage reasoning_tokens = 0 alongside a reasoning stream; aggregate.py estimates reasoning
  tokens from the character share in that case (as for gemma/kimi, which report none).
- NRP-wide stream resets hit every model at the same instants (14:18-14:19, and 15:50:31 / 15:53:48 / 15:56:23):
  all in-flight streams broke after minutes, not at 1200 s; run.py retried with backoff and requests completed again
  from 15:56. Each reset discards the in-progress generations.
- 2026-10-23 ~03:34: the VM disk filled briefly (another job; 6 GB free afterwards) and an ENOSPC killed the status
  heartbeat thread of the kimi and qwen3 runs (generation continued; every logged completion has its response file).
  run.py's heartbeat now catches write errors; kimi was restarted right after a completed trace (qwen3 had finished).
- Smoke decode speeds per request: Qwen3.8-27B ~97 tok/s, gpt-oss ~53, gemma-31B ~39, Qwen3.8-Flash-Next 28-42,
  Kimi-K2.7-Code ~18.

## Endpoint and models

- `https://ellm.nrp-nautilus.io/v1`, Bearer token from https://nrp.ai/llmtoken. Fair use: per-user concurrency
  of 2 (kimi, glm-5, deepseek-v4-flash), 8 (minimax-m2, qwen3-small, gemma, gemma-small) or 16 (qwen3, gpt-oss);
  requests using ≥35% of the context are limited to 1 concurrent, and all in-flight requests together must stay
  within 35% of the context; 200k output tokens/min per token and model.
- 14 chat models listed (qwen3-embedding excluded). `models.json` records the HF id/revision, sampling (from each
  HF generation_config) and thinking setting (server default = max/xhigh effort; gpt-oss sends `reasoning_effort: high`
  as in the OpenRouter pilot). Five aliases (`qwen3-vl`, `gemma-vl`, `gemma4-small`, `gemma4-12b`,
  `gemma-small-e4b`) are not in the NRP catalog; their served weights are read from the response `model` field.
- max_tokens = min(131072, context/3); workers = within the per-user cap and the 35% rule:
  1M-context models 2 × 131,072; gemma/gemma-small 1 × 87,040; minimax-m2 1 × 67,584; kimi/gpt-oss 1 × 43,008.
  The pilots allowed 117,964 (gpt-oss) and 262,144 (DeepSeek) tokens, so expect some Sim2Reason truncation on the
  131k-context models (12% of gpt-oss pilot Sim2Reason traces exceeded 40,960 tokens).

## Run

```
# key: one line NRP_API_KEY=<token> in /home/rebecca/.config/nrp-llm/nrp.env (chmod 600); never read by the agent
./launch.sh probe          # pins served context lengths (no generation), rebuilds manifests
./launch.sh smoke [model..]   # 5 prompts (smoke_uids.txt) per model, one user unit nrp-distill-<model> each
./launch.sh full  [model..]   # all 200; smoke responses are reused (same manifest, resumable)
./grade_all.sh                # unchanged grade.py per model dir, then aggregate.py -> comparison.md / comparison.json
```

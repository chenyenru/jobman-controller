# Gemma 4 26B-A4B base: DeepScaleR benchmark suite (asia-northeast1-b)

Requested 2026-10-05: "in asia-northeast1-b, run gemma4 a4b 26b evaluations on deepscaler". The user then chose:
- the DeepScaleR paper benchmarks
- the HF base model
- all idle asia slices
- 6,144 new tokens with 16 samples per problem

- **Jobman experiment:** `gemma4-base-deepscaler-eval-asia-20261005` (COMPLETED 2026-10-07T07:21:39Z; all 391 shards graded).
- **Controller unit:** `gemma4-base-deepscaler-eval-asia-20261005.service` (exited cleanly 2026-10-07T07:21:40Z; inactive).
- **Manifest:** `manifest.json` v2, `manifest_sha256` `6e78c97994e4…` (sha256 of the sort-keys compact JSON without the `manifest_sha256` field; the file's raw-byte sha256 is `ad296246…`). It supersedes v1 (`manifest.v1.json`, `4e7c2196…`). Each dataset's resolved protocol and protocol hash are also written per worker and per shard (`results/<dataset>/protocols/`).
- **W&B:** `yec01764/gemma4-deepscaler-eval`. Workers log one run per slice. The controller logs a summary run, verified `finished` on 2026-10-08 with numbers matching `summary.json`: https://wandb.ai/yec01764/gemma4-deepscaler-eval/runs/gemma4-base-deepscaler-eval-asia-20261005-summary

## Results (final)

Source: `summary.json` (updated 2026-10-07T07:21:25Z). Primary metric: DeepScaleR pass@1 averaged over 16 samples, last `\boxed{}`.
Secondary: first non-empty `\boxed{}` (not DeepScaleR protocol). 0-shot, 6,144 new tokens, thinking off; 0 grading timeouts.

| Dataset | Correct / samples | pass@1 | Secondary pass@1 | Truncated | Extraction failures |
|---|---|---|---|---|---|
| AIME 2024 | 1 / 480 | 0.21% | 0.42% | 330 | 96 |
| AMC 2023 | 61 / 1,328 | 4.59% | 8.06% | 874 | 241 |
| MATH-500 | 1,247 / 8,000 | 15.59% | 26.25% | 5,098 | 1,221 |
| Minerva | 344 / 4,352 | 7.90% | 19.05% | 2,536 | 787 |
| OlympiadBench | 443 / 10,800 | 4.10% | 7.11% | 7,540 | 2,064 |
| **Unweighted mean of 5** | 2,096 / 24,960 | **6.48%** | **12.18%** | 16,378 (65.6%) | 4,409 (17.7%) |

Per-dataset generations and summaries are under `results/<dataset>/`. The low scores are mostly runaway continuations past the
answer (see the 2026-10-05T22:50Z truncation analysis below), not a grading fault.

## Protocol

- **Model:** `google/gemma-4-26B-A4B` at revision `24548b62`, step 0, bf16. The repo is public, so no credential is used.
  - It is converted once on an asia host with `convert.sh`, the same recipe as `eager-central-v1`.
  - Output: `gs://rebecca_asia_northeast1/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-asia-v1/0/items`.
  - The weights are downloaded from huggingface.co. No Cloud Storage copy is made between regions.
- **Data:** agentica-project/rllm @ `0e2e68b9`, `rllm/data/test/math/*.json`, all rows in original order:
  - AIME 2024: 30
  - AMC 2023: 83
  - MATH-500: 500
  - Minerva: 272
  - OlympiadBench: 675
  - Total: 1,560 problems, 24,960 samples.
- **Prompt:**
  - Text: `{problem} Let's think step by step and output the final answer within \boxed{}.` (DeepScaleR `scripts/data/deepscaler_dataset.py`).
  - Wrapping: the saved Gemma training chat template, as in every Gemma 4 eval. No system message, thinking off, zero-shot.
  - The longest prompt is 1,233 tokens, within the 2,048 prefill limit.
- **Decoding:** 16 samples, temperature 0.6, top_p 0.95, 6,144 new tokens, stop tokens [1, 105, 106] (`<eos>`, `<|turn>`, `<turn|>`; manifest v2), seed 0.
  - Temperature is applied before the top-p cutoff, as in vLLM.
  - The random key is `fold_in(fold_in(fold_in(PRNGKey(0), dataset), shard_first_problem), call)`, advanced per prefill/decode call.
- **Metric:** pass@1 averaged over the 16 samples. The DeepScaleR grader takes the last `\boxed{}` answer and accepts it if `grade_answer_mathd` or `grade_answer_sympy` matches. There is no LLM ORM and a 10 s limit per item. Grading runs on the controller in `score.py` (sympy 1.14.0, pylatexenc 2.10).
  - Self-test: the gold answers grade 1,560/1,560.
- **Runtime:**
  - MaxText `OfflineEngine` at rev `cc79eb8b` with the cache-fix attention.
  - Multi-host batching is synchronized.
  - v6e-32: ep8, tp4, fsdp1, decode batch 8.
  - v6e-64: ep8, tp4, fsdp2, decode batch 16.
  - Shards are 4 problems × 16 samples = 64 sequences. There are 391 shards.

## Deviations from DeepScaleR (announced)

1. **6,144 new tokens instead of 32,768.** The user chose this. It matches the other Gemma 4 evals, and 32K does not fit Gemma 4 26B KV memory on v6e at a useful batch size.
2. **No `</think>` format gate.** Gemma 4 base with thinking off never emits `</think>`. When `</think>` is present, only the text after it is graded, as in RewardMathFn.
3. **MaxText on TPU instead of vLLM.** Two engine fixes were needed:
   - Upstream `OfflineEngine` reused one fixed random key for every prefill and decode step. That would give all 16 samples the same first token and the same noise at every step. The key now advances on every prefill and decode call.
   - Upstream MaxText computes the top-p cutoff before applying the temperature. It now applies the temperature first, as vLLM does.

## Risks and guards

- **tp=4 is untested.** It is larger than Gemma 4's 2 KV heads, and no Gemma 4 run has used it yet.
- **OOM guard:** a `RESOURCE_EXHAUSTED` failure disables that accelerator (`state.json` → `disabled_accelerators`) instead of retrying the same layout, and it is reported.
- **Other failures:** counted per TPU instance and retried.

## Placement and bookkeeping

- **Assigned slots:** `asia-northeast1-b-v6e32-ten-20261002:0-9` and `refresh-failed-asia-v6e64-x1-20260905-r1:0`.
- **v6e-64 reassignment:** the v6e-64 slot was still assigned to the abandoned `qwen3vl-2b-grpo-20260904`. It was moved to this experiment on the board. The registry backup is in `control-board.before-register.yaml`.
- **Capacity used:** only rebecca asia-northeast1-b TPUs that are READY, with every host idle. The DeepScaleR GRPO training, which is waiting for v6e-32, keeps waiting for other capacity (user choice).

## Log
- 2026-10-05T01:00:14Z Controller registered and started.
- 2026-10-05T01:12:01Z Conversion attempt 1 failed in the HF download: /dev/shm files were removed mid-download (logind RemoveIPC wipes user-owned /dev/shm when the SSH session closes). convert.sh now downloads to local disk; pushed to worker 0 of both v6e-32s.
- 2026-10-05T01:21:29Z Conversion attempt 2: download to disk succeeded; converter rejected --eager_load_method=safetensor (this MaxText build spells it 'safetensors'; save_dtype default bfloat16). Fixed and pushed.
- 2026-10-05T01:28Z: conversion attempt 3 ran the old script; attempt 4 started with the corrected flag.
- 2026-10-05T01:33Z: **conversion complete**: `…/base-maxtext-24548b62-eager-asia-v1/0/items`, 687 tensors, bf16. The save took 0.57 min, peak RAM was 160 GB, and the evidence is in `checkpoint-committed.json`.
  - The launch gate had used the existence of `0/_CHECKPOINT_METADATA`, but Orbax writes that object when a save starts. A worker therefore launched at 01:33:01, during the save.
  - That worker failed at config validation, before reading any weights.
  - The gate now requires the converter's own completion line.
- 2026-10-05T01:34Z: **slice-wide layouts are impossible**:
  - MaxText rejects tp=4: "num_kv_heads (2) for GLOBAL attention layers must be divisible by 4".
  - With tp≤2, a 32- or 64-chip mesh forces a decode batch of 16 or more (a multiple of fsdp × ep). The 8K KV cache is sharded on tensor only, so that OOMs, as the step-153 eval showed.
  - Both slice-wide workers were stopped, and their claims are fenced.
- 2026-10-05T01:40Z: **topology change**: each 4-chip host now runs as an independent single-process TPU (`standalone_host`, TPU_* environment overrides).
  - JAX was tested on two hosts of the same v6e-32 at once; each saw 4 devices.
  - Protocol semantics are unchanged: the same prompts, sampling, budget, precision and grading. Only the mesh and the decode batch change, and both are recorded in every shard's protocol.
  - Smoke results per host at ep2/tp2:
    - batch 8: OOM at `init_decode_state` after the weights loaded.
    - batch 4: running.
- 2026-10-05T03:10:39Z **Host layout:** the batch-4 standalone smoke (ep2/tp2, pdbs 1) passed `init_decode_state` and is decoding. HOST_LAYOUT is now batch 4.
- 2026-10-05T03:10:39Z **Europe added.** User: "also run on my v6e-8 in europe-west".
  - Placement: `rebecca-jobman-europe-west4-v6e8-extra--r54332d0` (rid `europe-west4-v6e8-extra-20260914:0`). The validated v6e-8 layout is ep4, tp2, fsdp1, batch 8.
  - Checkpoint: the region-local `gs://rebecca_europe_west4/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-west4-v1/0/items`, built with the same HF revision and recipe (`west4_gemma_convert.sh`). Results go to `rebecca_europe_west4`, so nothing is copied between regions.
  - Not used: `…machine-2…rc684b35`. It is assigned to the ACTIVE `qwen3-4b-deepscaler-paper-eval-20260922`.
  - The board entry was updated; the backup is `control-board.before-europe.yaml`.
- 2026-10-05T03:10:40Z **Controller restarted** with per-host evaluators and the europe placement.
- 2026-10-05T03:14Z: **smoke shard finished** (AIME 0–3 × 16, one standalone host, batch 4):
  - 5,093 s for 297,878 tokens, about 58 tokens/s per host.
  - 47 of 64 samples were truncated.
  - Samples are distinct: 62 of 64 texts differ.
  - 32 of 64 samples continued past the answer into an invented `<|turn>user` question. The grader then read the `\boxed{}` of the invented turn, or the empty `\boxed{}` in the echoed instruction.
- 2026-10-05T03:16Z: **paused before any production shard.** The controller was stopped, along with the 9 evaluator units that had just started (8 on `…150e2724`, 1 on the europe v6e-8; none had a lease). Their claims are fenced.
- 2026-10-05T03:25Z: **user chose to add the `<|turn>` stop.**
  - Stop tokens are now `[1, 105, 106]` (manifest v2, `6e78c979…`; v1 is kept as `manifest.v1.json`).
  - Effect on the smoke text: about 32% fewer tokens, and 1/64 correct on AIME.
  - SFT/RL models end with `<turn|>` first, so this rule does not change their results.
  - Estimated run time: about 20 h (15–30 h) on 2 asia v6e-32s plus the europe v6e-8.
- 2026-10-05T18:16:06Z **Bug fix:** `…r9e3a4a2` (v6e-32) was deleted by Google at about 08:43Z. Jobman had already marked its claim LOST, so the controller's ABSENT observation raised "completed or superseded" before retiring the placement. Its 8 leases (math/0124–0176) stayed held for about 9.5 h. The controller now retires a gone placement even when its claim is already closed. Restarted; code_sha verified.
- 2026-10-05T22:50Z **Truncation analysis** (analysis only; production grading unchanged; `analysis/stop_variants_20261005.{py,json}`):
  ~65% of samples hit 6,144 tokens; ~73% of those end in a repetition loop. The base model often writes a correct `\boxed{}` and
  then does not end its turn (no `<turn|>`/EOS): it repeats its answer, re-states the problem (whose instruction ends in an empty
  `\boxed{}`), or invents `<<user>>`/`<<model>>` turns as text. The last-`\boxed{}` grader then scores the runaway text.
  Rescore of 9,872 samples, pass@1 (last / first non-empty / simulated stop): AIME 0.2/0.4/0.4%, AMC 4.6/8.1/7.4%,
  MATH-500 15.9/26.3/22.7%. Even the best rule leaves 35% of MATH samples with no answer, so extraction alone does not fix it.
- 2026-10-05T23:30Z **Secondary metric added (user choice).** Every sample is also graded on its first non-empty `\boxed{}` by the same
  pinned grader (`secondary_metric.py`), labeled "pass@1, secondary: first non-empty \boxed{} (not DeepScaleR protocol)". The
  primary metric, manifest, generation protocol and frozen per-dataset `generations.jsonl`/`summary.json` are unchanged. New
  batches are graded in `score()`; existing batch files were backfilled with the secondary fields only (primary fields asserted
  unchanged). Reported in `summary.json` (`results.<ds>.first_nonempty_box`, `secondary_metric`) and the W&B summary run
  (`<ds>/secondary_first_nonempty_box/*`). Controller restarted; code_sha a3d72049 verified. Backups: `*.before-secondary-metric`.
- 2026-10-08 **Staging traffic change (user request), prepared after the run completed.** `stage_asia.py` now has each host fetch
  MaxText (GitHub `cc79eb8b`, tree digest `0d62228b…`, 1,411 files, identical to the controller checkout), uv 0.12.15 (GitHub
  release, binary sha256 identical) and the tokenizer (HF `google/gemma-4-26B-A4B@24548b62`, all 4 files identical) via
  `fetch_public.py` + `public-sources.json`, streaming only the rest (~67 MB, mostly the exact Python 3.12.14 tarball that
  `bootstrap_asia.py` pins by sha256) instead of ~254 MB per host from us-east5. Any item that fails to fetch/verify is streamed as
  before; receipts go to `stage-receipts/`. Cause: 10-06 inter-region egress $1.75 from ~70 asia/europe host stagings.
  Not yet exercised on a host: the eval had already COMPLETED (10-07 ~07:20 UTC), so no asia host existed to test on.
  Backup: `stage_asia.py.before-public-fetch`.
- 2026-10-08 **README completion pass (user request).** Jobman lifecycle was already `COMPLETED` (set by the controller at
  2026-10-07T07:21:39Z); no Jobman state, jobs or TPUs were changed. Header status updated from ACTIVE; manifest hash corrected
  to the v2 `manifest_sha256` (the header had kept v1's); the Protocol stop tokens corrected to v2's [1, 105, 106]; final
  results table added; W&B summary run URL verified via the API. Backup: `README.md.before-completion`.

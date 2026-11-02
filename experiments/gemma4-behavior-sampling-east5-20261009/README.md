# Gemma 4 behavior sampling (us-east5): 8 samples at T=1 with per-token entropy and stop probability

Requested by the user on 2026-10-09: "set up the us-east5 run as a queued Jobman experiment, saving per-token entropy and stop-token probability plus 8 samples per question at temperature 1 on a 200+200 subset of GSM8K and MATH-500". Goal: per-question behavioral metrics on base and SFT checkpoints that predict performance. The user then selected the us-east5 v5p-16 `rebecca-us-east5-a-v5p16-machine-1-r091-r8eaa299ac60eb90f6151` for it.

- **Jobman experiment:** `gemma4-behavior-sampling-east5-20261009` (board entry, lifecycle ACTIVE). Controller unit: `gemma4-behavior-sampling-east5-20261009.service`.
- **Protocol manifest in force:** see `manifest/current` (now `v6`, [`manifest/protocol-v6.json`](manifest/protocol-v6.json), hash `2652159335edb57dec2ce0459e4d8d830dd2c72c166d81da88f05f068803d43e`).
  - It is the canonical JSON sha256, written by `make_manifest.py` before any inference with that version, create-once.
  - Every shard, every worker protocol and every W&B run carries the hash, and the GCS prefix uses its first 16 hex characters.
  - Versions v1–v5 were superseded during the first attempts, before any shard was produced. See the log below. Prompts, data, decoding and scoring are the same in all versions; only the patch implementation, its check and the v5p-16 batch layout changed.
- **Subset:** [`manifest/subset.json`](manifest/subset.json), sha256 `f263afa5190007bc050280470a77b2da22b392363054d8212d0fd068815c32e6`.
- **W&B:** entity `yec01764`, project `gemma4-behavior-sampling`, one run per worker named `behavior-<ckpt>-<accelerator>-<session>`. Verified URLs are recorded in `state.json` → workers and on the board claim detail.

## Checkpoints (priority order)

All are in `rebecca_east5` (bucket location US-EAST5, read 2026-10-09). Each one was checked by exact-object metadata reads, with no listings. Details are in `sources/<label>.json`.

| Label | Path | Format and loading | Keys |
|---|---|---|---|
| `sft80` | `.../grpo-gsm8k/sft-cot6144-inputs/0176ec98…/checkpoints/80/model_params` | HF `checkpoint-80`, staged sha256-verified on an east5 host. OCDBT+zarr3, nnx `model_params`. | gsm8k, math500 |
| `rl153` | `.../gemma4-sft80-rlvr-beta0-v5p64-20261004-r1/.../checkpoints/actor/153/model_params` | Tree prefix `base`, as in the step-153 eval. | gsm8k, math500, **gsm8k_rl, math500_rl (labeled RL-prompt variant)** |
| `base` | `.../gemma4-26b-a4b/base-maxtext-24548b62-v5p16-a2/0/items` | Rev 24548b62. See the format note below. | gsm8k, math500 |
| `sft160` | `.../grpo-gsm8k/sft-cot6144-inputs/72b412f3…/checkpoints/160/model_params` | HF `checkpoint-160`, staged as sft80. | gsm8k, math500 |
| `human233` | `.../gemma4-26b-a4b-gsm8k-sft-step233-hfbridge-186f7e33/0/items` | **DROPPED (user, 2026-10-09): synthetic-CoT checkpoints only.** | none |

- **Base format:** this copy is **OCDBT + zarr3**, not the non-OCDBT format the instructions assumed.
  - Evidence: `items/_METADATA` ends with `"use_ocdbt": true, "use_zarr3": true`, and `items/manifest.ocdbt` exists.
  - The `STEP==0` override in the older workers (`checkpoint_storage_use_ocdbt=false`, `zarr3=false`) belonged to the europe-west4 eager copy. It is **not** applied here. The base loads with MaxText defaults, using linen `params/params` through the `.../0/items` path.
  - This copy has not yet been loaded by this OfflineEngine runtime.
- **human233:** on 2026-10-09 every expected object returned 404:
  - `0/_CHECKPOINT_METADATA`
  - `0/items/_METADATA`
  - `0/items/manifest.ocdbt`
  - `0/items/_sharding`
  - `0/items/checkpoint`
  - `0/items/commit_success.txt`

  The same path loaded on 2026-09-22 (minishards eval), so it appears to have been deleted since then.

  **Decision (user, 2026-10-09): dropped.** The user said "no, only use synthetic". This eval covers only the synthetic-CoT SFT line: base, SFT 80, SFT 160, and SFT→RL 153 (which starts from SFT 80). Human-reference SFT is out of scope, and it will not be re-staged from Hugging Face. `sources/human233.json` (write-once, status `EXCLUDED`) and the manifest's `excluded_checkpoints` entry stay as provenance. The controller queue is unchanged, because it never contained human233.

## Protocol (disclosed; full detail in the manifest)

- **Data:** the same normalized files as the earlier evals.
  - GSM8K test (`openai/gsm8k@740312ad`, normalized sha `eb8b5c1a…`). 200 indices drawn uniformly without replacement with `numpy.random.default_rng(20261009)`.
  - MATH-500 (`HuggingFaceH4/MATH-500@6e4ed1a2`, normalized sha `98804825…`). Stratified by level, proportional and rounded: levels 1–5 get 17/36/42/51/54 = 200. A fresh `default_rng(20261009)` draws each level's indices without replacement.
  - Evaluation order is the sorted index list. numpy 2.2.6.
- **Prompts:** identical to the `gsm8k` / `math500` keys of `gemma4-sft80-rlvr-step153-eval-20261004`.
  - SFT chat template, sha `6dff0dcb…`. Zero-shot, no system message.
  - GSM8K is the bare question. MATH-500 is the question + `\nPlease reason step by step, and put your final answer within \boxed{}.`
  - For rl153 only, the **labeled** `gsm8k_rl` / `math500_rl` keys use the RL training system prompt + blank line + question, exactly as in that eval.
- **Decoding:**
  - 8 samples per question with seeds 0–7, recorded per row.
  - Temperature 1.0 over the full softmax: no top-k and no top-p.
  - 6,144 new tokens, 2,048 prefill, stops [1 `<eos>`, 106 `<turn|>`].
  - bf16 weights, compute and KV cache; logits in fp32.
  - MaxText OfflineEngine at `cc79eb8b` with the cache-fix attention, and synchronous multi-host scheduling as before.
- **Scoring:** unchanged from the step-153 eval.
  - GSM8K: numeric exact match (`####`, then boxed, then last number).
  - MATH-500: Math-Verify 0.9.0.
  - RL keys: the last `<answer>` block is scored as boxed for MATH. GSM8K is numeric.

### Sampling patch (`behavior_sampling.py` v2, sha recorded in the manifest)

The pinned MaxText already has a full-distribution sampler. `decode_sampling_strategy=weighted` runs `jax.random.categorical(rng, logits / temperature)` (inference_utils.py, sha `a6ce42e1…`). **But it cannot be used as is.** OfflineEngine never advances its PRNG key. `InferenceWorker.decode()` passes the same `self.rng` to every `generate()`, and `PrefillHelper` passes the same key to every prefill. As a result, all 8 copies of a prompt would share their first token, and each slot would reuse the same Gumbel noise at every step. Those are not independent samples.

What the patch does:
- **Engine use:** the model forward passes are the unmodified `MaxEngine.prefill` + `insert` / `generate` calls in their validated greedy mode. They compile to the **same executables whether the patch is on or off**.
- **Token draw:** a separate small program, run after each forward step and before the next, replaces each next token in `decode_state` with `categorical(fold_in(fold_in(PRNGKey(seed), uid), t), logits / T)`. This uses the same fp32 logits the engine computed, before the next step consumes the token.
  - `uid` = {gsm8k: 1, math500: 2}·100000 + dataset index.
  - `t` is the completion token index.
- **Log-prob:** it recomputes the chosen-token log-prob with MaxText's own `log_prob_of_chosen_token`.
- **Per-token statistics:** from the same logits it computes the full-distribution entropy (fp32, stored as fp16) and `p(1) + p(106)` (stored as fp16).

Properties of this design:
- Samples do not depend on slot, batch composition, topology or scheduling. The only exception is floating-point differences in the logits.
- The same (question, seed, t) key is used across checkpoints and prompt variants (common random numbers).
- The shared runtime files on the TPU hosts are not edited. The patch ships with each worker and is hash-checked.

Verification:
- **Static:** the sampling formula and the fixed-key behavior were read from the pinned sources. Their hashes match the step-153 reference protocol.
- **Inside the first real attempt** (`patch-verification.json`):
  - A greedy run over the first 2 questions of the first shard, capped at 256 tokens, with the patch's extra outputs off (`stats_on=False`, the upstream calls only) and then on. The tokens must be identical.
  - Ranges: entropy ≥ 0, stop probability in [0, 1], chosen log-prob ≤ 0.
  - A failure blocks further launches (`state.json` → `blocked`).
- **On every shard:**
  - The same range checks, which are asserted.
  - A sampling sanity statistic. Under exact sampling at T=1, `E[-log p(x_t)] = E[H_t]`, so `mean(-logprob) - mean(entropy)` should be about 0 within a few SE. Greedy decoding would make it strongly negative. It is recorded in each shard and in W&B.

### Saved arrays and storage

- **Format:** one create-once object per shard:
  `gs://rebecca_east5/afterpretraining/evaluations/gemma4-behavior-sampling-east5-20261009/<manifest_hash[:16]>/shards/<ckpt>/<key>/q<start>/<lease>-<sha256>.npz`
  - The `.npz` (compressed) holds `meta_json` (rows, questions with prompts, protocol, sampling sanity) plus concatenated `token_ids` int32, `logprob` float32, `entropy` float16, `stop_prob` float16 and `offsets` int64.
  - The arrays are aligned with `completion_token_ids`. The stop token is excluded; its values are in `rows[].terminal`.
- **Local copies:** the controller keeps each shard's reference and per-sample summary in `results/<ckpt>/<key>/q<start>.ref.json`. When a key completes, it writes `summary.json` and `result-refs.json` there.
- **Size estimate:** 10 keys × 200 questions × 8 = 16,000 samples. At 12 bytes per token uncompressed:
  - About 0.4 GB at 2,000 tokens per sample.
  - At most 1.2 GB if every sample ran to 6,144 tokens, plus text.
  - That is under $0.03 per month at rest.
- **Operations:**
  - Class A: about 1,000 shard uploads (the 2-question units; fewer on larger slices) plus one archive tar per worker. About $0.005 in total.
  - Class B: checkpoint reads and one metadata reload per upload, at most cents.
  - All reads and writes stay in us-east5. There are no listings, no cross-region copies, and nothing goes to Hugging Face.
- **Daily cost:** well under the <$5/day target.

## Capacity policy

- **TPUs:** only rebecca-named us-east5 TPUs. A TPU is used when it is READY and HEALTHY, every host is device-idle (`fuser` on `/dev/vfio`, current evidence), and no other ACTIVE board experiment is assigned to it.
- **Stale claims:** stale claims of other experiments on the resource are reconciled at launch, not treated as blockers.
- **Placements:** at most one active placement per topology.
- **Never:** no preemption, no reclaiming and no provisioning.
- **Layouts:**

| Accelerator | Zone | Layout | Decode batch | Questions per shard |
|---|---|---|---|---|
| v5p-16 | us-east5-a | ep4 × tp2, FSDP 1, pdbs ladder 4 → 3 → 2 → 1 | 32 / 24 / 16 / 8 | batch / 8 |
| v5p-32 | us-east5-a | ep4 × tp2, FSDP 2 | 16 | 4 |
| v5p-64 | us-east5-a | ep4 × tp2, FSDP 4 | 32 | 8 |
| v6e-8 | us-east5-b | ep4 × tp2, FSDP 1 | 8 | 2 |
| v6e-16 | us-east5-b | ep4 × tp2, FSDP 2, pdbs 0.5 | 8 | 2 |

  - v6e-16 is unvalidated; a `RESOURCE_EXHAUSTED` failure disables that layout.
  - **v6e-32 is excluded.** The step-153 eval found no working layout at 8,192 context: batch 16 OOMs, ep8/tp4 fails with 2 KV heads, and batch 8 is not a multiple of FSDP·EP = 16.
- **Retries:** unlimited, per AGENTS.md. Failures without progress are counted per immutable TPU instance ID (`state.json` → `instance_retries`). A completed shard resets the count.
- **Checkpoint order:** a new worker loads the highest-priority checkpoint that still has unassigned shards: sft80, then rl153, then base, then sft160. A worker drains when its checkpoint is finished and is relaunched for the next one.

## Files

- `controller.py`: the supervisor.
- `worker.py`: runs on the TPU as `evaluate.py`.
- `behavior_sampling.py`: the sampling patch.
- `remote_agent.py`: the narrow SSH control protocol.
- `east_stage.py` / `bootstrap_east.py`: same-region runtime staging. A runtime already staged for the step-153 eval is reused, and the worker re-verifies its file hashes.
- `make_manifest.py`: writes the sources, subset and manifest.
- `register.py`: board registration.
- `test_preflight.py`: 7 tests, pass at registration.

## Log

- **2026-10-09.** Registered, preflight passed (7/7), unit started.
  - The controller status reports `code_sha` = sha256 of `controller.py`.
  - First launch target: the user-selected v5p-16 (both hosts idle at registration). It starts with sft80.
- **2026-10-09 ~19:00 UTC. v1 failed its greedy check.** The first attempt (session `f610f457`, v5p-16) loaded SFT80 and ran the greedy check.
  - v1 computed the statistics inside the decode program. Patch-on and patch-off greedy tokens differed within 256 tokens on both questions. The ranges were fine: entropy ≥ 1.6e-5, stop probability ≤ 1e-6, log-prob ≤ 0.
  - The most likely cause is that a different XLA program gives different bf16 numerics; this was not proven.
  - The guard blocked further launches, and no shard was produced. Record: `failures/patch-verification-v1-f610f457839541cb.json`.
- **Fix (v2).** The forward programs are now the upstream calls only. Token replacement and the statistics run in separate programs that read the stored logits.
  - Manifest v2 `13ee05ac…`. Preflight 7/7. Block cleared (history in `state.json`). Controller restarted, and `code_sha` was confirmed.
  - The greedy check is repeated inside the next real attempt. It now also records the first divergence index and both token streams.
- **2026-10-09 ~19:10 UTC. v2 also diverged.** v2 (session `9d10371b`) used identical forward executables with the patch on and off, and greedy tokens still diverged at tokens 87 and 69.
  - Log-probs before the divergence already differed by up to 0.10 nats, with only 12 or 13 exact matches.
  - The patch-off and patch-on runs started from different decode-slot contents. The interpretation was that greedy logits in this MoE runtime depend on what the other slots hold, so a run-level A/B was not meaningful. Record: `failures/patch-verification-v2-9d10371bbdba4cb7.json`.
- **v3–v5 (the check now runs from a zeroed decode state).** Each verification run starts from a zeroed decode state. The check now has three parts:
  - Patch off.
  - Patch off again, as a control.
  - Patch on, with an exact per-step check that the post program returns the forward step's own token and log-prob.

  Pass requires patch-on tokens equal to patch-off tokens and an exact step check.
  - v3 (`f5f02cd8`) OOMed when it re-allocated the state at batch 32.
  - v4 (`45920d99`) failed on mixed leaf device sets.
  - v5 (`03c52bcb`) zeroes the state leaf by leaf in place.
- **2026-10-09 ~19:12 UTC. Per-device batch increase on the v5p-16 (user: "increase the per-device batch size if memory allows").**
  - Old setting: `per_device_batch_size` 1, decode batch 8, 2 questions per shard.
  - New rule: a ladder 4 → 3 → 2 → 1. A shard is one decode batch (batch / 8 questions; the shard unit is now 1 question).
  - A worker steps down one level on `RESOURCE_EXHAUSTED`, or on peak HBM above 85% of the limit (checked after init and after the first shard).
  - This is a layout-only change. Samples are keyed by (seed, question uid, token index), not by slot. Recorded in manifest v3 and later, and in `state.json` → `pdbs_level` / `layout_history`.
  - Measured HBM per chip (worker 0, after weights and KV-cache init; limit 102.79 GB):

    | Decode batch | In use | Share of limit | Outcome |
    |---|---|---|---|
    | 32 | 95.02 GB | 92.4% | OOM in the verification reset, stepped down to pdbs 3 |
    | 24 | 72.85 GB | 70.9% | in use |

  - Implied cost: about 2.77 GB per sequence (the KV cache is sharded on tensor only, so it scales with batch) plus about 6.4 GB of weights. Batch 16 would be about 50.7 GB and batch 8 about 28.5 GB.
  - v5 (`03c52bcb`) failed on an uncommitted single-device leaf. v6 (`26521593`) resets single-device leaves as replicated.
- **2026-10-09 19:50 UTC. Patch verification passed (v6, session `904a731a`, v5p-16, batch 24).**
  - Over 2 questions × 256 tokens, patch-on greedy tokens were identical to patch-off.
  - The patch-off control run was identical too.
  - The per-step check was exact: 260 steps, 0 token mismatches, log-prob difference 0.
  - Ranges held: entropy ≥ 1.9e-5, stop probability ≤ 1.2e-6, log-prob ≤ 0.
  - This confirms that the v1/v2 divergences came from leftover slot contents, not from the patch.
- **2026-10-09 19:54 UTC. First measured progress.** Shard `sft80/gsm8k` q000 (GSM8K indices 9, 11, 15 × 8 samples):
  - Result: 23/24 correct, 0 truncated, 0 extraction failures, 33,477 tokens in 267 s.
  - Peak HBM 75.07 GB, 73.0% of 102.79 GB, so pdbs 3 is kept.
  - Sampling sanity: mean(-logprob) 0.7238 against mean entropy 0.7263, difference -0.0025 ± 0.0056. This is consistent with exact T=1 sampling.
  - The object (258 KB) was read back. Arrays are aligned with the completions: entropy in [1e-6, 5.07], stop probability in [0, 0.40], log-prob ≤ 0, and no stop tokens in the arrays. The terminal `<turn|>` had stop probability 0.995.
  - No shard ran at batch 8, so there is no before/after per-shard time.
- **Runtime estimate.** The measured rate is about 11 s of wall time per sample at batch 24 on GSM8K SFT80. Over all 16,000 samples that is about 50 h on this v5p-16 alone, more if MATH-500 or base completions run longer.
- **2026-10-09 20:33–21:06 UTC. The v6e-8 stopped after one shard; fixed by changing only the controller.**
  - **What happened:** v6e-8 worker `eb4ac94a` on `rebecca-jobman-olmo3-v6e8-retry4-east5b-r7e73f9a0e956f529ab46` completed `sft80/gsm8k` q021. The shard is kept: 14/16 correct, 446 s. The worker then exited with `HBM_HEADROOM_EXCEEDED` (peak 0.869 > 0.85 at decode batch 8).
    - Decode batch 8 is already the minimum for this topology (1 question × 8 samples), so no lower step exists.
    - Its Jobman claim was fenced (LOST). The controller entry was never retired ("external claim was completed or superseded"), so it kept the 026–027 lease and the v6e-8 topology slot.
  - **Fix in `controller.py`** (backup `controller.py.before-min-batch-headroom`):
    - The 85% guard now applies only while a lower ladder step exists (`headroom_for()`). At a topology's minimum batch, the task carries `hbm_headroom=1e9` with policy "warn-only at the minimum batch". The worker still records the peak fraction in `memory.json` and in every shard reference. A real `RESOURCE_EXHAUSTED` still fails the attempt.
    - A worker entry whose claim is LOST is now retired and its lease returned to the queue. Collected shards are kept.
    - `worker.py` and the manifest are unchanged (v6 `26521593…`), so the protocol hash is unchanged.
  - **Checks:** preflight 7/7. Unit restarted, and `controller.code_sha` = `db6d785638be2734c219ecd9215664c2b35bcd80bc07331d08e2f99f8a710048` matches `controller.py` on disk.
  - **Reconciliation:** the stale entry was retired and 026–027 released. A fresh claim was taken on the same v6e-8, and current all-host device-idle evidence was recorded.
  - **New worker `ce67331b`** (pdbs 1, batch 8):
    - It completed q026 (2 questions): 12/16 correct, 2 truncated, 51,716 tokens in 428 s.
    - Peak HBM was 0.869, logged as a warning. Sampling sanity was -0.0030.
    - It continued with q046. The v5p-16 worker `904a731a` was not disturbed.
- **Shard times so far (sft80/gsm8k):**

  | TPU | Decode batch | Shards | Median per shard | Per sample | Throughput |
  |---|---|---|---|---|---|
  | v5p-16 | 24 | 11 | 273 s (range 150–554 s) | about 14 s | about 112 tokens/s |
  | v6e-8 | 8 | 2 | 428–446 s | about 27 s | about 55–120 tokens/s, varying with completion length |
- **human233:** dropped by the user ("no, only use synthetic"). See the checkpoint table.
- **2026-10-11 23:10 UTC. Status check (main session): pending capacity, no active worker.**
  - **Progress:** sft80/gsm8k is complete at 200/200: mean sample accuracy 0.853, pass@8 0.97, 97 of 1,600 samples truncated. sft80/math500 is at 168/200: mean sample accuracy 0.508, pass@8 0.744. All other keys are at 0. The last measured progress was at 16:34 UTC.
  - **Capacity:**
    - The us-east5 v5p-16 (`…r091-ra8d57719…`) and every v6e-8 replacement (`…retry4-east5b-r…`) are gone. The last three v6e-8 placements ended with SSH timeouts and no progress.
    - The only READY rebecca TPU in us-east5 is the v6e-32 `rebecca-jobman-us-east5-v6e32-five-2026-r7d305a120088fe1fddf7`. It is the placement of `qwen35-4b-base-deepscaler-grpo-20261009`, which is in SETTING_UP, so the eval correctly yields it.
  - **Unlogged edit:** `controller.py` was edited on 2026-10-11 at 00:33 (backup `controller.py.before-yield-own-slot`) so that the eval also yields a shared slot that a live training run is restaging onto. The change was not entered in this log; it is recorded here as observed. The status file reports `controller.code_sha` `05c4456d…`, which matches the file on disk.

## 2026-10-15: second concurrent v6e-8 placement (user exception)

- User asked to also run on the us-east5-b v6e-64 (`rebecca-jobman-east5b-v6e64-one-2026101-rae4e68f722cee072e540`, freed when the
  Qwen3.5 SFT completed). Not possible with this runtime: one whole-slice process group needs decode batch >= fsdp*ep = 32, about
  88 GB of KV cache per chip (the cache is not sharded on batch; v6e-32 already OOMed at batch 16), and the sub-slice split failed
  TPU init twice on the v6e-32 (2026-10-10, followed by maintenance events). Not attempted.
- User chose instead (2026-10-15): allow up to two concurrent v6e-8 placements for this run, an explicit exception to AGENTS.md's
  one-placement-per-topology rule. `controller.py`: `MAX_PLACEMENTS={'v6e-8':2}` (others stay at 1). Workers lease single
  questions, so the two never hold the same unit. Backup `controller.py.before-second-v6e8`; preflight 7/7 passed; unit restarted,
  status reports the new `controller.code_sha` be183c46….
- Launched worker `bd29dc096c0745a2` on `rebecca-us-east5-v6e-8-machine-7-r74394-red3634e4ef700212fb55` (all 8 devices idle),
  base / MATH-500, W&B https://wandb.ai/yec01764/gemma4-behavior-sampling/runs/behavior-base-v6e-8-bd29dc096c0745a2.
  Same layout, manifest v6 and seeds as every other worker; the semantics of the run are unchanged.

## 2026-10-15: v6e-64 single-host probe (user request)

- User asked whether the v6e-64 could serve as independent workers and approved a one-host probe. Board holder
  `qwen35-4b-base-gsm8k-cot6144-sft-20261012` is COMPLETED; all 16 hosts showed 4 idle devices with no holders.
- Staged the pinned eval runtime on host 0 only (`east_stage.stage`, us-east5 sources; jax 0.11.0, libtpu 0.0.44). No model load,
  no Jobman claim, nothing written to the bucket.
- Probe (TPU_PROCESS_BOUNDS=1,1,1, TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1, TPU_VISIBLE_CHIPS=0,1,2,3,
  TPU_PROCESS_ADDRESSES=localhost:8476, CLOUD_TPU_TASK_ID=0): PASS in 7.7 s. 1 process, 4 devices at coords (0,0)-(1,1), 32 GB HBM each,
  an exact cross-chip all-reduce, a bf16 matmul; devices released afterwards. The slice stayed READY/HEALTHY with the same id for 9+ min.
- Not yet shown: 16 hosts running concurrently, and the model at 4 chips (ep2 x tp2, decode batch 4: about 13 GB weights + 11 GB KV
  per chip estimated; two passes of 4 per question). Not added to the controller.

## 2026-10-15: v6e-64 as 16 single-host workers (user request)

- **16-host concurrent probe:** PASS. Synchronized start on all 16 hosts with the exact settings the remote agent applies
  (`TPU_PROCESS_BOUNDS=1,1,1`, `TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1`, `TPU_VISIBLE_CHIPS=0,1,2,3`, `TPU_PROCESS_ADDRESSES=127.0.0.1:8476`,
  `CLOUD_TPU_TASK_ID=0`). Every host: 1 process, 4 devices, exact ICI all-reduce, ~7.7 s, devices released. Slice stayed READY/HEALTHY,
  same id 3864653722202651340.
- **Staging:** pinned runtime on all 16 hosts. A first parallel attempt (8 at once) failed on 14 hosts with ENOSPC: each unstaged host
  builds a ~260 MB local archive and this VM's root disk was at 98%. Restaged 3 at a time; `stage_hosts` now uses at most 3 workers.
- **Controller** (`controller.py.before-v6e64-singlehost` backup; preflight 8/8 including a new v6e-64 test; code_sha 1d57e283…):
  - `PLACEMENTS['v6e-64']=('us-east5-b',16,4)`, `SPLIT['v6e-64']=16`, `EP_TP['v6e-64']=(2,2)`: per part 4 devices, fsdp1, decode batch 4,
    1 question per shard. `layout()` accepts a decode batch that divides 8 (the runner refills slots from the 8 items).
  - `split_env` single-host branch. Parts share one Jobman claim (reused when parts are added to a running slice).
  - Canary rollout: while v6e-64 is unvalidated, only part 0 launches, with the greedy patch check forced; the other parts launch after
    it collects a shard. A failure before that disables v6e-64 only (a patch-check failure there no longer blocks every launch).
  - Idle proof covers only the hosts being launched; each topology's patch check is kept in `state.patch_verification_by_accelerator`.
- **Protocol:** manifest v6 hash unchanged (layouts are execution details: samples are keyed by seed/question/position). The new
  layout is recorded in the create-once `manifest/layout-addendum-v6e64.json` (sha256 42259c38…), and each shard's protocol
  records its topology and decode batch.
- **Canary** `4645d6f358194968` (part 0, host 0, base): checkpoint loaded at 23.7 / 33.5 GB HBM per chip (71%) at decode batch 4.
  W&B https://wandb.ai/yec01764/gemma4-behavior-sampling/runs/behavior-base-v6e-64-4645d6f358194968

## 2026-10-15: SFT160->RL s73 added; RL-Zero s233 blocked by region (user request: add both)

- **SFT160->RL s73 added** as `sftrl73`: `sources/sftrl73.json` (east5 path `.../gemma4-sft160-rlvr-beta0-v5p32-20261003-r1/.../checkpoints/actor/73/model_params`,
  tree prefix `base`, `_METADATA` generation 1791041355699192 read 2026-10-15), recorded in the create-once
  `manifest/checkpoint-addendum-sftrl73.json` (sha256 d37797c5…, references manifest v6). Keys `gsm8k_rl, math500_rl, gsm8k, math500`
  (RL prompt first; std makes SFT s160 -> SFT160->RL s73 a same-prompt comparison). Prompts, seeds, decoding, scoring unchanged; manifest
  v6 hash unchanged, so shards share the existing prefix.
- `controller.py` (backup `.before-sftrl73`, code_sha 71912e7c…): `CKPTS` += `sftrl73`. Preflight 8/8 with addendum checks.
  Board title and compatible accelerators (+v6e-64) updated by `update_board_20261015.py` (backup `control-board.before-update-20261015.yaml`).
- **RL-Zero s233 not added:** step 233 exists only in `gs://rebecca_central1/...stopturn4096-fp32-v5p64-20261001-r1/.../actor/233`
  (exact metadata reads: east5 404; central1 `_METADATA` md5 z5k1XhWX…). This run reads checkpoints only in us-east5, and AGENTS.md
  forbids cross-region copies. Needs a user decision.
- **2026-10-15 07:05 controller fix (inactive false alarm):** at 06:08 one poll of v6e-64 part 15 (`265330fc90724bb0`) returned
  `systemctl is-active` = inactive while the unit was running. The controller retired the part as failed without stopping it; the
  process idled holding host 15's chips, so the idle proof failed and no v6e-64 part could relaunch after SFT s160 finished. Its last
  question (math500 q48) had been redone and collected under another lease, so nothing was lost. Stopped the orphan; the controller now
  re-polls once on an inactive observation and stops the unit on its hosts before treating it as failed (backup
  `controller.py.before-inactive-recheck`, code_sha 776f1374…, preflight 8/8). All 16 parts relaunched on sftrl73.

## 2026-10-15: RL-Zero s233 added after a user-approved one-off cross-region copy

- User approved (2026-10-15) an explicit exception to AGENTS.md's no-cross-region-copy rule for RL-Zero `actor/233/model_params` only.
  Verified regions first (source rebecca_central1 = US-CENTRAL1, destination rebecca_east5 = US-EAST5; destination prefix empty).
- Server-side copy `gcloud storage cp -r --no-clobber` to `gs://rebecca_east5/afterpretraining/cross-region-copies/rl0-233-from-central1-20261015/model_params`
  (07:2x-07:40 UTC, 2.4 GiB/s). Verified: 239 objects, 90,243,884,833 bytes, names/sizes/crc32c identical (one listing each side).
  Cost: 84.05 GiB at the "Inter Region within Northern America" SKU (first 100 GiB/month free, then $0.02/GiB) = $0-1.68; storage
  $0.02/GiB-month ≈ $1.68/month while kept. Kept until RL-Zero sampling completes; deleted only with the user's confirmation.
- `sources/rl0_233.json` + create-once `manifest/checkpoint-addendum-rl0_233.json` (references manifest v6). `CKPTS` += `rl0_233`, keys
  `gsm8k_rl, math500_rl, gsm8k, math500`. Backups `*.before-rl0_233`; preflight 8/8; code_sha 3a55477c…. Board title updated.
- **2026-10-15 13:52 UTC: run COMPLETED.** All 18 sets (6 checkpoints; RL checkpoints with std and RL prompts) at 200/200. Analysis and
  report: /home/rebecca/rollout-comparison-20261009 (artifact version 6). The RL-Zero east5 copy is still in place, pending the user's decision.

## 2026-10-15: final SFT step 233 staged and added (user request)

- The europe-west4 original (`.../production-20260918-r1/.../checkpoints/233`) is gone (404) and no east5 copy existed. The only copy is the
  public HF revision `dureduck/gemma4-26b-a4b-gsm8k-synthetic-cot6144-sft-20260916@04b7a2c5…` (tag checkpoint-233). Read-only download;
  nothing uploaded to HF.
- Staged with `stage_sft_checkpoint.py` (copy of the SFT-RLVR run's stager; only change: step 233 allowed) on host 0 of the us-east5 v5p-32
  (idle; HF client in the eval runtime): 106 files, 39,386,334,534 bytes, every file sha256-checked against the publication manifest
  (495a5f09…), create-once upload to `gs://rebecca_east5/afterpretraining/grpo-gsm8k/sft-cot6144-inputs/04b7a2c5…/checkpoints/233/`, stage
  receipt written, local copy removed. (The v6e-64 was reclaimed after the run finished.)
- `sources/sft233.json` + create-once `manifest/checkpoint-addendum-sft233.json`; `CKPTS` += `sft233` (std prompt, gsm8k + math500).
  Preflight 8/8 (added-checkpoint tree-prefix check now compares source vs addendum: RL actors 'base', SFT none). Backups `*.before-sft233`.
- Experiment lifecycle reactivated COMPLETED -> ACTIVE (18 completed sets kept); controller code_sha f14ffe82…; board title updated.

## 2026-10-16 · + Human-SFT s233 (user: "yes, stage it and add it to the run"; supersedes the 2026-10-09 exclusion)
- Staged by `stage_hf_checkpoint.py 233 5c8205744aa17d8e522279a9d36694f2a287a15a dureduck/gemma4-26b-a4b-gsm8k-sft-step233-human-reference-maxtext ...`
  on the us-east5-a v5p-32 host 0 (public HF read; nothing uploaded to HF). Receipt `.../checkpoints/233/stage-receipt.json`
  (generation 1792161334834521): 29 files, 39,386,853,337 bytes, every file sha256-verified against the publication manifest.
  Bucket rebecca_east5 = US-EAST5. Layout: linen params/params (+ step), same as base → no tree prefix, no overrides.
- `sources/human233.json` (new); the old exclusion record is kept as `sources/human233-excluded-20261009.json`.
  Create-once `manifest/checkpoint-addendum-human233.json` (applies to v6 2652159335ed…, order 7). `CKPTS` += human233
  (std prompt, gsm8k + math500). Preflight 8/8. Backups `*.before-human233`. Board title updated, lifecycle ACTIVE
  (`update_board_20261016.py`); unit restarted, controller.code_sha fe178baac878… = disk.
- 14:50 UTC: all us-east5-a v5p slices (v5p-16, v5p-32, v5p-64) were gone; their queued resources are WAITING_FOR_RESOURCES.
  The only READY rebecca TPUs are three us-east5-b v6e-32 (not a placement of this run). human233 is pending on capacity.

## 2026-10-17: actual cross-region copy cost

- The billing report for 2026-10-15 shows a "Network Data Transfer GCP" charge of **$1.68** for Rebecca, which is 84.05 GiB × $0.02/GiB.
  The "first 100 GiB/month free" assumption above was wrong: the copy was billed in full, and it put that day at $9.99 against the $10/day cap.

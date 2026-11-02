# Section 5 GRPO reconciliation — 2026-09-17

Status: proposed recipe, not a resolved launch manifest. No training launched. Historical Table 2 run configuration remains unavailable. Source precedence: explicit paper statements for the experiment; pinned repository implementation for unspecified algorithm details; clearly labeled local choices otherwise.

Sources: https://arxiv.org/html/2609.13443#S5 and #A4.SS2; repository https://github.com/mnoukhov/never-give-up/tree/96e70fd001af0dc710136be66300b2b795f63bbb . Relevant files: experiments/deepscaler/qwen3_4b_deepscaler.sh, open_instruct/grpo_fast.py, grpo_utils.py, data_loader.py, olmo_core_utils.py, ground_truth_utils.py, dataset_transformation.py.

## Paper-backed settings and launcher discrepancies

| Setting | Paper | Current paper-directory launcher | Proposed baseline |
|---|---|---|---|
| Model | Qwen3-4B-Base | Qwen3-4B-Thinking-2507 | Base |
| Data | random 10k Deepscaler subset | deepscaler_openinstruct without explicit 10k selection | user-selected deepscaler-10k-rlvr |
| Prompt groups / responses per group | N=8, K=16 option | N=32, K=8 | N=8, K=16 |
| Accepted update batch | 128 completions | nominal 256 | 128; replenish filtered groups |
| Prompt / response budget | 2048 / 8192 | 2048 / 16384 | 2048 / 8192; total 10240 |
| Async steps | 4 | 2 | 4, plus in-flight weight updates |
| Rollout temperature | 1.0 | 1.0 | 1.0 |
| Rollout top-p | not separately explicit in Table 5 | 1.0 | 1.0 (code-backed choice) |
| Learning rate | 1e-6 | 1e-6 | 1e-6 |
| Advantage | centered | centered | reward minus group mean; no std division |
| KL coefficient | 0 | 0 | 0 |
| Upper clipping epsilon | 0.272 | 0.272 | 0.272 |
| Non-stop penalty | false | false | false |
| Mask truncated completions | false | false | false: retain valid response tokens of truncated outputs |
| Active sampling | methodology filters all-correct/all-wrong groups, replenishes batch | flag absent, default false; zero-std filtering default true | explicitly true; filter zero-std groups |
| NGU | absent in plain baseline | default zero | disabled |
| Evaluation | AIME2025 and BRUMO Nov2025 | also HMMT Feb/Nov | AIME + BRUMO |
| RL evaluation temperature / top-p | 1 / 1 (D.2) | inherited 1 / explicit .95 | 1 / 1 |
| Eval samples/question | no explicit Table 2 count | 32 | 64 as local choice, not historical fact |
| Training duration | Table 5: 1000 steps; Section 5: approx120 H100-hours per run | 256000 nominal episodes | first target1000 updates; not claimed compute matched on TPU |
| Replication seeds | three per setting | seed1 unless overridden | one initial seed1 run (user scope), not three-seed reproduction |

Paper Table 2 target for N=8,K=16: AIME20.0 +/-1.5%, BRUMO29.6 +/-1.4%, aggregate24.8 +/-1.0%. These are across three seeds and approximate GPU compute matching; one TPU run is only a first baseline comparison.

## Code-backed semantics to preserve

- Original MathVerifier binary answer reward; identical completion-only slicing, EOS handling and reference extraction.
- DAPO-style token-level clipped surrogate (default loss_fn=dapo), lower epsilon0.2 and upper0.272. Normalize loss by valid response tokens across the update batch, not by equal sequence averages. Prompt and padding tokens excluded.
- Default use_vllm_logprobs=false: old-policy logprobs are learner-side, with first-epoch detached caching for one minibatch. Do not replace this with behavior logprobs silently.
- Separate per-token importance correction: exp(clamp(logp_old-logp_generation,-10,10)), capped at2.0, with masks. Preserve stop-gradient behavior. This is distinct from PPO clipping.
- One optimization epoch per rollout batch and one minibatch (code defaults). Gradient accumulation must preserve the full128-completion token denominator across devices.
- AdamW, constant1e-6 scheduler (launcher). Repository weight_decay0, max_grad_norm=None. Constructor omits betas/eps: PyTorch defaults are an implementation dependency to pin explicitly before launch. Proposed explicit values (0.9,0.999), eps1e-8; verify against pinned runtime. Constant scheduler does not imply 10% warmup despite warmup_ratio default0.1; resolve actual scheduler behavior, use explicit no-warmup constant schedule for port.
- BF16 model compute (code); optimizer state precision must be verified for MaxText. No claim of numerical identity with GPU.
- async_steps controls pipeline lookahead/backpressure; it is not gradient accumulation or an exact per-response policy-age guarantee. Track generation/update policy versions and actual lag. A synchronous alternating implementation would be a method change.
- beta0 makes reference-KL contribution zero; distinguish initial frozen reference, learner old policy, and rollout behavior policy. Retain reference scoring in required smoke and verify zero KL contribution.

## Pinned inputs and local choices

Model Qwen/Qwen3-4B-Base@906bfd4b4dc7f14ee4320094d8b41684abff8539, step0.
Dataset mnoukhov/deepscaler-10k-rlvr@15ed42da39102688b5191028d2b9602e68bddb34, all10000 train rows. Exact identity with paper historical random subset unverified.
Template qwen_instruct_user_boxed_math, zero shot, no system override or thinking prefix. This is supported by released base response recipe, not an explicit paper training prompt specification. Render user content then two newlines then 'Please reason step by step, and put your final answer within \\boxed{}', ChatML user/assistant delimiters. Reuse verified template file; inspect rendered bytes rather than copying escaped prose. EOS151643, no added stops, top-k disabled and penalties neutral are explicit local choices inherited from base eval and must be validated against training tokenization.

## Evaluation comparability correction

Existing untrained AIME run uses .7/.8, following initial-difficulty settings. Paper says RL eval1/1. Do not call a base(.7/.8) versus RL(1/1) difference a controlled training gain. For paired comparisons, evaluate BOTH base and trained checkpoint at1/1, same64 samples, same prompt/scorer/budgets; retain .7/.8 initial baseline as separately labeled paper-difficulty protocol. This is a future evaluation protocol proposal, not a newly launched run.

## What remains unresolved before an executable MaxText recipe

1. Exact historical training subset, prompt, Table 2 evaluation sample count/seed/stop rules, full historical CLI overrides and final checkpoint steps per120-H100-hour run.
2. MaxText port must support actual asynchronous generation with in-flight weight updates; stable generation logprobs, learner logprobs and TIS; active-sampling full batches. Existing inference success does not verify these training features.
3. Exact TPU actor/generator meshes, memory feasibility, microbatches, optimizer precision and distributed token normalization. Do not invent a topology here or equate one v6e8 with8H100s.
4. Full resolved configuration and regression checklist before launch; separate divisibility checks for rollout, reference and actor; smoke on exact intended topology with generation, rewards, reference scoring, backward and optimizer update; inspect text and rewards. Track durable logs, full-state checkpoints and W&B. Preserve data order/RNG on resume.

Recommended interpretation: a paper-aligned MaxText GRPO baseline with documented code-derived assumptions, not a verified bit-for-bit historical reproduction. Prioritize paper over the conflicting Thinking-model launcher.

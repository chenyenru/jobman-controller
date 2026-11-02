# Question for review: is the learning rate the main reason reward is not climbing faster?

Run: Qwen3-VL-8B-Instruct GRPO on Geo3K (train 2101 / held-out test 601), TPU v5p-64, this directory (qwen3vl-8b-geo3k-v2-v5p64-20261010).
Config (config-train.yaml, protocol-train.json): Adam LR 3e-6 with 10-step linear warmup then constant, no KL (kl_coefficient 0; no reference model),
PPO clip 0.2 low / 0.28 high + dual clip 3.0, token-mean loss, 1 PPO epoch per rollout (old logps = sampler behavior logps), 4 optimizer updates per rollout,
96 prompts x 8 answers per update (384 prompts per rollout), 569 always-correct questions removed (1532 kept), 4096-token budget with DAPO soft overlong
penalty (buffer 1024), reward = 0.9*answer + 0.1*format (format never satisfied, held-out format_accuracy 0.0) + overlong, temperature 1.0, grad clip 1.0
(never active; grad norm ~0.14). 240 optimizer steps planned (~5 min/step); TPU available until Sunday night (~19 h left).

## Prior runs (same model, held-out protocol: 601 questions, 4096 tokens, greedy? no: same decoding as protocol)
- Baseline: LR 1e-6 constant, KL 0.01, clip 0.2/0.2, sequence-mean-token-mean, 128 prompts x 5 answers per update, all 2101 questions, 160 steps.
  Held-out correct/601 at steps 0..160 by 20: 341,347,350,342,347,347,340,348,348 (truncated 158 -> 141).
  KL-to-reference (W&B reference/kl): 0.00065 (steps 1-20 avg) -> 0.00144 (121-160). PPO KL (behavior vs current) ~0.0009 constant; clip fraction ~0.2%;
  importance ratio mean 1.00001; entropy 0.446 -> 0.386; train answer acc 0.553 -> 0.575; truncation 23% -> 18.5%.
- Dynamic-sampling run (baseline + 2 rounds DS by total-reward variance): held-out 341,343,328,335,343 at 0..80; stopped at 96.

## v2 so far (steps 1-28)
Held-out: step 0 341 (158 truncated), step 20 350 (139 truncated).
Per-update PPO KL 0.00085-0.00093 on every update incl. the 4th update of each rollout (same as step 1 before any update) -> mismatch floor between
sampler and trainer numerics; clip fraction ~0.13% (high 0.04%, low 0.09%); grad norm 0.13-0.14 (one 0.25); sampled-token logp_mean -0.462 -> -0.480.
Difficulty-adjusted train accuracy (observed minus expected from baseline per-question pass rates, analysis/v2_signal.py):
rollout1 -0.025 (no update yet), 2 -0.009, 3 +0.007, 4 -0.006, 5 0.000, 6 +0.014, 7 +0.013. Paired questions seen in epoch 1 and again later (1156): 0.393 -> 0.409.
Truncation by rollout: 29.6, 32.8, 30.1, 30.2, 26.5, 25.9, 25.8%. Median wrong-answer length ~4000 -> ~3250-3550; correct ~950 stable.
Wrong answers hold 75% of all tokens (65% within mixed groups).

## My current reasoning (please challenge it)
1. Learning is happening (truncation, wrong-answer length, adjusted accuracy, held-out +9) so LR is not catastrophically small.
2. 3e-6 is 3x verl/EasyR1 Geo3K and DAPO's 1e-6, but those run many more updates; with Adam, drift ~ LR x steps; KL roughly ~ (step size)^2 for small moves,
   so 3e-6 should give KL-to-ref ~0.013 by step 160 vs baseline 0.0014 (healthy runs ~0.01-0.1).
3. Per-update metrics cannot resolve movement because of the ~9e-4 mismatch floor.
4. Plan: hold 3e-6 until the step-80 held-out eval; if flat (~350) and truncation stalls, resume from the step-80 checkpoint at 5e-6.

Data: analysis/baseline-passrates.json ({question_index: [correct, total]} from the baseline's first 40 rollouts, ~60 answers each),
analysis/v2-rollout-samples.json ([rollout_step, question_index, [[correct, completion_tokens] x 8]]), analysis/v2_signal.py.

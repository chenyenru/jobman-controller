# Correctness v2 (review-2 fixes) - real sampled completions vs a dtype-audited fp32 reference (2026-10-12 12:14-12:44)

Code: dev-opt3 = branch 6bd23eb (model 5f74141c1f2b, runner 19df8050b699, sampler 7959a2970564, runtime 277aa481fd36,
tracking 042cfd9fc770). Per host: 8 completions sampled by the production rollout (T=1, 4096 tokens); row a = longest,
row b = shortest. Buckets (global): a 5120, b 3072 (b_next 4096), mb2 5120. Reference audit: vision attention, vision
merger and decoder layer outputs all float32 during the Ref trace (dense f32 vision attention, f32 pixels, f32
param_dtype, highest precision). bf16 variants use QWEN3VL_LOGITS_F32=1 unless noted. Advantages a=+1.0, b=-0.7.

## Logps, mean |d| per token vs fp32 (16 rows, 31,177 tokens)
| | pooled | per-row range |
|---|---|---|
| mb1 (f32 logits) | 0.0069 | 0.0025-0.0086 |
| mb2 (f32 logits) | 0.0070 | 0.0020-0.0089 (mb2/mb1 per row: median 1.03, range 0.74-1.37) |
| mb1, bf16 logits (production today) | ~0.011 | 0.0035-0.0137 |
| rollout sampler with f32 logits (behaviour logps; today's production sampler uses bf16 logits) | 0.0072 | 0.0019-0.0090 |
| sampler vs mb1 (what the importance ratio sees) | 0.0089 | 0.0028-0.0116 |
| row b at bucket 4096 vs 3072 (direct) | - | 0.0029-0.0085 (same size as bf16-vs-fp32) |
Worst single token in these 16 rows <= 0.58 nats (a 384-row training step shows wider tails: update-1 ratio extremes
0.024 / 2.53, analysis/c4). Long rows have larger errors.

## Gradients (global, 16 rows)
| | 'ratio 1' (old = the same config's logps_step output) | old = sampler logps |
|---|---|---|
| mb1 vs fp32: rel / cosine / norm ratio | 0.788 / 0.691 / 1.004 | 0.792 / 0.710 / 1.071 |
| mb2 vs fp32 | 0.495 / 0.869 / 0.864 | 0.584 / 0.817 / 0.909 |
| mb2 vs mb1 (direct) | 0.681 / 0.742 / 0.861 | 0.686 / 0.737 / 0.849 |
| row b at bucket 4096 vs 3072, direct | 0.079 / 0.997 / 0.977 | - |
| clip fraction ref / mb1 / mb2 | 0 / 1.3e-4 / 1.9e-4 | 1.9e-4 / 4.8e-4 / 4.8e-4 |

## Reading
- C1 as written (per-row mean <= 0.005) FAILS for the existing production numerics (mb1 pooled 0.0069 on real long
  completions); the threshold was calibrated on short synthetic text. Relative to the mb1 baseline, mb2 is equal
  (pooled 1.01x). f32 logits reduce the error of today's production numerics by ~35%.
- C2: mb2's gradient is closer to fp32 (cos 0.87) than mb1's (0.69). C3: padding is inert relative to bf16 noise
  (direct gradient cos 0.997; direct logp diff equal to the bf16 noise level).
- Clipping is negligible (<= 5e-4 of tokens). Note: in the bf16 'ratio 1' runs the grad program's forward disagrees
  with the separately compiled logps_step forward by ratio 0.76-1.51 (mb1) / 0.71-1.86 (mb2) on identical inputs (Ref:
  0.99998-1.00003): bf16 program-to-program noise of up to ~0.6 nats on single tokens, the floor for sampler-vs-trainer.
- New pre-existing finding: for this batch the bf16 trainer's gradient direction is only cos ~0.69-0.87 to fp32, and
  two bf16 programs (mb1, mb2) differ from each other by cos 0.74. Per-token logps agree to <0.01 nats, but the GRPO
  gradient (a small difference of +/- advantage terms over 31k tokens) amplifies that rounding. Not a regression.

## Independent fp32 check: HF transformers (PyTorch CPU, fp32, eager attention), same rows (hf_check.py, worker 7)
Prompt ids identical to ours for both ranks.
| row | n | our fp32 Ref vs HF: mean / p99 / max | mb1 vs HF (mean) | mb2 vs HF | sampler vs HF |
|---|---|---|---|---|---|
| rank 3 a | 4096 | 0.00038 / 0.0064 / 0.027 | 0.0086 | 0.0091 | 0.0084 |
| rank 3 b | 1962 | 0.00036 / 0.0064 / 0.032 | 0.0087 | 0.0085 | 0.0089 |
| rank 1 a | 435 | 0.00000 / 0.0001 / 0.0002 | 0.0025 | 0.0020 | 0.0019 |
| rank 1 b | 318 | 0.00000 / 0.0001 / 0.0001 | 0.0028 | 0.0029 | 0.0033 |
=> our fp32 implementation (incl. positions/masks over 4096-token completions, vision) agrees with HF; all remaining
differences of the bf16 paths are bf16 arithmetic. The reference is validated independently.

## C5: the synthetic repeated-text outliers, independent check (synth/, worker 7 CPU)
Row: analysis/correctness rank 4 row 0 (question repeated to 1500 tokens). Logp at the earlier outlier positions:
| pos | HF fp32 | our earlier reference (fp32 params, bf16 vision boundary) | our bf16 | HF bf16 |
|---|---|---|---|---|
| 230 | -14.804 | -14.745 | -4.808 | -11.825 |
| 670 | -7.493 | -7.543 | -0.781 | -7.842 |
| 362 | -3.929 | -3.985 | -8.160 | -0.018 |
| 1022 | -0.015 | -0.015 | -2.934 | -0.010 |
| 406 | -3.427 | -3.485 | -6.315 | -12.447 |
| 978 | -0.000 | -0.000 | -2.704 | -0.157 |
Both fp32 implementations agree (<= 0.06); both bf16 implementations miss by several nats at these positions, in different
directions. Not a near-tie (HF fp32 top-1 margins up to 9 logits): bf16 rounding of q/k/activations over a long repeated
phrase. Inherent to bf16 inference of this model on repetitive text, not a defect in our implementation. Real sampled
completions showed no such tokens (worst 0.58 nats).

Raw outputs: hf-check-raw.log, synth/hf-synth-fp32-raw.log, synth/hf-synth-bf16-raw.log, synth/synth-rank4.json.

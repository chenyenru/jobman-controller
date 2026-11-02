# Gemma 4 behavior scoring (tier 2): log-likelihood of the T=1 behavior samples under every checkpoint

Requested by the user on 2026-10-16: "queue tier 2 on the tpus since behavioral sampling is now done". Tier 2 = metrics that need only
the likelihood of existing rollouts under checkpoints (no new generation).

- **Jobman experiment:** `gemma4-behavior-scoring-east5-20261016`; controller unit `gemma4-behavior-scoring-east5-20261016.service`.
- **Inputs:** the 20 completed sample sets of `gemma4-behavior-sampling-east5-20261009` (7 checkpoints; RL checkpoints under std and
  RL prompts; 200 questions x 8 samples each), by exact object + generation + sha256 (`manifest/rollouts-index.json`).
- **Scorers (7):** base, SFT s80, SFT s160, SFT s233, SFT80->RL s153, SFT160->RL s73, RL-Zero s233 (all in rebecca_east5; `sources/`).
- **Method:** for each sample, sequence = its stored prompt + completion tokens + stop token (when it stopped); log P_scorer of every
  completion token from the upstream `MaxEngine.prefill(..., return_prompt_logp=True)` (no engine/model changes), padded to buckets
  1024/2048/4096/8192. The generator's own sampling log-probs are stored alongside, so KL(generator || scorer) on the generator's own
  samples = mean(log p_gen - log p_scorer).
- **Priority:** phase 0 base on all 20 sets (KL to base); phase 1 each scorer on its own sets (diagonal); phase 2 the rest (matrix).
- **Self-check:** each scorer's first launch scores 8 of its own samples and must reproduce the saved sampling log-probs
  (mean |diff| <= 0.05 nats/token, corr >= 0.99), else launches stop.
- **Placement:** us-east5 rebecca v5p only (v5p-16 ep4 tp2 fsdp1, v5p-32 fsdp2, v5p-64 fsdp4; per_device_batch_size 0.5). v6e excluded
  (8,192-token prefill logits + log-softmax ~17 GB on 32 GB chips). One placement per topology (AGENTS.md).
- **Outputs:** `gs://rebecca_east5/afterpretraining/evaluations/gemma4-behavior-scoring-east5-20261016/<manifest16>/scores/<scorer>/<set>/q<start>/`
  create-once npz (logp, saved, offsets, per-sample sums) + local result refs; `summary.json` per scorer x set.
- **W&B:** entity `yec01764`, project `gemma4-behavior-scoring`, one run per worker `scoring-<scorer>-<accelerator>-<session>`.
- **Not in v1 (pending design choices):** held-out reasoning NLL (reference solutions), memorization gap (needs held-out teacher
  traces), off-target NLL (general-text corpus).
- Cloned from the sampling run (controller, remote agent, staging, claims, recovery incl. the 2026-10-15 inactive-recheck fix).

## Log

- 2026-10-16 03:4x: v1 launches failed MaxText config validation (per_device_batch_size 0.5 x max_target_length 8200 not divisible by
  num_vocab_tiling 16). Fixed in the worker (max_target_length 8224) -> manifest v2 (eb2c2b9b…); v1 produced no outputs.
- 04:05: base self-check passed (8 own samples, 10,531 tokens: mean |diff| 0.032 nats/token, corr 0.9997, bias -0.002). Scoring started.
- 04:55: throughput 6.2k tokens/s on two v5p slices: with 4-question leases (~15 s) workers idled about half the time between controller
  cycles. Lease size 16 (`JOB_QUESTIONS`, also applied to running workers); controller code_sha e6ed04a3…, preflight 7/7. Results unaffected.
- 06:0x (user: "do 1, 2 and 3, 4"): utilization was ~73% busy and ~1% of peak compute (one sequence per prefill, blocking fetch, 69%
  real positions). v3 (manifest 30e600e3…): (1) 64-question leases; (2) pipelined dispatch, up to 4 prefills queued; (3) buckets
  1024/1536/2048/3072/4096/6144/8192; (4) each v5p host as an independent single-host worker (ep2 x tp2), one canary part per
  topology first; a canary failure disables single-host mode for that topology and falls back to the whole slice (never stranded).
  Workers on an older manifest or layout finish their lease, drain and relaunch on the current version. Self-check once per scorer
  per manifest version. Backups `*.before-v3`; preflight 7/7.
- 06:13: the v3 controller rejected the two in-flight v2 leases (result check compared against the newest manifest; bare assert, so
  the error was empty). Fixed: a lease is checked against the manifest its worker was launched with, which must be a recorded version
  of this experiment (`known_manifests()`). Both leases collected; code_sha 1d3bba40…

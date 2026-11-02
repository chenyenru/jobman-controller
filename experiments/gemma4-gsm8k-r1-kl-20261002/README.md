# gemma4-gsm8k-r1-kl-20261002

The user asked for the KL divergence of base `google/gemma-4-26B-A4B` (rev 24548b62) from two GSM8K demonstration sources, run on the user-selected
`rebecca-jobman-europe-west4-v6e8-extra--r2e25837e0d69b1c094f8` (europe-west4-a, v6e-8; the request named it twice):

1. DeepSeek-R1 synthetic chain of thought: the `reasoning_solution` column of `camel-ai/gsm8k_distilled@8bcb246`.
2. Human-written GSM8K reference solution: the `groud_truth_solution` column of the same rows. Calculator annotations and the appended `\boxed{}` are kept as-is.

**Measurement.** Each row is teacher-forced through the SFT chat rendering (`chat_template.jinja` sha 6dff0dcb):
`<bos><|turn>user\n{problem}<turn|>\n<|turn>model\n{completion}<turn|>`. Scoring uses MaxText prefill `prompt_logp`, with fp32 logits.
Only the completion and the closing `<turn|>` are scored. The data distribution's own log-probs are unavailable (R1 671B; human text has none), so the reported quantity is
E_data[-log p_base] per token = KL(p_data‖p_base) + H(p_data). That is the forward-KL estimate up to the data entropy, and an upper bound on per-token KL.
For R1 the thinking segment (through `</think>`) and the post-think answer are also split out.

- Protocol: `protocol.json`. The hash is recorded in W&B and in `summary.json`. The data manifest is `data/manifest.json`.
- Checkpoint (region-local): `gs://rebecca_europe_west4/afterpretraining/gemma4-26b-a4b/base-maxtext-24548b62-eager-west4-v1/0/items`
- Runtime: the pinned MaxText cc79eb8 bundle, restored from `rebecca_europe_west4`. Topology is EP4×TP2, batch 1, prefill buckets 256…6144.
- Outputs: 234 shards of 64 rows. Per-token log-probs are stored as `.npy` and per-row sums as `.jsonl`. They upload create-once to
  `gs://rebecca_europe_west4/afterpretraining/evaluations/gemma4-gsm8k-r1-kl-20261002/<protocol_hash[:16]>/`. The controller copies per-row summaries to `collected/`.
- W&B: entity yec01764, project `gemma4-gsm8k-r1-kl`. The URL is in `state.json`/`summary.json`.
- No model checkpoints are produced, so there is no HF publication.
- Supervisor: user unit `gemma4-gsm8k-r1-kl-20261002.service`, which runs `controller.py`. State is in `state.json` and the log in `controller.log`. The TPU-side wrapper log and status are
  `run/worker.log` and `run/worker.status.json`.
- Recovery: unlimited retries. Failures are counted per TPU instance id and reset on collected progress. Shards already collected are skipped on relaunch.

**Capacity authorization (2026-10-02).** The user permits running on the europe-west4 v6e-8 requested through Jobman, including any
replacement TPU with a different name (see `authorization.json`). `controller.py` follows the recovery journal's old→new chain from the original TPU.

**Multi-placement (2026-10-02 22:30Z).** The user added `rebecca-jobman-olmo3-v6e8-retry4-east5b-rb4bb3c2e16f041b1dd79` (us-east5-b, exact name) and the europe-west4 v6e-16
(Jobman request `…v6e16-extra-r3a4ed562174611cf564e`, following renames). Each placement uses only its own region's resources:
- Checkpoint: europe-west4 uses `…/base-maxtext-24548b62-eager-west4-v1`; us-east5 uses `gs://rebecca_east5/…/base-maxtext-24548b62-eager-validated-v1`. Both copies come from the same `to_maxtext` eager-safetensors conversion command at MaxText cc79eb8.
- Runtime: the west4 bundle in europe-west4. In us-east5 it is rebuilt from controller-staged sources with version and attention-hash verification (`east_stage.py` / `bootstrap_east.py`).
- Outputs: written to that region's own bucket.

Shard distribution:
- At most one active placement per topology. The two v6e-8s never run at once.
- Single-host placements get a dynamic 2-shard queue.
- The v6e-16 (4 hosts, fsdp2×ep4×tp2) gets a static list from the long end of the remaining work.

Parity check: each new TPU instance first re-scores `human_reference/0000` and must match the collected copy within 0.01 nats/token, or that placement is stopped.

Protocol hash: the semantic protocol hash replaced the earlier execution-specific hash `c1d7e212…`, which covers the 146 shards collected on the first west4 v6e-8. Each shard's `done.json` now records its execution details: placement, checkpoint, topology and versions. W&B runs are per placement, grouped as `gemma4-gsm8k-r1-kl-20261002`.

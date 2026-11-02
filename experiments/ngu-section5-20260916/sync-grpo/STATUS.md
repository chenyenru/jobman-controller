# Synchronous GRPO status

Production launched from verified optimizer step 2 on the original v6e-8. Both updates are preserved; no step-zero reset. Step 2 has finite gradients (norm 0.22466), nonzero parameter change (norm 0.04266), a verified fresh-process full-state restore (Adam count 2), and a checksum-verified Europe-west4 backup. The regional download/restore path was also tested with checkpoint 1.

Prefix caching is disabled after a later batch exposed first-token probability outliers. The replacement batch passed on 128 completions / 83582 tokens: mean absolute logprob difference 0.01293, maximum first-token difference 0.2592. The suspect batch was preserved and never applied. Runtime probability guards remain enforced before every optimizer update.

Protocol: d04e14dee8462e5af2af088ba318d1a1bbde861cdc572b05cc26ec4121ecceef.
Checkpoint: gs://rebecca_europe_west4/ngu-sync-grpo/qwen3-4b-base-deepscaler-sync-grpo-20260917/step-00002/COMMITTED.json
Checkpoint manifest SHA256: 42d3b03c6673370eec1c0f1a1f44411f720441bb27f321cdfa33b9caf2149319

Tracked worker unit: ngu-sync-grpo-production-20260917.service.
Persistent controller: ngu-sync-grpo-controller-20260917.service (45-second checks, at most two retries per committed step for confirmed transient failures on the same exact host). Unknown errors and replacement hosts fail closed for further diagnosis. The control-board observer records actual phase and committed optimizer progress.

Regional backups exclude generated text and per-token probabilities following automatic approval review's rejection of an additional diagnostic archive. Raw diagnostics are retained in verified local compressed archives; the specific response-upload question remains pending and does not block checkpoint-only training recovery.

## 2026-09-25: sampling metrics

The broker (`east5-v6e32-20260919/broker.py`) now logs the outcome of every group scanned to fill a batch, including the all-correct and all-wrong groups the 0<hits<16 filter drops. The new W&B keys are `sampling/scanned_groups`, `sampling/{all_correct,all_wrong,mixed}_groups`, the matching `_fraction` keys, and `sampling/solve_rate` (correct/total over all scanned completions). They are also saved in each step's `accepted-batch.json` and committed `update` record.
Logging only: batch selection, training and checkpoints are unchanged. They take effect at the next launch or recovery; steps up to 62 cannot be backfilled because their rollouts were kept only on deleted TPU disks. Backup: `broker.before-sampling-metrics.py`. Tests: `test_multihost.py`.

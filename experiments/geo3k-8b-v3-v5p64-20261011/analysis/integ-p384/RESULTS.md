# Real-trainer run: CB + rollout prompt width 384 + buckets [1024,1536,3072,4096,4480] (2026-10-12 23:54 - 10-13 00:25 UTC)
Code: dev-opt4 3286a8b staged files (CB ring = prompt + max_new = 4480; tail diagnostics; runner eval-width override,
eval skipped by the harness). Flags: integ-cb set + --set rollout.prompt_length=384 training.sequence_buckets=[1024,1536,
3072,4096,4480] training.max_sequence_length=4480 (completion_micro_batch_size=2). try1/ = config validation failure
(final bucket must equal max_sequence_length). Real prompts <= 350 (train) / 345 (test) tokens (analysis/pad-sim).
Bucket costs (analysis/bucket-bench, mb2, sequential bench with a ~2.2 GiB/bucket leak; small buckets reliable):
1024 0.48, 1536 0.56, 2048 0.86, 2560 1.06, 3072 0.83, 3584 1.14, 4096 1.06, 4480 1.16, 4608 1.22 s (5120 1.86, distorted).

Step 2 (warm), rank-0 timestamps (events-1.log):
| | attempt7 (production) | integ-cb (CB, prompt 1024) | this run (CB, prompt 384) |
|---|---|---|---|
| rollout, slowest host local_rollout_sec | 313.4 s | 244.2 s | 220.2 s |
| hbm-before-rollout -> all hosts done | - | 245.6 s | 223.0 s |
| warm optimizer update (gaps) | 47.9-52.1 s | 50.0-51.3 s | 43.2-45.1 s |
| rollout done -> step done (4 updates, sync) | ~221 s | 228.5 s | 200.6 s |
| step wall | 547.8 s | 474.1 s | 423.5 s |
| bucket efficiency rank 0 (step 2) | 0.63 | 0.63 | 0.75 |
| peak HBM | 79.8 GiB | 79.77 GiB | 81.82 GiB |
Per-host local_rollout_sec step 2: 175.4-220.2 s. Step 2 buckets {1024:22, 1536:16, 3072:35, 4096:20, 4480:99}.
update_check ratio mean 0.99998-1.000024; min 0.0096-0.275; max 2.13-13.50 (update 4 of step 1: 13.50, the largest
single-token ratio seen so far; attempt7 max 7.00, integ-cb 5.15) -> C4 spread to be measured at prompt 384 too.
All 8 updates finite. Only the benign tpu_driver log-permission messages.

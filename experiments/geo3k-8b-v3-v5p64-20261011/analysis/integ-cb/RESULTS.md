# Real-trainer run with continuous batching (2026-10-12 22:33-23:04 UTC, dev-opt4 00a9136 staged files)

Same harness and flags as integ-timing attempt7-full-candidate (production flags, mb2, no W&B/ckpt/eval) +
QWEN3VL_DECODE_CB_SLOTS=128 ADMIT=16 SEGMENT=32 MIN_SLOTS=32. 2 rollout steps, 8 optimizer updates, all 8 hosts.
Logs: run-<worker>.log, events-<worker>.log, micro-timing-*.jsonl. Only benign tpu_driver log-permission messages
(also present in attempt7).

| | attempt7 (production) | CB (this run) |
|---|---|---|
| rollout step 2, per host (local_rollout_sec) | 241-313 s | 184.7-244.2 s |
| rollout step 2, slowest host (gates) | 313.4 s | 244.2 s (-22%) |
| rollout step 2 wall, hbm-before-rollout -> step done | 547.8 s | 474.1 s (-13.5%) |
| warm optimizer update | 47.9-52.1 s | 50.0-51.3 s |
| rollout step 1 (cold, compiles) | (pairs 168 s ...) | 311-351 s per host |
| update_check ratio mean | 0.999983-1.000012 | 0.999985-1.000032 |
| ratio min / max per update | 0.026-0.243 / 1.97-7.00 | 0.049-0.315 / 2.08-5.15 |
| peak HBM | 79.8 GiB | 79.77 GiB (training peak; rollout pool fits) |

CB stats step 2 (warm): 24 admissions, prefill 26.1-28.7 s per host, decode 150-210 s for 8,543-11,103 steps
(the host with the most steps, 11,103, is the slowest: its last admitted rows ran long).
All updates finite (per-update gate). Same prompts as attempt7 (same data order/seeds); samples differ (numerics), so
per-step comparisons are statistical, not paired.

Corrected per review 6 (Fable): earlier draft mixed continuous_decode_done elapsed (179.6-237.5 s) with attempt7's
local_rollout_sec. Max-over-hosts wall: 549.6 -> 477.1 s (-13.2%).

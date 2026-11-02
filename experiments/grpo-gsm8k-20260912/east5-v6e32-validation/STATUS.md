# Gemma GRPO v6e-32 failure and correction

r3 (`mg9g7yta`) failed on all eight workers before any optimizer update.
The raw actor/vLLM log-probability comparison measured mean6.457,p99 15.630,max18.262 nats and saved completions were gibberish.

Confirmed layout defect: transfer fused the MoE gate/up weights in per-TP chunks, but the pinned expert-parallel kernel gathers the complete MLP dimension and splits at its global midpoint. The old native-loader-equivalence test did not cover the consuming EP kernel.

Correction: global gate/up halves and matching global MLP padding for the smoke's EP kernel; retain per-shard packing for TP-only kernels. Fifteen focused transfer/parity tests passed, including a consumer computation and old-layout negative control. Thresholds, checkpoint, topology, batch sizes and generation budget are unchanged. Per-token diagnostics and the actual adapter configuration will now be saved.

Prepared job: `gemma4-base-grpo-v6e32-auto-smoke-20260916-east5-r4`. Fully resolved recipe and source hashes are recorded in `protocol.json` and `launch-manifest.json`. Not dispatched.

Retry preflight observed exact cloud ID7790820897783500414 in DELETING state (`r4-capacity-check.json`); no new process or placement was started. The existing claim and single-use dispatch fence remain preserved. Controller is NEEDS_ATTENTION. A future placement requires fresh identity, exclusive ownership and all-worker/device idle checks; a replacement must also retire the prior claim using conclusive evidence.

Full-model parity, reward/reference/backward, one optimizer update, and after-update parity remain unverified. Production has not started.

Additional kernel audit completed: `../kernel-settings-audit-20260916/REPORT.md`. Prepared r4 now includes actor-equivalent routing, actual kernel/backend guards, backward-tile validation and full-completion parity. No dispatch or TPU pass is implied.

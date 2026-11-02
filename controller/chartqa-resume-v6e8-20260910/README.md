# ChartQA v6e-8 GRPO resume check

This is a two-stage, four-update test of the normal Qwen3-VL GRPO path.

1. Stage 1 runs two updates and writes full-state checkpoints after each one.
2. Verify checkpoint 2 is complete before starting stage 2.
3. Stage 2 restores checkpoint 2 and runs updates 3 and 4.
4. Success requires the exact restore marker, finite/nonzero GRPO metrics, and
   a new complete checkpoint at update 4.

The fixed recipe uses eight ChartQA prompts, four generations per prompt,
128-token completions, rollout batch 8, completion microbatch 2, and mesh
`[1, 8]`. Dataset shuffle seed 0 and the restored rollout counter preserve the
prompt stream across the restart.

Do not start stage 2 merely because a checkpoint directory exists. Validate
the Orbax commit and restored update/rollout counters first.

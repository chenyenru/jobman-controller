Review a change for correctness bugs only (no style). Read-only; do not modify files. Report concrete defects with file:line, a failure scenario, and a suggested fix; say explicitly if you find none.

Context: Qwen3-VL-8B GRPO on a TPU v5p-64 (8 JAX processes, SPMD training; every host must use identical shapes and identical collective call sequences). A baseline experiment (/home/rebecca/geo3k-8b-v5p64-20261009) ran without dynamic sampling. This new experiment (/home/rebecca/geo3k-8b-ds-v5p64-20261010) adds fixed-budget dynamic sampling:
- config rollout.dynamic_sampling_rounds=2: each host draws 2*64 prompts per rollout, generates 5 completions each (640), scores them, keeps exactly 64 groups: groups whose TOTAL reward is not constant (in generation order) first, shortfall filled with the earliest zero-variance groups, kept groups sorted back into original order. Training then proceeds unchanged on 64 groups (320 completions) per host.
- W&B gets dynamic_sampling/* metrics computed over all generated completions.
- Resume: prompts_to_skip = restored_rollout_step * 128.
- The experiment directory is a clone of the baseline (supervisor, launcher, entry, wrapper) with 160 optimizer steps and an 80-batch data order (train_entry.py maps 512-prompt data batches onto hosts; the runner consumes two data batches per rollout).

Files: source/qwen3vl/grpo/dynamic_sampling.py (new), ds-runner.diff (runner.py vs baseline), ds-config.diff, source/tests/dynamic_sampling_test.py, ds-experiment-files.diff (experiment scripts vs baseline), protocol-train.json, config-train.yaml, train_entry.py. Full runner: source/qwen3vl/grpo/runner.py.

Check in particular:
1. Every per-completion and per-prompt array used after selection is subset consistently (look at all uses after the selection block in runner.py, including logging, metrics payload, build_exact_trajectory inputs, behavior logprobs, VERO/geo3k vision-cap code paths, sample dumps). Any variable still holding 640/128-length data afterwards is a bug.
2. Cross-host consistency: payload keys and shapes passed to gather_wandb_metrics, generate_in_chunks split counts, anything that could diverge between hosts.
3. Data order/resume determinism with train_entry.py's create_dataset (BATCHES=80) and the runner's draw of GENERATED_PROMPTS per rollout; the epoch/max_steps check.
4. Supervisor/launcher clone: anything still pointing at the baseline experiment, its GCS prefix, unit name, pgrep patterns, totals (160), completion verification.
5. Whether rollout_out subsetting (subset_rollout_output) can silently mis-handle any field of Qwen3VLRolloutOutput.

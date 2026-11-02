# Read-only code review, 2026-10-21: Gemma 4 PostTraining9.8k eval + RLVR changes

You are reviewing code changes made over the last day. **Do not modify, run, stage or launch anything.** No TPU,
Cloud Storage, Jobman, systemd or W&B actions, and no network. Do not read credential files (~/.netrc, *.env, keys).
Report findings only. Rank each finding as **blocking** (wrong results or broken recovery), **should-fix**, or **nit**.
For each, give file:line, the concrete failure scenario, and a suggested fix. Say explicitly what you verified as correct.

## Scope (diffs are in this directory)

1. **Eval runner/supervisor**, repo `/home/rebecca/repo/sft-rl-code-gemma4-pt98k-eval`, branch
   `gemma4-posttraining98k-sft-eval`, commits `6ac311a^..882e294`, in `eval-branch-6ac311a^..882e294.diff`.
   Code lives in `experiments/gemma4-26b-a4b/posttraining98k-sft/eval/`: `supervisor.py`, `runner.py`, `protocol.py`,
   `score.py`, `jobman_ops.py`, `tests/`, and `manifest-v4..v8.json`. The commits cover:
   - HBM logging and batch-specific OOM disables;
   - guarded-layout probes, then a same-hardware control (`49e513d`, manifest v8), and probe-slice drain/re-claim (`e52ff42`);
   - the disclosed post-hoc turn-cut sensitivity score (`e5b652e`, manifest v6);
   - decode batches within validated KV loads (manifest v4) and the v6e-32 layout (manifest v5/v7);
   - optional `queue-order.json` (`05c32f5`), and preflight slot pins (`73cac9a`, `56a36a5`, `882e294`).
2. **MaxText fork**, `third_party/maxtext` (branch `sft-rl/gemma4-eval`), commits `e1ffe26d` (opt-in batch sharding of
   the decode-state KV cache, `inference_kv_cache_batch_axes`) and `db29bf3a` (no eager decode-batch cache on device 0;
   load the AR model under decode rules), in `maxtext-e1ffe26d^..db29bf3a.diff`.
   Claims to check: generation is unchanged and only memory changes. Parameter loading and prefill keep the default
   rules. The cache spec is `P(None, tensor, (fsdp, expert), None)`. Abstract templates leave no live full-size buffer.
3. **RLVR run A/B** (Gemma 4 GRPO β=0 continuation from the SFT), run dirs
   `/home/rebecca/grpo-gsm8k-20260912/pt98k-sft309-rlvr-beta0-20261020` and `.../pt98k-sft103-rlvr-beta0-20261020`, shared
   recipe dir `.../pt98k-rlvr-20261020` (README.md describes the recipe):
   - `rlvrA-layouts-kv16.diff`: vLLM uses 16-token KV blocks, so the block count was raised from 2,304 to 36,864. Check
     that the token capacity now covers 4 attention groups × 16 seqs × 8,448 tokens and that HBM is consistent.
   - `pt98k_reward.py` (no pre-change copy): it now strips a trailing `<turn|>`/`<|turn>`/`<eos>` before scoring, so
     the reward text matches the eval's scored text. Check correctness against the eval's `score.py`/`answers.py`
     semantics: last-`</think>` slicing, format_ok, and the 1.0 + 0.1 reward.
   - `rlvrA-controller-hardening.diff`: controller stop/exit-evidence hardening.
   - Check that run A and run B code files are identical where they should be, and that the data-order guard
     (`DATA_ORDER_GUARD`) and the restart-from-checkpoint logic are sound.
4. **Capacity reassignment scripts** (small; check safety: locking, assertions, backups, no capacity deletion):
   `/home/rebecca/gemma4-posttraining98k-sft-20261020/eval/{assign_v6e32_three_20261020,assign_east5_v6e8_20261021,lend_v6e32_three0_to_helper_20261021,return_v6e32_three0_to_eval_20261021,assign_sft_v6e32_to_eval_20261021,assign_r1_slices_to_eval_20261021}.py`.

## Context

- **Eval protocol:** manifest v7 rules, with v8 = v7 plus the control. Prompts, decoding (greedy), budgets, stops and
  scoring must be identical across layouts. Only memory and topology may differ.
- **Results so far:** SFT-618 scores 140/445 and base 43/445 on the held-out set. The v6e-32 probe failed 12/16
  first-32-token matches against v5p-64. The same-hardware control (unsplit cache, batch 16) matched the split-cache probe
  14/16, which met the threshold, so the v6e-32 layout was enabled.
  - Question to review: is that pass logic sound, and does it really isolate the cache change?
- **Project rules:** `/home/rebecca/AGENTS.md`. In particular: no Hugging Face publishing, no cross-region copies,
  minimal GCS Class A operations, and experiment semantics preserved.

Put your verdict first: blocking issues found, yes or no.

# Automatic MATH SFT evaluations

Authorized scope: Qwen3.5-35B-A3B SFT step934 and Gemma4-26B-A4B SFT step233, on compatible idle TPUs. No capacity purchase/creation, training preemption, or E4B evaluation.

## Services

`math-sft-autostart@qwen.service` and `math-sft-autostart@gemma.service` are persistent user services. Controller user linger is enabled. Each checks roughly once per minute; unavailable candidate cloud probes back off five minutes. Slow SSH/cloud observations can lengthen a cycle.

Each family has `status.json`, `job.json`, frozen `protocol.json`, controller `batches/`, per-attempt receipts and smoke evidence under `attempts/`, and final verified summary/generations/archive. W&B uses authenticated controller logging; only the required Hugging Face download token is sent to the exclusively claimed worker.

A READY TPU is not sufficient: exact topology, all devices idle, and ownership records are checked before claiming. A logical experiment has at most one active placement. Foreign reservations, native jobs, active claims, uncertain launch receipts and unknown cloud results prevent duplicate launch. Positive preemption evidence follows Jobman's two-observation and launch-age fencing requirements before replacement.

Staging installs the pinned runtime and downloads the exact HF revision. Prepared worker protocol must exactly match the frozen controller protocol before smoke inference. The production gate validates rendered native prompts, text/token roundtrip, completion-only slicing assertions, native stops, precision/topology, generation cap and independent Math-Verify scores. No accuracy threshold selects the smoke sample.

Completed production batches are copied and independently scored on the controller each polling cycle. Resume uses only these committed batches; outputs produced since the last successful sync may need recomputation. Smoke outputs are separate and rerun on each placement. Old Europe Qwen progress of 216 questions is not treated as recoverable; only newly cached outputs count in this continuation.

Setup/protocol/smoke failures stop automatic progression with BLOCKED status. Cloud/SSH observation errors retry without creating a second attempt. Pausing the experiment on the board prevents subsequent launches. Disable the corresponding systemd service to stop controller monitoring; this does not kill an active worker.

## Protocol disclosure

See each family's `protocol.json` for complete values and hashes. Both use the same frozen stratified 500 questions from EleutherAI/hendrycks_math test revision 21a5633873b6a120296cce3e2df9d5550074f4a3, zero-shot, sole user prompt/no system message, greedy one sample per problem, seed0, 2048 new / 2048 prefill / 4096 total tokens, BF16 weights/compute/unquantized KV, and Math-Verify 0.9.0 equivalence.

Qwen uses its original native assistant `<think>` prefix, EOS248044/248046, batch8 and EP8 on one v6e-8 worker. Gemma uses its native model turn with no explicit thinking prefix, EOS1/106, batch4 and EP4 on one v4-8 worker. Both use FSDP1/TP1 and MaxText cc79eb8b0172849875f9dd767946113dc9c40d28.

Continuation changes: versioned evaluator adds a separate smoke output directory and controller-side W&B; checkpoint/runtime paths move to an isolated task directory. Qwen Python is pinned to 3.12.14 (old Qwen run 3.12.13), matching the Gemma runtime. Sampling, prompts, numerical dependency versions, generation budgets and scoring are held fixed. These changes produce new explicit protocol hashes and W&B run IDs.

## Regression checklist

- Independent scorer process avoids OmegaConf/ANTLR dependency conflict.
- NOFILE65536 and unlimited MEMLOCK on worker systemd units.
- System worker services survive SSH logout.
- Task-local tmpfs outside /dev/shm avoids logind deleting download staging.
- Exact JetStream source revision installed; qwix0.1.8 pinned.
- Verify full native Qwen checkpoint file SHA256 manifest after HF download.
- No GCS transfer or object-list polling.
- Never overwrite an existing protocol or mix completion hashes.
- Preserve single-use launch receipts before submitting to systemd.
- Persist completed batches atomically with fsync before counting them recoverable.
- Controller requires disk headroom before new work; do not delete results to free space.

Validation: `python -m unittest -v test_launcher` uses mocks and temporary state, never live cloud commands.

## 2026-09-16 resume correction

Qwen's 56 saved generations were independently revalidated before recovery on a replacement v6e-8. The previous mismatching batch was not recovered, so its exact cause remains unresolved. The controller now durably saves raw batches before score verification, records parser/score disagreements separately, and permits generation/resume to continue with unchanged worker outputs and protocol. These batches are durable generation progress, not verified final scores. Finalization still refuses unresolved disagreements. Fifteen focused tests include raw-output preservation and rejection of unresolved final scores.

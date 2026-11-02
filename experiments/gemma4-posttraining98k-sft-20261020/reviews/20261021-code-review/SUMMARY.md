# Code review summary, 2026-10-21 (Codex gpt-6-astra xhigh + Fable, both read-only)

Full texts: `review-codex.log` (final answer at the end) and `review-fable.md`.

## Where they agree
- **v6e-32 control** (Codex blocking #1, Fable S1): it does not isolate the cache change. Control = unsplit cache at
  batch 16; probe = split cache at batch 32. It passed at the threshold (14/16) with opposing per-question flips.
  Fable reads the evidence as likely numerics: q4/q5 flip at token 1, which is prefill and untouched; the same 4
  questions differ from v5p in both v6e runs; 7/16 are identical over full length. Fix: run the split cache at batch 16
  vs the control (same batch), measure the v6e run-to-run floor, and correct the manifest's claim.
- **Restore path is unexercised / restore identity is estimated** (Codex should-fix #2, Fable S5). Run A's pending
  relaunch from checkpoint 45 is its first real restore.
- **Capacity scripts edit central config outside the board lock and don't check reservation owners** (Codex SF#3,
  Fable S6).
- **Reward swallows grader exceptions as 0** (Codex SF#5, Fable N9). **Stale "parameter loading" docstring** (both).

## Codex only
- **Blocking #2:** after a restore, the first rollout may sample from the SFT weights still loaded in vLLM. Startup sync
  is gated on num_test_batches > 0, and the ownership patch skips the generate-time sync. Partly confirmed: the restore
  hook checks only the optimizer step.
- **Blocking #3:** a same-name replacement TPU leaves recovery stuck.
- **Blocking #4:** failed peer stops are ignored and the attempt is dropped.
- **Blocking #5:** the controller ignores a Jobman pause and re-sets ACTIVE.
- **Should-fix:** DATA_ORDER_GUARD checks membership, not the exact multiset; held_units is not keyed by label; the
  control reference isn't bound to signature or hash; the preflight slot test can pass vacuously.

## Fable only
- **S2:** transient infrastructure failures permanently disable an unvalidated guarded layout.
- **S3:** bundle key includes evaluator.code_revision, so every manifest bump re-stages and re-runs host setup.
- **S4:** the RL reward text equals the eval's turn-cut text when token 105 fires. Document it and report the fraction.
- **S5 extra:** a DATA_ORDER_GUARD failure on restore becomes an endless retry loop. Surface it as a blocker.
- **N7:** checkpoint period 5 is about 80 min between durable saves vs the AGENTS.md 15-min target. Record the tradeoff.

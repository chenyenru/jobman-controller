# Fable review (read-only, model fable), 2026-10-21. Gemma 4 PostTraining9.8k eval + RLVR changes

Brief: REVIEW-BRIEF.md. This is the subagent's final report, transcribed. 451,745 tokens, 69 tool uses, ~17 min.

## 1. Verdict
**Blocking issues: NO.** Nothing found produces wrong results or breaks recovery.
- The MaxText fork leaves generation byte-identical for every layout except the opt-in v6e-32, where only sharding and
  numerics change.
- The RLVR KV and reward fixes are correct against the eval's semantics.
- Run A/B code is identical, and the capacity scripts are safe.
- The v6e-32 control is implemented as the manifest says, but it does **not** isolate the cache change (S1).

## 2. Findings
### Blocking
None.

### Should-fix
- **S1. The same-hardware control does not isolate the cache change; disclose it.** `supervisor.py:889-930`
  (`collect_control`), manifest-v8 `engine.layout_probe.control`.
  - The deciding comparison is control (cache unsplit, decode batch 16) vs probe (split, batch 32): two variables change.
  - The pass was met with zero margin (14/16). The two disagreements are early decode-step flips (q5 at token 2, q7 at
    token 3), exactly where an insert/cache-layout defect would first show.
  - Evidence for numerics: both v6e runs disagree with v5p-64 on the same four questions {2,4,5,7}; q4/q5 flip at token 1
    (prefill, untouched); 7/16 completions are identical over full length, including four at 8,192 tokens.
  - So the layout is very likely correct, but "decides the cache change" is overstated.
  - Fix: state in v8/README that the control also changed the decode batch, 16→32. To isolate, run one 16-question job
    with the split cache at batch 16 (pdbs 0.5 + `inference_kv_cache_batch_axes`) vs the control under the same rule,
    and/or one repeat of the probe config to measure the v6e run-to-run floor.
- **S2. Transient infrastructure failures permanently disable a guarded layout.** `supervisor.py:748-751` (and 743-745 for
  the control).
  - SSH-unreachable for 30 min, stale heartbeat, and collection lease mismatch all count as "failed before producing
    outputs" and pin the disable to the signature.
  - Fix: disable only on runner evidence (RESOURCE_EXHAUSTED, a tracked nonzero exit_code); treat unreachable, stale and
    collect errors as ordinary retryable placement failures.
- **S3. Bundle key includes `evaluator.code_revision`.** `supervisor.py:223-224`.
  - Every manifest bump re-copies the tar, re-extracts `src/<key>` and reruns `host_setup.sh`, and setup dirs accumulate.
  - Fix: key on files, maxtext/tunix commits, maxtext_file_sha256 and runtime only.
- **S4. RL reward text equals the eval's turn-cut text, not its primary text, whenever `<|turn>` fires.**
  `pt98k_reward.py:4-8, 42-53`; plan stop ids [1,105,106] vs eval stops [106,1].
  - Fix: document this, and report the fraction of rollouts that end at token 105.
- **S5. Restore-from-checkpoint is still unexercised, and a fast-forward mismatch becomes an unbounded retry loop.**
  `controller.py:106-112,140`; entry 288-295; tunix rl_learner 154, 400-407.
  - Both attempts started at step 0, so the pending relaunch from 45 is the first real restore.
  - Fix: detect `DATA_ORDER_GUARD` in failure_diagnosis and report it as a blocker. Take restore_step from the actual
    restored step in the worker log, not `restore_baseline()`'s prediction.
- **S6. Capacity scripts edit `central-recovery-20260920/config.json` outside the board lock.**
  - This happens in all six scripts, while RLVR `queue_gate()` edits the same file under the lock.
  - `assign_v6e32_three_20261020.py` is append-only, so an existing reservation naming another experiment would be kept.
  - Fix: do the config edit inside `request_lock`.

### Nits
- **N1** "Parameter loading keeps default rules" is stale since db29bf3a. Say "parameter shardings unchanged" (no parameter
  carries `cache_batch`).
- **N2** The supervisor docstring and some error strings still say manifest v5/v2.
- **N3** `probe_reference()` re-parses each tick, and `layout_status` could KeyError on an accelerator no longer in the
  manifest. Use `LAYOUTS.get` and cache.
- **N4** `turn_cut` re-runs graders even with no `<|turn>`. It uses a `tokenizers` decode vs transformers (disclosed).
- **N5** The preflight does live board/jobman calls inside the unit suite. Gate it on an env var.
- **N6** In `controller.py`, a failed `systemctl show` hides a dead unit; `stop()` doesn't catch a host-alias ValueError.
- **N7** `checkpoint_period=5` is about 80 min between durable saves vs AGENTS.md's ≤15 min target (256 GiB per save).
  Record the tradeoff in plan durability.
- **N8** The KV capacity check is warning-only, and `failure_diagnosis` doesn't surface `GRPO_KV_CAPACITY`.
- **N9** `pt98k_reward.py:119-122` swallows grader exceptions as reward 0. Count and log them.

## 3. Verified correct (summary)
- **MaxText fork:**
  - `_decode_rules` differs only in `cache_batch`. With empty batch axes, generate, annotations and load_params take
    byte-identical inputs, so the v5p-64 reference stays comparable.
  - Prefill runs under the default rules.
  - Cache spec resolves to `P(None, tensor, (fsdp, expert), None)`, measured at 3.57 GB vs 30.97 GB replicated.
  - The load-time AR cache is dropped, and checkpoint restore filters out `nnx.Cache`.
  - The abstract decode-state template leaves no live device-0 buffer.
- **Eval supervisor:**
  - Probe/control logic implements manifest v8 verbatim, with signature = layout + MaxText commit.
  - OOM disables are batch-specific.
  - Probe/control placements drain and never write to results or W&B.
  - turn_cut is correct and disclosed.
  - queue-order.json affects ordering only.
  - The compatible-manifest chain v4→v8 is consistent, and the preflight pins are correct.
- **RLVR A/B:**
  - KV arithmetic is correct (36,864 × 16 ≥ 540,672), and the attempt ran to step 49 without OOM.
  - Reward scored text, format_ok and correctness match the eval (answers.py sha fe6cb885 is identical everywhere).
  - All code files are byte-identical between A and B.
  - DATA_ORDER_GUARD is wired as designed.
  - The controller hardening is sound.
  - Run A is PENDING_CAPACITY after a preemption, and checkpoints 5..45 are committed.
- **Capacity scripts:** board edits run under the lock, with timestamped backups, holder assertions, validation and atomic
  replace. Nothing is deleted.

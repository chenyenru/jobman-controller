# Merge 2026-10-13 (staged, NOT applied) — continuous batching + rollout prompt width 384

User decisions (2026-10-13): keep held-out eval at prompt width 1024; stop optimizing; prepare the merge.
Built by stage.py (reproducible): staged/ mirrors the experiment dir; merge.diff = staged vs live.

## What changes
- source/: sampler.py, model.py, grpo/runtime.py, grpo/runner.py, rollout/qwen3vl_vanilla_rollout.py = dev-opt4 d3e4c91;
  new tests continuous_decode_test.py, continuous_runtime_test.py, prompt_width_test.py.
- config-train.yaml: rollout.prompt_length 1024 -> 384; training.max_sequence_length 5120 -> 4480;
  training.sequence_buckets [2048,3072,4096,5120] -> [1024,1536,3072,4096,4480]; rollout.cache_size stays 5120 (eval).
- launch_worker_train.sh: + QWEN3VL_DECODE_CB_SLOTS=128 ADMIT=16 SEGMENT=32 MIN_SLOTS=32; + QWEN3VL_EVAL_PROMPT_LEN=1024.
- test_preflight.py: pins the new buckets/prompt width/cache size and the two launcher exports.
- protocol-train.json: file_sha256 (8 source files + config/launcher/preflight), config_sha256, parent_manifest_sha256 =
  9b2d458caf58 (live), decoding.max_prompt_tokens {training_rollout 384, held_out_eval 1024}, decoding.continuous_batching,
  topology buckets/max length, source_patches.changes/note_2026_10_13, performance.note_2026_10_13,
  decision_record.optimization_2026_10_13. Final staged manifest sha ff6eb8c65afd (stage.py evidence.json; 93fed1e4ecce before the review-8 wording fixes).

## Tested code vs merged code
Staged hashes: sampler 444e75c36ea4, runner fcbe16408c79, runtime e6e66f267e28, model db7e7c96c612, rollout adapter
39076040c8f1 = exactly the files staged for integ-p384 (its logs contain admit_steps/by_pool), c4cb, c4p384 and
correctness3 (dev-opt4 3286a8b). 3286a8b..d3e4c91 adds only tests/prompt_width_test.py.

## Checks so far
- Preflight on staged files (overlay of live top-level files + staged): 13 passed.
- CPU suite (worker 7, dev-opt4 d3e4c91 == staged code): 419 passed, 6 failed, 12 skipped; all 6 failures pre-existing
  (in the branch-6bd23eb run: grpo_core restore mock, vero config parse, 2 mathvision data files, 2 vision_ownership
  stable_parity_math); grad_sharding_test alone: 3 passed; paged_decode_test not run (unused, multi-hour on CPU, as before).
  Logs: analysis/cb-cpu/merge-20261013-suite.log, merge-20261013-grad.log.
- Correctness (all PASS): correctness3 (C2, C3 old buckets), correctness3b (width 384 + buckets 1024/1536/4480),
  c4cb (C4 + CB vs grouped on every token), c4p384 (CB at width 384); see each RESULTS.md and evidence.json.
- Preflight on the final staged files: 13 passed.

## Review 7 (merge) findings and resolution
Fable (summary in session; GO for staging) and Codex (reviews/review7-merge-codex.log; conditional GO):
- open_items empty / evidence missing -> filled from evidence.json after all benches finished (manifest 93fed1e4ecce).
- decision log not reconciled -> two entries appended to decision-log-optimization.jsonl (backup: decision-log-optimization.before.jsonl).
- provenance text (integ-p384 sampler, 3286a8b..d3e4c91) -> corrected in NOTES and stage.py.
- decoding.sampling_seeds stale -> rewritten for continuous batching.
- source_patches.branch placeholder -> the commit is recorded here, not in the manifest (no post-commit restage).
- guard_v3.py dead W&B interpreter -> repointed to /home/rebecca/.venvs/wandb-guard (wandb 0.21.0); logp() returns
  (12, -0.447) for the last v3 run (backup guard_v3.before.py).
- watchers ignore TRAIN_EVAL_ALREADY_DONE on resume -> guard_v3.py and watch_eval.py accept both markers (backup watch_eval.before.py).
- coverage of buckets 1024/1536/4480 and real-image width inertness -> correctness3b (PASS).
- staged/source/.git copy -> excluded.
- launch_train.py checks only the manifest hash on workers -> recorded as open item; this merge sha-verifies all 13 files.

## Apply procedure (after checks + Fable/Codex review + user OK)
backup live files to analysis/pre-merge-20261013/; copy staged files over; re-run test_preflight.py in the experiment
dir; restage the 13 changed files to all 8 workers and sha256-verify each; commit the code + experiments/geo3k-v3/ copies
on branch geo3k-v3-opt-20261012 (push only with the user's OK); v3 stays PAUSED until the user says go.

## Applied (2026-10-13 02:19-02:21 UTC)
apply.py: backup analysis/pre-merge-20261013/; 13 staged files copied into the experiment dir (manifest ff6eb8c65afd);
test_preflight.py in the experiment dir 13 passed; restaged to all 8 workers, every file's sha256 verified (0 mismatches);
applied.json. Supervisor still paused, no controller error. Branch geo3k-v3-opt-20261012 commit 6767eb82bece (local,
NOT pushed; its qwen3vl/ and tests/ == source/). guard_v3.py and watch_eval.py fixed (not hashed). v3 PAUSED.

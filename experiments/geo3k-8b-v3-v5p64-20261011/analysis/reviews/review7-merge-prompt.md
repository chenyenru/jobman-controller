Review request (read-only; do not modify files or run anything on a TPU or the network; this VM has 15 GB RAM).

We are preparing to merge two optimizations into the production code of the paused GRPO experiment v3 (restart from
step 0 later, on the user's go). Experiment dir: /home/rebecca/geo3k-8b-v3-v5p64-20261011. The staged merge is
analysis/merge-20261013/staged/ (paths mirror the experiment dir), built by analysis/merge-20261013/stage.py; the full
diff vs the live files is analysis/merge-20261013/merge.diff; summary and checks: analysis/merge-20261013/NOTES.md.
Code = dev-opt4/source @ d3e4c91 (local git; earlier code reviews: analysis/reviews/review5-*, evidence reviews
review6-*). User decisions: continuous batching for training rollouts; held-out eval keeps prompt width 1024
(QWEN3VL_EVAL_PROMPT_LEN=1024) while training rollouts use rollout.prompt_length 384; stop optimizing.

Check: (1) the merge reproduces the tested configuration (analysis/integ-p384/extra.env + launch.sh = the last
real-trainer run; analysis/integ-cb for CB at width 1024) — any flag/setting/file that differs between what was tested
and what will run, including runner/eval paths the harness skipped (the harness no-ops the held-out eval: check the
QWEN3VL_EVAL_PROMPT_LEN path in runner.py and that the eval with prompt width 1024 still fits cache_size 5120, the
config validation, max_sequence_length 4480, and every consumer of rollout_prompt_len/max_seq_len/buckets);
(2) manifest consistency: every file_sha256 / config_sha256 / protocol-train.sha256 matches the staged files; nothing
the supervisor or preflight requires is missing or stale; (3) anything that could break recovery/resume, checkpoint
restore, the held-out evaluator, guard_v3.py/watch_eval.py expectations, or W&B metrics (e.g. training/sequence metrics,
rollout timing fields); (4) whether the recorded decisions and open items in the staged protocol-train.json are
accurate and complete. Pending checks (correctness3, c4cb, c4p384) are still running; their results will be added.
Report concrete defects first (file:line or diff hunk), then risks, then a go/no-go for staging. Be terse.

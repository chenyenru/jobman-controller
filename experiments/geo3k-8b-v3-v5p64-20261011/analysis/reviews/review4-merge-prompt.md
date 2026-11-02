Review request (read-only; do not modify files or run anything on a TPU or the network; this VM has 15 GB RAM).

We are about to merge optimization changes into the production code of a paused GRPO experiment and restart it from
step 0. Experiment dir: /home/rebecca/geo3k-8b-v3-v5p64-20261011. The staged merge is in analysis/merge-20261012/staged/
(paths mirror the experiment dir); the full diff vs the live files is analysis/merge-20261012/merge.diff.
The source changes equal branch geo3k-v3-opt-20261012 @ a1576a9 of /home/rebecca/repo/qwen3vl-tpu-geo3k-v3-opt
(earlier reviews of the code: analysis/reviews/review1-*; correctness evidence and reviews 2-3: analysis/reviews/,
analysis/GOAL.md). The launcher enables QWEN3VL_GC=update, QWEN3VL_GRAD_SHARDING=param, QWEN3VL_DECODE_GROUP=2,
QWEN3VL_ACTOR_VISION_MIN_PATCHES=1024, QWEN3VL_LOGITS_F32=1, disables the per-micro-step NaN probe, and the config sets
completion_micro_batch_size: 2. The supervisor (supervisor.py), launch_train.py, train_entry.py, train_worker.py and
test_preflight.py consume these files; protocol-train.json records hashes and decisions.

Check: (1) the merge reproduces exactly the tested configuration (analysis/integ-timing/extra.env "Full candidate" +
launch.sh of that harness) - any flag or setting that differs between what was timed/tested and what will run;
(2) manifest consistency: every file_sha256 entry / config_sha256 / protocol-train.sha256 matches the staged files;
nothing the supervisor or preflight requires is missing or stale; (3) anything in the launcher/config change that could
break recovery/resume, checkpoint restore (optimizer state layout with gradient sharding, mb2), the held-out evaluator,
or W&B metrics; (4) whether the recorded decisions/open items in protocol-train.json are accurate and complete.
Report concrete defects first (file:line or diff hunk), then risks, then a go/no-go for staging. Be terse.

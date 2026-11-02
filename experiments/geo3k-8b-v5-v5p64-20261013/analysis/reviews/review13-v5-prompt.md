Read-only review (review 13) of the v5 experiment /home/rebecca/geo3k-8b-v5-v5p64-20261013, cloned from the completed,
reviewed v4 experiment /home/rebecca/geo3k-8b-v4-v5p64-20261013 by clone_v5_experiment.py. The ONLY intended semantic
change is learning_rate 2e-6 -> 3e-6 (config-train.yaml, protocol training.training.lr, preflight pin). Everything else
must be v4 with names/paths substituted (v4 -> v5 experiment id, dirs, bucket prefix gs://rebecca_central1/qwen3vl-8b-geo3k-v5-v5p64-20261013,
guard_v5.py / unit geo3k-v5-guard-20261013, supervisor unit geo3k-8b-v5-v5p64-20261013-supervisor.service).
Check: (1) no executable reference to v4 paths/ids/bucket remains (historical text inside protocol comparison/decision_record is fine);
(2) the diff vs v4 is only the LR + substitutions; (3) the LR actually reaches the optimizer (trace config -> source/qwen3vl/grpo);
(4) a fresh start from step 0 with an empty bucket prefix works (no resume from v4 checkpoints); (5) control board
/home/rebecca/.local/state/jobman/control-board.yaml assigns rebecca-explicit-7d8a02f95418:0 only to v5 (backup: control-board.before-register.yaml);
(6) guard_v5.py points at v5. Do not modify anything. Answer GO or NO-GO with concrete file:line findings. Be brief.

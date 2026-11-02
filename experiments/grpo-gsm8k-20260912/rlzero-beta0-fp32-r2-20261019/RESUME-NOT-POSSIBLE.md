# r2 cannot resume (2026-10-26)

The user chose to strip step 40's optimizer_state to cut storage cost ("Strip r2 optimizer").
actor/40/model_params and _CHECKPOINT_METADATA remain (weights for evaluation). A restore from step 40 would fail on the
missing optimizer state; continuing r2 means restarting from the original starting state. Do not re-enable the r2 unit
expecting a resume. Log: checkpoint-deletions.jsonl.

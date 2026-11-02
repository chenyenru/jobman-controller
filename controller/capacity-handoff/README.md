# capacity_handoff

This tool moves Jobman capacity slots between experiments: the board assignment and the central capacity reservation,
together. It replaces the one-off `assign_*`/`lend_*`/`return_*` scripts, which the 2026-10-21 Codex and Fable reviews
flagged (`/home/rebecca/gemma4-posttraining98k-sft-20261020/reviews/20261021-code-review/`). Those scripts edited the
central config outside the board lock and didn't check the reservation owner.

    /home/rebecca/.venvs/jobman-v4/bin/python capacity_handoff.py move --to EXP --unit UNIT --from OLD_EXP \
        --note "User YYYY-MM-DD: '<quote>'" [--add-accelerator v6e-32] [--dry-run] RID [RID ...]
    /home/rebecca/.venvs/jobman-v4/bin/python capacity_handoff.py check [RID ...]
    /home/rebecca/.venvs/jobman-v4/bin/python capacity_handoff.py reconcile journal/<file>.journal.json

`move` does the following:
- Holds `request_lock`, the same lock the RLVR `queue_gate` holds for the central config, across both registries.
- Checks ownership in both registries.
- Refuses slots with an active claim from another experiment (override with `--allow-claimed`).
- Writes exclusive, unique backups and an intent journal to `journal/`.
- Writes both files atomically through unique temp files.
- Never touches capacity requests, queues or claims.

Tests: `pytest test_capacity_handoff.py` (8 tests). They only write temp copies.

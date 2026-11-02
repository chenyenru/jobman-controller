# Addendum (two more user decisions, folded into this change)
1. Retention: keep only the two newest restore-verified checkpoints per run (user: "Yes, latest two verified
   (Recommended)"; AGENTS.md default), plus latest 3, every 50th, final, pinned and the live attempt's resume point.
   controller.retention_plan (controller-v2.diff); test test_only_the_two_newest_verified_checkpoints_are_kept.
2. The OpenR1-Math SFT (gemma4-26b-a4b-openr1-math-sft-20261022, external supervisor
   gemma4-openr1-math-sft-supervisor.service, owner session local_734a918b) joins the pool at top priority:
   pool.json priority [SFT, A, B, C], runs.SFT (pool.json.diff). No RLVR controller code change: pool_choice,
   units_alive, read_intents, candidates' pool-claim exclusion and reserved_elsewhere already key off pool.json runs.
   Until the SFT writes pool-state/SFT.json it is not live (no intent) and A/B/C behave as before. Protocol sent to the
   SFT session (lock + intent schema). Test test_the_sft_outranks_the_rlvr_runs.
Questions: retention cap correctness (resume point, final, every-50th); any way the SFT's absence/staleness blocks A/B/C,
or its presence lets A/B/C double-claim; anything blocking.

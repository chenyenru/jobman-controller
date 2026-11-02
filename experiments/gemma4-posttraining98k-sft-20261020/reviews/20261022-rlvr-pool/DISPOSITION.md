# Pool review dispositions (2026-10-22 ~11:25 UTC)

Fable: "Blocking issues: no". Codex (review-codex.log): "Blocking issues: yes" (2 items). All fixes are in the shared
controller (identical in A/B/C); tests 85 per run dir pass.

| Finding | Disposition |
|---|---|
| Codex #1 / Fable #1, priority inversion (busy-but-READY slot, or a higher run's failed launch) | Fixed: pool_choice now follows the brief's rule. A lower run claims only when every live higher run is placed or not waiting. A higher run mid-launch, or one able to use any free unskipped slot, holds lower runs back; one that can use none does not. Tests: test_pool_busy_listed_slot_cannot_invert_priority, updated priority tests. |
| Codex #2 / Fable #4, orphan claim after a crash between STORE.claim and save | Fixed: with no attempt recorded, tick closes every active claim of the run. Workers start only after the attempt save, so none ran. Test: test_orphan_claim_without_an_attempt_is_closed. |
| Fable #2, resuming r2 on the v6e-64 while the pool owns it | Operational rule recorded in pool.json notes, r2's Jobman note and the README: hand the slot back with capacity_handoff.py before resuming r2. |
| Fable #3, own disable not lifted by a sibling's validation | Fixed: layouts_disabled ignores this run's own disable once the identical fingerprint is validated anywhere. Test extended. |
| Q5/Q6 (layout arithmetic, cross-topology data resume) | Both reviewers: no incompatibility; KV per attention rank 147,456 >= 135,168 (v5p-32) and 26,624 >= 25,344 (v6e-64); skipped prompts = 32 x train_steps on every layout. Memory fit and the first cross-topology restore remain unproven until they run (guarded). |

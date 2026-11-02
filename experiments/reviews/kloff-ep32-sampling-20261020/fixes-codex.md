# Fixes for the Codex review (2026-10-20 ~07:40 UTC)

All eight findings were checked against the code and confirmed. Backups `*.before-review` sit next to each changed file.

| # | Finding | Fix |
|---|---|---|
| 1 H | Borrow could fence the sibling's live claim while its chips look idle during staging | `kloff_priority.may_borrow(..., node_name)` never allows the node the sibling occupies or is staging on (`_placement`), and a missing node means no. `launch` never sends ABSENT for a sibling KL-off claim; until the sibling's own controller closes it, `placement_conflict` waits. |
| 2 H | Priority used plan layouts, ignoring `disabled_layouts` | `_accelerators()` subtracts the run's `disabled_layouts`, the same eligibility as launch selection. |
| 3 H | Hand-over "no new progress" compared with the high-water mark; attempts without `start_step` fell through to the just-updated step | Each attempt records `restore_step` = latest committed checkpoint <= high-water mark (`restore_baseline`). Hand-over is allowed only at `step <= restore_step` or exactly at a committed checkpoint. Attempts without `restore_step` use only the checkpoint path. |
| 4 M | Failed stop commands still released the placement | Hand-over requires every stop to return 0 and every worker to be observed inactive; otherwise it keeps the attempt and retries (`HANDOVER_STOP_RETRY`). |
| 5 M | Cross-site question allocation not atomic | `base_sampling_coord.allocation_lock()` (flock) covers selection and the persisted assignment in both sampling controllers. |
| 6 M | A dead controller's leases never expire | Leases from a site whose `state.json` is older than 30 min are ignored. Possible duplicate work, never lost work. |
| 7 M | Global completion wrote no global results | On completion each controller writes `results/combined/{combined-result-refs.json,combined-summary.json}` over both sites. A question done twice is counted once. |
| 8 M | A finished KL-off run blocked lending for the rest of the other's run | The helper's `yield_slot` treats a COMPLETED / TRAINING_COMPLETE KL-off run as needing no capacity. |

Tests: KL-off 17/17 and 18/18, Europe sampling 4/4, helper 4/4. Four controllers restarted; running code = disk. Training continued
(r1 step 118 on v5p-32, r2 step 6 on v5p-64).
Not fixed (Codex flagged as unknown): whether EP32 fits HBM and is numerically equivalent on real TPUs. Only a v6e-64 attempt can show that.

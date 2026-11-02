# Readiness audit — 2026-09-05 08:02 UTC

> Superseded permission/readiness notes, 15:30 UTC: the user has now granted
> both approvals, preserving a strict prohibition on cross-region GCS data.
> See `APPROVALS.md`. The original Geo3K producer is NOT_FOUND and Europe is
> CREATING, so earlier local checkpoint/preparation evidence does not prove
> surviving state. Source deployment was attempted conditionally and deferred
> before transfer; no optimizer checkpoint upload has occurred. Step-20 v4
> bounded validation has now passed. The full goal remains incomplete.

The full goal is **not achieved**. Independent validations continue, but
further production rollout is blocked on explicit user decisions. This is
not a request to stop or release any TPU.

| Requirement | Authoritative evidence | Verdict |
| --- | --- | --- |
| Keep only the four requested experiments | Live `control-board.yaml` parses to precisely Qwen Geo3K and OLMo 20/40/80 | Verified |
| Publish OLMo 20/40/80 as public HF models | Fresh anonymous Hub API calls returned `private=false` and each exact pinned SHA from `plan.json` | Verified |
| Download models directly from HF in other regions | v4 checkpoint preparation and eight Europe Geo3K worker manifests/logs were observed; no cross-region bucket relay was used | Verified for prepared workers, not all future reservations |
| Qwen3VL 2B vanilla-JAX GRPO on Geo3K | Actual two-step training, local full-state restore, eight-chip batched optimizer validation, and 2,101-row prompt audit passed | Bounded runtime proven on east5 v6e-8; full production batch remains running, 15-epoch run not started |
| OLMo step 20, AIME 2022–2025, seed 0 | Corrected east5 live evaluator and identity-checked local prediction cache: 56/3,840 records at 08:01; v4 PID 235251 live and compiling | East5 running; v4 final runtime validation incomplete |
| OLMo step 40, same protocol | Corrected east5 live evaluator and identity-checked local prediction cache: 48/3,840 records at 08:01; v4 exact 32-request bounded validation passed | East5 running; v4 bounded runtime verified |
| OLMo step 80, same protocol | Existing full completion manifest was previously inspected; pinned public model was freshly reverified | Kept complete; no duplicate run submitted |
| Reassign all available resources and make tasks runnable everywhere assigned | Registry assigns 44 managed slots: 26 Geo3K, 9 step-20, 9 step-40, 0 completed step-80. These are reservations, not 44 READY TPUs. Latest pool inventory found seven READY TPUs. Europe public artifacts and 32-chip collective passed, but private code is absent | Not achieved: all-topology task deployment and dispatch remain incomplete |
| Real Jobman task execution/recovery | Three east5 v6e-8 definitions parse and resolve scripts; preinstalled-source mode tests pass; definitions are not submitted and old supervisors were not reloaded | Prepared only; no claim of autonomous failover |
| Preserve TPUs and history | No TPU stop/delete performed in migration continuations; obsolete experiments archived; validation processes/artifacts preserved except specifically identified superseded workload processes | Preserved |

## Blocking decisions

1. Explicit permission for private Qwen training-source deployment to Europe's
   TPU-local disks, or a user-supplied authorized Europe-local source path.
   Anonymous GitHub access failed. Subsequent SSH identity/agent probing was
   rejected by auto-review. No keys were read or alternative credential route
   attempted. Do not bypass the rejection.
2. Explicit permission to upload full private Geo3K model/optimizer checkpoints
   to `gs://rebecca_east5` for same-region recovery. Region and private IAM were
   checked, but the upload was rejected pending explicit user authorization.
   Automatic goal continuations are not approval. No checkpoint was uploaded.

Both decisions have remained outstanding across multiple consecutive goal
turns. Safe preparation and bounded tests made progress during those turns;
the remaining rollout now requires new authority. Multi-host shared recovery
also remains unimplemented/unverified; the single-host archive hook correctly
rejects a multi-host save rather than claiming a complete worker-0 archive.

`jobman-board.service` and `jobman-four-experiments-observe.timer` were both
freshly verified active. They continue observing the existing evaluators and
Geo3K validation. Blocking the Codex goal does not stop those workloads or
change TPU lifecycle. Resume rollout only after the missing user decisions,
then re-check actual worker state before any action.

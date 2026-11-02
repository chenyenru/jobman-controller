# Fixes for the Fable review (2026-10-20 ~08:15 UTC)

Backups `*.before-fable` (r1/r2 controller.py + layouts.py, kloff_priority.py, helper controller.py) and
`budget-rerun-fp32-v5p64-20261012/controller.py.before-yield-both`.

| Finding | Verdict | Fix |
|---|---|---|
| HIGH-1: one ABSENT leaves a released claim UNKNOWN; placement_conflict then blocks the run everywhere | Confirmed: Jobman `external.py` needs a 2nd ABSENT >= 30 s later | With no attempt, the controller re-observes ABSENT for its own released claims (run ids in `history`) every loop until LOST. It shows the reason `Closing released claims before relaunch`. |
| HIGH-2: priority ignores the leader's disabled layouts | Confirmed (same as Codex #2) | Already fixed: `kloff_priority._accelerators` subtracts `disabled_layouts`. Node health and retry budget are still not considered (acceptable: those are transient). |
| MEDIUM-3: a leader staging its own launch counts as "waiting" | Confirmed | `waiting()` also requires no staging target (`_placement() is None`). |
| MEDIUM-4: committed metadata is not proof of restorability (r2's v5p-32 restore of step 5 failed with an Orbax NoEntryError) | Partly: r2 has since restored step 5 on the v5p-64 and trained to step 8, so that checkpoint is usable | No code change. The hand-over still uses committed checkpoints; the failed v5p-32 restore is unexplained (log `rlzero-beta0-fp32-r2-20261019/failures/8b0a95d01b83/worker-3.log`). |
| MEDIUM-5: v6e-64 KV override 2048 > vLLM's computed 1827 blocks; comment said 4 experts per chip | Confirmed from the 10-20 v6e-64 log (`num_gpu_blocks=1827`; 1024 blocks = 30.12 concurrent sequences of the 32 needed) | v6e-64 `kv_blocks` 2048 -> 1536 (needs >= 1088, fits under 1827). Comment corrected: kernel expert shards = EP*2 = 64, i.e. 2 experts per shard. v5p's `groups=1` is left as is: those layouts are proven in production. |
| MEDIUM-6: the helper yields whenever either KL-off run loses its slice, even if it can't use that TPU | Confirmed | The helper yields only to a KL-off run whose eligible layouts include that TPU type. If eligibility can't be read, it yields (fail closed). |
| LOW: hand-over ignores stop exit codes | Confirmed | Already fixed (Codex #4). |
| LOW: sampling sites double-lease at the meeting point | Confirmed | Already fixed (Codex #5, shared lock). |
| LOW: budget re-run yields only to r1 | Confirmed | It yields to whichever of r1/r2 is live and unplaced. |
| LOW: priority inversion (leader on the smaller slice); board snapshot vs registry owner mismatch; stale docstrings; diagnosis regex noise | Noted | Not changed. |

Tests: KL-off 17/17 and 18/18, helper 4/4, Europe 4/4. Restarted r1, r2, helper and budget re-run; running code = disk. r1 step 120 (v5p-32), r2 step 8 (v5p-64).

# Asia training / inference allocation — 2026-09-05

## Shared inference cutover

The user approved migrating inference to shared unfinished-only chunks, including
exact evaluator-process restarts and the `shared-chunk-seed-v1` sampling schedule.
New legacy full-evaluation replicas remain disabled. By 22:40 UTC the migration
was `ENABLED`, with all four old claims safely fenced and retained integrity
verified. Shared dispatch and its fleet timer are active; individual worker
startup remains subject to live checks. No TPU capacity was stopped or deleted.
See `SHARED-SHARD-HANDOFF.md` for
retained counts and the migration gates.

Queue: `suspended-refresh-asia-v6e32-x6-20260905-r1`.
Each slot is one eight-worker v6e-32 slice. Resource slots are zero-based;
TPU names end in the one-based instance number.

| Slots | TPU suffixes | Assigned work |
| --- | --- | --- |
| 0, 1 | r1-1, r1-2 | Qwen3VL 2B Geo3K vanilla-JAX GRPO: one production owner plus recovery standby |
| 2, 3 | r1-3, r1-4 | OLMo3 step 20 AIME 2022–2025 seed 0: shared unfinished-chunk workers, subject to activation and runtime/claim checks |
| 4, 5 | r1-5, r1-6 | OLMo3 step 40 AIME 2022–2025 seed 0: shared unfinished-chunk workers, subject to activation and runtime/claim checks |

This is a slot assignment, not a claim that a TPU is granted or a workload
running; use fresh controller observations for availability. Completed east5
and v4 inference artifacts are preserved. Step 80 is complete and not restarted.
No TPU lifecycle changes are part of this allocation.

Qwen retains one logical production run across regions. A healthy or uncertain
owner prevents another training launch. Asia recovery must use a verified,
immutable private Hugging Face full-state receipt, including the model,
optimizer, rollout state and counters. It must not download from east5 GCS or
fall back to pretrained weights. The selected private repository is
`dureduck/qwen3vl-2b-geo3k-full-state-20260905`; the user explicitly approved
this exact private destination. Publication completed at 21:41 UTC, verified at
commit `d9d13ec7cca8f3e932c98f27d7a5c7717f9703bd`. The durable receipt now
permits guarded recovery when capacity and runtime checks also pass.

With the shared controller enabled, each validated Asia TPU worker
claims at most one unfinished global eight-request chunk at a time. Asia,
east5, and v4 workers for the same experiment use the same 480-chunk ledger;
there is no separate Asia full-benchmark partition or replica counter to sum.
Both assigned slices may help when granted and compatible, but a live or uncertain
chunk owner prevents duplicate assignment. Loss recovery requires positive
process fencing, not heartbeat expiry alone. Public OLMo models are downloaded
directly from pinned Hugging Face revisions; new workers use canonical prefix
caching/parser settings, not the quarantined legacy v4 step20 configuration.

Durability: existing production GCS reads are exact-object, source-region-only
when publishing the explicitly requested HF checkpoint. HF archives are
immutable, checksum-addressed and commit-pinned. Fine-grained predictions are
retained on local disks/controller with deterministic chunk names, not GCS
list polling. This preserves resumable chunks at the cost of local retention;
loss of the controller's shared retained artifacts would require recomputing
any chunks also lost with Spot workers.

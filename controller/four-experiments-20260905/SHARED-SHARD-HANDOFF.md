# Unfinished-only inference handoff (cutover approved)

The user explicitly answered **yes** to restarting inference processes (not
TPUs) and using the documented chunk-based seed-0 schedule for remaining work.
Implementation and verified cutover are authorized; existing artifacts must
be retained and no TPU capacity may be stopped or deleted.

Helpers now target one shared unfinished-chunk ledger per experiment, not
separate full-benchmark copies. Legacy full-run launches remain gated.
The approved migration has dispatched exact PID/startticks/boot-fenced stops
to the four legacy evaluator process trees; **no TPU capacity was stopped or
deleted**.

At 23:02 UTC, the shared ledger and live runtime checks verified four workers:

| Experiment | v4 helper current chunk | East5 canonical current chunk | Newly acknowledged predictions |
| --- | --- | --- | --- |
| step20 | 267 | 268 | 8 (chunk 266 durably retained before claiming 267) |
| step40 | 265 | 266 | 0 at this observation |

Chunk numbers are zero-based and each chunk has eight requests. The workers
for each experiment own different unfinished chunks; neither claims retained
chunks. Total retained predictions at this observation are 2,136 for step20
and 2,120 for step40, out of 3,840 each.

The initial canonical East5 workers exited before claiming work because their
new launcher omitted the pinned dependency environment. The original import
path and precedence were restored with focused regression checks; automatic
process-fenced recovery launched replacements that passed runtime checks and
claimed the distinct chunks above. A concurrent-integrity-check SQLite lock
issue was also fixed: metadata is captured in one short consistent snapshot,
then immutable artifact validation runs without holding a database read lock.
Concurrent claim/completion/fencing and corruption checks passed; FULL sync
and durable acknowledgements are unchanged.

Of two additional East5 resources, refresh slot :0 hit its bounded 900-second
runtime-install timeout (BLOCKED, no worker registered), while slot :2 was
prefetching the pinned model. A command timeout is not proof that its remote
installer exited. No running inference is claimed for these extra resources.
These are timestamped observations, not a promise of continuing availability.

## Recorded cutover state — 2026-09-05 22:40 UTC

The controller-local migration journal reached `ENABLED`, with all four
stop dispatches acknowledged, independent absence checks completed, and the
retained ledger integrity check passed. `shared-inference-controller/control.json`
enables shared dispatch. The fleet auto-dispatch timer was restored to active
and a first shared dispatch pass started. Worker launch verification is separate
from this successful controller cutover.

The `SharedChunks.status()` API confirmed these durable, deduplicated counts:

| Step | Retained predictions | Completed chunks | Pending chunks | Active shared claims |
| --- | --- | --- | --- | --- |
| 20 | 2,128 / 3,840 | 266 / 480 | 214 | 0 |
| 40 | 2,120 / 3,840 | 265 / 480 | 215 | 0 |

These are recorded retention/ledger facts, not current TPU grant or process
activity observations. Compatible v4 step40 outputs are deduplicated against
canonical work; replica counts are never added independently.

All **160 v4 step20 predictions** were retained with original per-chunk
provenance and quarantined from the merged ledger. Their requests and chunk
boundaries match canonical, and every retained chunk has a validated canonical
counterpart. The original producer enabled prefix caching and omitted the
`tool_parser` metadata field, whereas canonical disables prefix caching and
records `tool_parser: null`. The original manifest is preserved unchanged;
these differences are not normalized into a compatible benchmark protocol.
Any unique incompatible replica chunk would block the migration.

Quarantine receipt:
`shared-inference-controller/quarantine/c2362291f1a245aa2385892c4a102272685462c230dfb4d7e76fb7b1b1690c2b.json`
under the Jobman state root.

## Implementation and cutover controls

The ledger, authenticated loopback broker, shared worker, process-fenced
controller, board counters, and generation-free metrics finalizer are now
implemented. Live activation is controlled by
`shared-inference-controller/control.json` in Jobman state; source deployment
alone is not activation. The migration journal records preflight, stop intent,
post-stop retention, and independent absence confirmations.

During an interrupted `STOPPING`, `STOPPED`, or `RELEASING` migration, legacy
OLMo controllers are gated and new shared launches remain disabled until the
cutover completes. Qwen recovery is independent. Metrics finalization currently
waits for the designated canonical East5 TPU to be freshly idle; generation
workers on other compatible TPUs can continue claiming unfinished chunks.

Storage pattern: immutable local output and provenance per eight-request
chunk, durably acknowledged before the next claim. No GCS Class A operations
are used by the inference ledger, broker, retention, or scheduling paths.
Controller-local retention survives TPU preemption but depends on preserving
the controller disk; this does not provide an off-controller disaster backup.

1. The transactional controller-local logical chunk ledger is keyed by experiment,
   immutable model revision, protocol/request fingerprint and chunk index.
2. Exact validated completed outputs are imported canonical-first, retaining original
   producer identity, hardware, model revision and checksum; deduplicate by
   logical request identity. Explicitly validate any execution-only identity
   differences instead of blindly copying checkpoints between namespaces.
3. Each new chunk requires an atomic claim; completion requires controller-local
   durable retention. At most one in-flight chunk per worker. Expired leases
   or SSH failures alone must never authorize another owner.
4. Recovery uses process/boot fencing, including uncertain or delayed launches.
5. Finalization runs only after all 480 unique chunks are retained, without generation
   inside the finalizer. No GCS control paths or cross-region GCS data.

`shared_inference_migrate.py --apply` repeats all-target preflight and retention
before signaling. It resumes a partial cutover from its journal, retains again
after stopping, and requires two positive idle/absence observations at least
30 seconds apart before old external claims are released. Its final step enables
the shared controller; a launch/progress check remains a separate verification.
Up to one uncommitted eight-request chunk per old evaluator may need recomputation.

The old RNG advanced sequentially and was not checkpointed. New work preserves
run seed 0 with the stable `shared-chunk-seed-v1` derivation from experiment,
pinned model revision, logical manifest hash, and global chunk index. It cannot promise
bitwise continuation of the old sequential stream. Existing predictions stay
unchanged. The user approved this process restart and sampling change.
The implemented scheduler does not imply that workers have launched: report
fresh process ownership and acknowledged chunk progress separately from activation.

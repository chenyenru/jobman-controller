# Asia v6e-32 inference allocation

The mixed Asia queue keeps its TPU resources and generic capacity holds.
Assigned step-20 slots 2/3 and step-40 slots 4/5 are primary/spare pairs, not
four duplicate full benchmark runs. The fleet adapter reads the current board
assignment and recognizes only explicitly registered CAPACITY_REQUEST holds,
including holds historically linked to Qwen.

`asia_recovery.tick(database, launch=True)` owns one atomic external shard
`seed-0-asia-v6e32-replica` per unfinished step. Eight independent workers each
use their four local chips. The existing pinned engine assigns checkpoint chunk
`i` to worker `i % 8`, yielding eight disjoint 480-request partitions of the
3,840-request AIME 2022–2025 seed-0 evaluation. This is an explicitly separate
hardware replica; neither canonical East5 nor v4-replica predictions or totals
are merged into it. Completed step80 is not launched.

Before claiming, every worker must be freshly reachable and provably idle;
unknown device ownership, foreign processes, stale observations, changed
assignment, or changed resource identity fail closed. Current assignment and
the active claim are rechecked before each remote launch. Remote wrappers hold
a device lock for runtime preparation, HF download, and inference. A detached
controller stages the larger software capsule so the fleet loop remains bounded.
Its launch deadline is preserved across staging; delayed stale claims cannot
start work. Partially failed launches retry only missing workers after two fresh
idle observations and the ten-minute dispatch uncertainty interval. Cloud loss
uses Jobman's normal positive-absence fencing before a spare takes ownership.

Models download directly from public pinned Hugging Face commits, without an
implicit authentication token. The runtime capsule and source are software-only,
checksum-verified SSH transfers between local disks. No GCS payloads, object
listings, bucket clients, or gcsfuse paths are involved. Fine-grained logs remain
on each worker. Deterministic manifest-indexed prediction chunks are retained
immutably on controller disk for preemption recovery; no repeated Cloud Storage
writes or Class A operations are introduced. Loss between local chunk creation
and a successful controller retention pass may require recomputing that chunk.

The adapter only starts finalization after the durable union contains all 3,840
predictions. It restores that complete replica generation to worker0, validates
the full benchmark identity, and retains final metrics and checksums before
marking the replica successful. Per-worker placeholder metrics from generation
shards are never treated as benchmark results.

Verification: `test_asia_recovery.py` covers 14 safety-critical contracts,
including the real engine's partition expression, no canonical-cache reuse,
duplicate launch fencing, global generic holds, reassignment races, partial
launch retry, finalizer staging retry, and expired dispatch deadlines. Cloud
operations are forbidden by the test fixture. The first Asia runtime launch
still needs live validation when a v6e-32 grant is READY; tests are not a claim
that inference has started or that the new topology has already run successfully.

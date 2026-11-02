# Geo3K automatic recovery

The fleet invokes `recovery.tick(database, launch=...)` under its shared
external inference controller lock. Disable the legacy hardcoded
`jobman-geo3k-east5-observe.timer` when enabling this controller, so it cannot
reset loss-confirmation evidence independently.

The one `geo3k-15epochs-seed0` shard stays assigned to its current claim while
any worker state is uncertain. Exact TPU NOT_FOUND, or all eight workers
positively reporting no claim processes, idle accelerators, and free locks,
is required twice at least 30 seconds apart. A claim must be at least ten
minutes old before loss releases its shard. SSH/API errors, partial worker
responses, device occupants, and entry failures do not authorize duplicate
training or termination.

After confirmed loss, a live capacity hold assigned to this experiment may
recover automatically on a fresh READY `us-east5-b` v6e-32. Asia
(`asia-northeast1-b`) also becomes eligible only after a verified private HF
production receipt is present. There is still one globally owned training
shard, not concurrent forks of the same optimizer run. The phases are:

1. Claim the resource atomically, then prepare all eight workers with the
   original content-checked production source capsule, pinned public HF model
   and Geo3K dataset, and the exact recorded deployed package versions.
2. Establish the same-slice private NFS export, refusing unrecognized existing
   exports or covering nonempty local data.
3. On worker 0, restore the full model and optimizer state. A GCS receipt is
   usable only in East5 after verifying the bucket region. An HF receipt pins
   the private repository, immutable commit, exact path, SHA256, size and both
   counters. Archive extraction is staged; only verified full state is renamed
   into place. A committed restore marker permits safe idempotent reuse.
4. Launch all eight workers under locks and a five-minute start deadline.
   Validate both optimizer and rollout counters. Preserve the scientific run
   configuration, including 248 total updates, seed 0 and local-chip rollout.

Only receipt metadata is retained on the controller. Existing GCS checkpoint
payloads are downloaded only by verified East5 compute. The controller itself
is verified East5 compute and can stream a pinned GCS generation into HF with
bounded memory, avoiding a 19 GB temporary file. Asia reads checkpoint payloads
directly from HF, never from GCS. After an HF restore, future full optimizer
checkpoints are uploaded directly to the same private HF repository, including
when training runs in Asia. Only worker 0 receives its token, in a mode-600 file
inside a mode-700 directory; token bytes never occur in command arguments.
At recovery, the finite production checkpoint schedule is checked by exact
receipt names to find a checkpoint committed after the last controller poll;
there are no bucket listings. Publication retains the existing one immutable
archive plus one create-once receipt per durable checkpoint. The disk-space
guard accounts for archive and extracted state. Full-state resume is never
substituted with a validation checkpoint or pretrained restart.

If no production checkpoint receipt was retained before loss, recovery is
explicitly blocked. The first eligible durable production checkpoint is
update 20. Asia is `BLOCKED_HF_CHECKPOINT_PUBLICATION` until the HF transport
receipt exists. Europe and other TPU topologies remain blocked for this recovery
adapter. If pinned packages cannot be fetched from PyPI, preparation fails
closed; the unknown-region GCS package index is not used.

The new recovery bootstrap and handoff have mocked safety coverage and
generated-script checks. Fresh-node recovery has not been exercised live:
existing production workers remain untouched. Partial distributed launch
or a hung worker requires attention; this controller never kills occupants.

## Current publication gate (2026-09-05)

The user explicitly approved the private destination
`dureduck/qwen3vl-2b-geo3k-full-state-20260905` after the first upload attempt
was blocked pending that confirmation. Upload to this exact private repository
is now authorized. GCS source receipt step 20 (rollout step 5) has been verified
on source-region compute. The adapter remains fail-closed for Asia until
publication succeeds and the committed HF receipt exists; approval itself
does not supply a checkpoint or prove a successful restore.

## Stable optimizer progress (2026-09-05)

The observer incrementally reads each exact, token-scoped local production log
instead of searching only its last 128 KiB. Verbose rollout messages therefore
cannot erase an already confirmed optimizer count. Controller-local per-host
cursors bind the log inode/header and boot/process identity, preserve split
lines, and bound each read to 8 MiB. New owners cannot inherit a previous
owner's count; rotated/truncated logs restart observation. Only completed-loss
and full-state-restored messages count, never prospective update/rollout lines.
The displayed optimizer counter is the minimum across all eight observed
workers, and incomplete observations remain unknown rather than becoming zero.
This requires no training restart and adds no GCS operations. Live verification
recovered step 24/248 across all eight existing production workers.

# External inference recovery

Activated 2026-09-05. Scope: OLMo3 step 20 and step 40, AIME 2022–2025,
seed 0. Step 80 is already complete and is never relaunched. Qwen GRPO is
not covered by this inference controller.

## What is running

`jobman-inference-recovery.timer` invokes `inference_recovery.py` 60 seconds
after the previous cycle finishes. The two existing evaluators were adopted
without restarting them. `jobman board where EXPERIMENT_ID` reports
`EXTERNAL_RUNNING`, the external run ID, queue, exact resource and fresh
cloud observation. `jobman shard status EXPERIMENT_ID --history` includes
external attempt provenance. The former fixed-target observer defers to this
controller once an external run exists.

Each current evaluation remains one deterministic `seed-0` shard, with its
original eight-prediction checkpoint chunks. This is takeover/resume, not a
new repartitioning of the benchmark across multiple concurrent evaluators.

## Recovery rules

- Network, authentication, SSH and ambiguous cloud errors mean UNKNOWN. They
  do not renew successful observations or release ownership.
- Two positive absence observations at least 30 seconds apart are required
  to mark a run lost; a run must also be at least 10 minutes old. A new launch
  has a 5-minute deadline, preventing a delayed old launch after reassignment.
- A controller-local lock prevents overlapping recovery cycles. Database
  transactions allocate unique run/claim tokens and one owner per resource.
  Superseded claims cannot commit completion.
- Worker-side global and per-evaluator locks span restore, bootstrap,
  download and inference. No process is killed and no TPU is created,
  stopped or deleted by this controller.
- Candidates must be assigned to that experiment, single-worker east5-b
  v6e-8, freshly READY, device-idle, and held by a running capacity-request
  job. Other workloads, regions and TPU topologies are left untouched.
- Runtime source fingerprints must match the adopted evaluator. A fresh
  replacement additionally requires a verified local software capsule at
  `~/.local/state/jobman/external-runtime/capsule.json`. Without it, an
  unprepared node is skipped, not reported as runnable. Capsule installation
  checks OS/architecture, paths, checksum, local mounts and existing-file
  conflicts. It never overwrites conflicting user files.

The runtime capsule was captured and checksum-verified on the controller:
1,187,307,711 bytes, SHA-256
`6a91f934dfb8256d81b8ed09578d5621d45d6ea358b61c3f90b30272e22622b9`.
Fresh compatible replacements can now receive this capsule automatically.
The original Python-version alias is explicitly verified and included; no
unknown source links are followed. Installation/resume was tested with
isolated local fixtures, not by interrupting a live evaluator.

## Durability and locality

The controller incrementally retains exact manifest-listed prediction chunks
under `~/.local/state/jobman/external-artifacts/EXPERIMENT_ID/`. It validates
request hashes, indices, model revision, seed and compatibility identity,
then publishes local files atomically with fsync. Per-chunk provenance records
the source TPU and run. Completed shards require all 3,840 retained predictions
and final protocol/metric files, not merely a process exit or log message.

Files transfer directly between east5 TPU-local disks and controller-local
disk over SSH/SCP. **No GCS payload operations or bucket listings occur.**
Models download directly from public Hugging Face at pinned revisions.

Storage pattern: one-time software capsule plus create-once prediction
chunks and final artifacts; no Cloud Storage Class A operations. Controller
disk is the durable recovery source, not a multi-controller backup. If a TPU
is preempted before a newly generated chunk is copied, that chunk can be
recomputed. The initial copy catches up in bounded batches of 32 chunks.
At activation follow-up the controller had about 3.3 GiB free; incremental
retention fails closed below 1.5 GiB free. Other local data was not deleted.

## Operations

```bash
jobman board where olmo3-posttraining8k-step20-aime2022-2025-seed0-20260905
jobman shard status olmo3-posttraining8k-step20-aime2022-2025-seed0-20260905 --history
systemctl --user status jobman-inference-recovery.timer
journalctl --user -u jobman-inference-recovery.service -n 30 --no-pager
```

Disabling just the recovery timer stops future recovery checks; it does not
stop evaluators or TPUs. Do not use `jobman queue stop` for that purpose.

Verification includes simulated confirmed loss/reassignment, SSH failure,
ambiguous launches, expired authorization, stale-owner fencing, archive
integrity/path traversal, preservation of conflicting local files, and
restoration before launch under both locks. Live evaluator adoption and
controller checkpoint retention are verified separately. No live TPU was
deliberately preempted to test failover.

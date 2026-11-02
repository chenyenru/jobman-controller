# Central workload recovery

`jobman-central-recovery.service` supervises the existing workload adapters every 45 seconds. It is enabled at user-service startup. It performs execution through the existing adapters, not through the unrelated fleet-wide takeover dispatcher.

Managed workloads:
- Qwen3-VL Geometry3K GRPO: local worker monitor plus idle-only relocation from the latest durable checkpoint; Hugging Face publication remains disabled.
- Qwen3-4B DeepScaleR: existing worker monitor and fenced idle-capacity dispatch. An active recovery service is adopted rather than starting a duplicate monitor. Its separate dispatch timer is disabled. Its existing checkpoint publication settings are retained.
- Gemma 4 SFT checkpoints 80, 160, and 233: existing minishard scheduler for GSM8K and MATH500. Preserve completed results, pinned revisions, 0-shot greedy generation, and the 6,144-token budget. The scheduler's already-running base comparison is preserved.

`config.json` is the scoped controller configuration. Jobman experiment lifecycle and the adapters' persistent journals remain authoritative. Paused/completed experiments are not restarted. Three failures without measured progress pause retries; counters are not reset by service restarts. A targeted-fix blocker is not automatically cleared. Capacity is restricted to original Jobman-managed resources, excluding the temporary geo3k-existing registrations and tpuswarm. No new TPU provisioning, preemption, or cross-region checkpoint copies are introduced.

`status.json` contains decisions, child-service states, placement identities, checkpoint/progress counters with their original timestamps, and evaluation progress. `events.jsonl` records state changes. A running service is not evidence of new optimizer progress.

Inspect:
```
systemctl --user status jobman-central-recovery.service
journalctl --user -u jobman-central-recovery.service
```

Stopping the central service stops supervision, not remote workloads or the existing child monitors. To pause an experiment, use its supported Jobman lifecycle controls. Do not stop workers just to validate recovery.

Focused tests: six central decision tests and three Qwen3-VL continuation guard tests passed. The first managed cycle verified all three adapter services active. Natural checkpoint recovery still requires subsequent measured training progress before being called restore-verified.

## Two-region training recovery (2026-09-20)

Both training adapters are now eligible for original Jobman-managed v6e-32 resources in `us-east5-b` and `europe-west4-a`, subject to readiness, all-worker idle verification, lifecycle, and retry guards. Resume never falls back to an older published checkpoint just to change regions.

A regional handoff first looks for the exact full-state checkpoint at a pinned public Hugging Face revision. If absent, the source-region non-TPU CPU relay downloads the immutable bucket object(s) to its local disk, then publishes and verifies the public artifact. Qwen3-VL uses an existing archive receipt. DeepScaleR uses an exact committed native checkpoint and a retained generation-pinned export manifest; a one-time inventory is used only to construct a missing manifest for that known checkpoint, never to discover pending work. Subsequent restores use HF directly. New GCS saves and final evaluation validation remain in the destination region.

HF publication is on demand for a regional handoff, superseding the former publication opt-out for that purpose. Existing periodic save/upload intervals are unchanged. The initial publications requested by this change are Qwen3-VL step 16 and DeepScaleR step 35. Publication and successful optimizer restoration are separate states.

Existing CPU relays:
- `rebecca-us-east5-jobman-controller-2`, `us-east5-a`
- `rebecca-gsm8k-viewer-builder-20260911`, `europe-west4-a`

Each has a new 150 GB standard persistent disk mounted at `/mnt/checkpoint-relay`; these add disk storage costs. No new VM or TPU was provisioned. Generated relay files are removed only after a verified HF publication; source and public checkpoint versions remain intact.

Inspect `relay-status.json` and each workload's `hf-relay.log` / `hf-relay-service.log`. A missing publication blocks cross-region dispatch. No unsuccessful transfer is silently treated as a valid restore candidate. Twenty-one focused tests passed (central supervision, region rejection, archive safety, DeepScaleR dispatch, and Qwen3-VL claim guards). End-to-end cross-region optimizer progress remains to be verified by a natural recovery.

## Gemma GRPO supervision
The central controller now adopts the existing Gemma v6e-16 step-2 recovery and Hugging Face publication services. It preserves the active placement, retry budget, and earlier deliberately paused controllers. Worker optimizer progress and natural restore verification are included in status.json. On 2026-09-20, all four workers advanced from imported step 2 to step 3.

Central1 recovery enabled for both Qwen workloads on 2026-09-20: original Jobman v6e-32 resources in us-central1-b, region-verified rebecca_central1 output bucket, full-state HF bridge for cross-region input. Existing Gemma Europe v6e-16 adapter and placement preserved. Central1 has no running non-TPU relay VM; publication of future Central1 checkpoints back to another region will require a source-local CPU relay.

Dedicated publisher VM: rebecca-checkpoint-publisher-east5-20260920, us-east5-a, e2-standard-4, 150 GB pd-ssd. Both initial publishers run as remote system services; local watcher services collect source-matched receipts. Standard-disk relay copies remain until verified publication. The same-region migration snapshot is temporary.

Both full-state publications independently verified on 2026-09-20 at 05:21 UTC; pinned revisions, sizes and SHA256 are in publication-complete.json. Temporary HF credential files removed from the publisher VM. Migration snapshot retained because automatic approval review blocked its deletion.

Name-based discovery requested 2026-09-20: every v6e-32 containing rebecca in its name across all Cloud TPU project locations, independent of prior resource registration. Every ready candidate receives an all-worker device check before selection. Existing unregistered capacity in permitted launch zones is registered via stopped Jobman bookkeeping queues, never provisioned. The central loop refreshes this inventory and both Qwen recovery adapters consume it, retaining the failure budget and protecting busy/unreachable capacity.

## Relay data disks archived (2026-10-05, cost reduction)
The three HF-relay data disks on stopped publisher VMs were snapshotted (same-region storage) and deleted to save ~$2/day.
Regional publication is disabled (`regional_publication_approval.enabled=false`), so no active path used them.

| Deleted disk | Was attached to | Snapshot (region) | Data |
|---|---|---|---|
| rebecca-checkpoint-relay-ssd-20260920 (150 GB pd-ssd, us-east5-a) | rebecca-checkpoint-publisher-east5-20260920 | rebecca-checkpoint-relay-ssd-20260920-archive-20261005 (us-east5) | 112 GB, contents not inventoried |
| rebecca-checkpoint-relay-ssd-central1-20260921 (150 GB pd-ssd, us-central1-b) | rebecca-checkpoint-publisher-central1-20260921 | rebecca-checkpoint-relay-ssd-central1-20260921-archive-20261005 (us-central1) | empty (~0.4 MB) |
| rebecca-checkpoint-relay-europe (150 GB pd-standard, europe-west4-a) | rebecca-gsm8k-viewer-builder-20260911 | rebecca-checkpoint-relay-europe-archive-20261005 (europe-west4) | empty (~0.4 MB) |

The publisher VMs and their boot disks (venvs) are kept. Before re-enabling regional publication, recreate the relay disk
in the publisher's zone (`gcloud compute disks create <disk> --source-snapshot=<snapshot> --zone=<zone>`, or a blank disk),
attach it with device name `checkpoint-relay-ssd`, and confirm `/mnt/checkpoint-relay` mounts. `rebecca-checkpoint-relay-east5`
(attached to the controller) was not changed.
The two empty snapshots (central1, europe) were deleted on 2026-10-05 at the user's request; recreate those relays as blank disks.

2026-10-05 (later, user-approved): deleted rebecca-relay-ssd-migration-20260920 (68 GB: staging copies of Qwen3-VL step 16 and
DeepScaleR step 35, both verified on HF at pinned revisions) and rebecca-checkpoint-relay-ssd-20260920-archive-20261005 (112 GB:
the same plus ~50 GB of uninspected relay staging; DeepScaleR latest step 60 remains COMMITTED in gs://rebecca_central1).
No relay snapshots remain; recreate relay disks blank if regional publication is re-enabled.

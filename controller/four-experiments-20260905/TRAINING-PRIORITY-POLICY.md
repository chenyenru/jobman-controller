# User-approved scheduling policy — 2026-09-07

- Geo3K is one logical training job, never independent replicas.
- Spare TPU instances may run other unfinished training or inference experiments;
  do not rerun completed evaluations merely to occupy capacity.
- On confirmed training failure, prefer idle compatible capacity, then reclaim
  capacity from inference with the exact same accelerator type and size.
- Never preempt another training job. UNKNOWN ownership is not confirmed failure.
- Before reclaiming inference, preserve committed results, stop only the exact
  identified inference workload, release its claim, and verify every device idle.
- Resume the training job from a verified durable full-state checkpoint. Do not
  silently start from zero, change topology, or violate storage region locality.
- Inference remains resumable from its committed results after displacement.

Implementation: `training_takeover.py` runs in the serialized fleet loop after
shared-inference observation and before inference refill or training launch. Registered SFT adapters
verify full-state Hugging Face recovery receipts; shared-inference workers drain
their current chunks into the durable local broker before exiting. The existing
exact-process absence observer fences claims. Identity-bound assignments keep a
drained slot from being reallocated before the trainer's fresh idle check and
transactional claim. Missing checkpoints, unknown owners, and unsupported
adapters fail closed. Recovery-upload failure never authorizes a step-zero retry.
`shared_inference_controller.borrowed_spares` makes spare, held capacity of an
already-running trainer eligible for unfinished registered shared inference.
It preserves exact existing shared claims, excludes takeover reservations and
foreign owners, and leaves cloud/device-idle verification to the launch adapter.

Coverage is deliberately explicit: SFT + shared-chunk inference are integrated;
Geo3K's v6e-8 save/restore/optimizer continuation validation is still in progress.
Existing Geo3K production recovery supports v6e-32 in us-east5-b and
asia-northeast1-b, not every topology marked compatible in the board. Do not
advertise the policy as universal live takeover support until each workload
adapter has a validated full-state recovery path.

# Implementation handoff

Implemented and enabled:

- `jobman/training_priority.py`: exact-device recovery eligibility and fail-closed
  takeover state machine; tested independently.
- `training_takeover.py`: fleet integration for registered SFT recovery and
  shared-chunk inference. Requires full-state HF proof before drain; inference
  completes its current durable chunk, exits, and is fenced by exact-process
  observations before the normal training adapter claims the idle resource.
- `shared_chunks.py` / `shared_inference_worker.py`: durable drain intent;
  in-flight work is never released on a timeout. Broker was restarted successfully
  at 02:14 UTC to load the new protocol.
- `fleet_dispatch.py`: observe inference, make recovery reservations, then allow
  inference refill and training launches. Timer is enabled. Subsequent live fleet
  reports have mode=enabled and errors=[].
- `shared_inference_controller.borrowed_spares`: unfinished registered shared
  inference can borrow supported spare capacity of an already-running trainer.
  Retains exact shared claims during staging and excludes recovery reservations.
- Identity-bound assignments survive board refreshes. SFT controller and launcher
  both reject silent step-zero recomputation after recovery-upload failure.
- Default policy is recorded in `/home/rebecca/AGENTS.md` and
  `TRAINING-PRIORITY-POLICY.md`.

Geo3K is NOT yet production-ready on v6e-8:

- The validation runs on
  `rebecca-jobman-refresh-extra-east5b-v6e8-x2-20260905-r1-2`, us-east5-b,
  unit `geo3k-v6e8-restore-validation-20260907-r2`.
- Root: `/home/rebecca/four-experiments-20260905/geo3k` on that TPU.
- Original file-limit failure was resolved by LimitNOFILE=1048576 for this unit;
  the reusable local validation script now raises its soft limit to 65536.
- Steps 1 and 2 were saved and durably published at the explicitly approved
  regional prefix `gs://rebecca_east5/qwen3vl-geo3k/validation-v6e8-20260907`.
- Step 2 was checksum-verified, extracted, and loaded for step-3 rollouts.
  The final optimizer continuation save and step-4 completion have NOT yet been
  verified. Check the exact status file and r2 log; do not infer completion from
  rollouts or from the phase label RESTORING.
- The cleanup unit `geo3k-validation-retire-redundant-local-saves-20260907`
  completed successfully at 02:24 UTC. It removed only local source/1 and source/2
  after verified restore. Their immutable GCS payloads and restored/2 remain.
- Do not reuse validation state as production progress. Geo3K v6e-8 production
  launch/recovery adapter integration remains unfinished; the existing v6e-32
  adapter still gates v6e-8. Unsupported workload takeover remains fail-closed.

Verification:

- Combined core/controller/SFT/launcher/archive/cleanup/broker set: 110 passed.
- After adding spare allocation and refining dispatch order: priority/spares/fleet
  set 42 passed; shared controller/worker plus earlier six spare tests 41 passed.
- SFT/fleet/priority/launcher set after the launch-order change: 72 passed.
- Shell syntax and Python compile checks passed. Cloud calls in tests were mocked.

Next required work: verify Geo3K resumed optimizer progress and final durable save,
then implement and test the production v6e-8 adapter with the exact scientific
recipe and one logical claim. Do not claim universal takeover support yet.

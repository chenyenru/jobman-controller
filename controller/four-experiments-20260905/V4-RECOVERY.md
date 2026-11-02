# v4 replica automatic recovery

`v4_recovery.tick(database, launch=False)` observes and retains existing
`seed-0-v4-replica` attempts for steps 20 and 40. `launch=True` additionally
replaces a replica only after two positive absence observations at least
30 seconds apart, with a minimum 10-minute launch uncertainty grace.

The fleet caller must hold `external-inference-controller.lock`. Disable the
old `jobman-v4-replicas-observe.timer` when enabling fleet ownership: its
original-target-only observer would otherwise reset confirmed-absence evidence.
This adapter does not acquire that controller lock itself.

## Coverage

- Existing replicas remain separate from canonical `seed-0` evaluations.
  It never starts another full replica merely because an extra TPU is granted.
- Replacement capacity must be assigned to the same experiment, currently
  have a running capacity-hold job, and freshly prove `READY`, one-host
  `us-central2-b` `v4-8`, idle accelerator devices and free workload locks.
- The installed regional source files, Python executable and key dependency
  versions must match the fingerprint retained from the original replica.
  Missing runtime installations produce `BLOCKED_RUNTIME`; the East5 runtime
  capsule is deliberately not substituted for the different central2 runtime.
- Prepared workers can download missing, revision-pinned public model files
  directly from Hugging Face to verified local disk. All cache payload transfers
  are controller-local-disk to worker-local-disk SSH/SCP. No GCS API is used.
- Retained chunks from prior attempts are restored only when the complete
  prediction-generation identity agrees. Conflicting chunk bytes, changed
  generation fingerprints and canonical v6e caches are never silently merged.
- The worker holds both a device-wide fleet lock and the replica's step lock
  through restore, model preparation and execution. Launch intent expires after
  five minutes; a slow public-model preparation may finish but must await a
  later fenced retry before inference can begin.
- SSH failures, permission errors, busy devices, stale observations and
  uncertain launch outcomes do not free ownership. No TPU or process is stopped.
- Replica completion requires all 3840 retained predictions and verified final
  metrics/manifest. It does not change canonical progress or lifecycle.

The diagnostic return value reports active observations, `READY_TO_RESUME`
(when launch is disabled), `LAUNCHING`, `UNKNOWN`, `BLOCKED_RUNTIME`,
`WAITING_CAPACITY_HOLD`, and other explicit candidate blockers. An already
completed canonical experiment is observed but never assigned a new replica.

## Verification

```bash
cd /home/rebecca/controller/four-experiments-20260905
/home/rebecca/.venvs/jobman-v4/bin/python -m pytest -q test_v4_recovery.py
```

Tests use temporary databases and mocked cloud calls; they do not touch TPUs.

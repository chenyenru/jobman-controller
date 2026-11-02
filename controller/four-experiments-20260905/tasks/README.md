# Executable definitions — prepared, not submitted

These three definitions cover the active experiments on the prepared east5
v6e-8 workers. Step 80 remains complete and must not be rerun merely to create
another job. The broader v4/multi-host pool still needs dispatch integration;
these definitions do not claim support for every reserved topology.

`source: {mode: preinstalled}` requires the updated Jobman runtime. Existing
queue processes have not been restarted or hot-reloaded. Do not submit these
to an older supervisor or replace a live workload/capacity hold automatically.

- OLMo: uses the pinned public HF checkpoint, region-local prepared runtime,
  and corrected seed-0 evaluator. A busy launch lock returns retryable failure,
  not success. The currently running immutable launchers are unchanged.
- Geo3K: resumes the validated production batch at checkpoint 4 and stops at
  the 15-epoch target of 248 optimizer updates. Production authorization is
  intentionally absent: user approval and actual durable upload/restore proof
  are required before enabling it. Checkpoint-2 smoke results are not a valid
  replacement for checkpoint-4 production-batch recovery.

The JSON allocation plan and board remain separate from executable task
snapshots. Autonomous failover, latest-checkpoint resume, and all-topology
dispatch are not established by parsing these YAML files.

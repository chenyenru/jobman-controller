# Current experiment next actions

- [x] GRPO direct-sync and KV-lifetime repairs: six local checks plus remote config/import validation; r3 smoke dispatched once on all eight workers. Inspect current r3 status/audit before any further launch; production remains gated.
- [x] SFT pinned runtime installed on all eight central workers. Central shared-checkpoint/restore and accumulation=1 code prepared and locally checked; tracked observer registered.
- [ ] SFT training payload staging paused when node 4775091325317496148 became UNHEALTHY_MAINTENANCE. Preserve claim and partial staging; reverify exact health before running central-v6e32/stage_training.py. Distributed TPU smoke and fresh-process restore are not yet passed.
- [x] DeepScaleR full step-19 recovery checkpoint publicly committed and independently verified on HF: dureduck/qwen3-4b-base-deepscaler-step19-20260918, revision 51a9ba3e766d923c73d4cc9a4ed5bcbb29fb4bbc. Original optimizer/data state retained.
- [ ] DeepScaleR: finish target-region download and multihost v6e32 runtime/checkpoint integration, then exact-topology restore smoke. Current driver remains single-worker v6e8; do not claim this as launch-ready or fall back to step zero.
- [ ] Use healthy, fully verified central replacements when available; currently three allocated v6e32s report maintenance and two are creating. No training preemption or duplicate placement.
- [x] Scheduled management timer paused by explicit user request; remain disabled until asked to resume.

- Latest GRPO refresh: SSH exit255 during maintenance; current activity unverified, last verified compiling. Keep original progress timestamp and claim; no duplicate launch or idle assumption.

- Cloud refresh confirms GRPO384943790597122421 and SFT4775091325317496148 PREEMPTED. Preserve claims/staging until supported fencing. New879480011912368424 READY/HEALTHY needs controller identity/ownership verification; no replacement launch yet.

Latest authoritative allocation progress: allocation-execution.json; old preempted-node setup entries above are historical.

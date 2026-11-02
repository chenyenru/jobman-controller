**One confirmed startup blocker, plus recovery bugs that can strand or incorrectly fence attempts.** Review was local and read-only; no project modules, supervisor, network commands, or credential files were executed/opened.

Confirmed findings, ranked:

1. **Blocker — every status write crashes.** [supervisor.py:232](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:232)  
   `os.getpid()` references an unimported `os`; `control` does not export it. `write_status()` is outside the exception handler, so even awaiting authorization causes a systemd restart every 30 seconds. **Fix:** import `os`; cover status serialization in preflight tests.

2. **Major — incomplete evidence can fence a live training child.** [supervisor.py:195](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:195)  
   A dead wrapper with a surviving child and stale heartbeat becomes `incomplete`. After 15 minutes, wrapper-only `pgrep` can produce `ABSENT` despite `child_exists=True`. Device checks protect occupied devices, but cannot exclude an orphan still preparing to acquire them. **Fix:** require absence of children/process groups and launch locks; retain positive liveness evidence when reconciling claims.

3. **Major — probe exceptions bypass recovery entirely.** [supervisor.py:53](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:53), [control.py:29](/home/rebecca/geo3k-8b-v5p64-20261009/control.py:29)  
   One `TimeoutExpired` or SSH setup exception escapes `parallel()`. Classification and cloud absence checks never run; repeated timeouts strand the claim indefinitely. Likewise, checkpoint/completion fallback stops on the first worker exception. **Fix:** convert individual probe exceptions into unknown evidence and continue independent cloud checks or remaining workers.

4. **Major — replacement instances can strand the old claim.** [supervisor.py:190](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:190)  
   If the TPU is replaced between polls, `describe` can return READY with a new immutable ID while SSH keeps using old endpoints from `cloud.json`. The new identity is neither compared nor adopted; absence probes keep targeting the vanished instance. **Fix:** reconcile against the attempt’s recorded immutable ID, fence confirmed replacement of the old instance, then resolve current endpoints and approved trust.

5. **Major — failed launches and restarts are not reconciled from Jobman.** [supervisor.py:136](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:136), [153](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:153)  
   If the post-claim file write fails, the next tick cannot read the claim and never reaches fencing. If workers launch but the launcher raises—or the supervisor crashes before persistence—attempt/resume/progress fields remain from the previous attempt. **Fix:** adopt active attempts from Jobman each tick, reconcile launch metadata, and reset attempt-scoped state whenever the run ID changes.

6. **Major — retry counting and backoff miss important failures.** [supervisor.py:195](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:195), [219](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:219)  
   Attempts that never create status files are fenced without `count_loss()`, bypassing both the configured cap and three-failure backoff. For counted failures, backoff starts at **launch time**: a third unsuccessful attempt lasting over 30 minutes gets no post-failure delay. **Fix:** count every confirmed failed attempt once against its original instance ID, and persist `next_retry_at` from failure time.

7. **Major — a finalized step 240 without its receipt cannot complete.** [supervisor.py:107](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:107), [train_entry.py:95](/home/rebecca/geo3k-8b-v5p64-20261009/train_entry.py:95)  
   A crash after checkpoint finalization but before receipt upload leaves resumable step 240. Recovery completes evaluation and exits successfully, but performs no new save; the missing receipt is never created. Verification retries forever. **Fix:** idempotently reconcile the receipt from validated checkpoint metadata during recovery.

8. **Major — completion is not restart-safe.** [supervisor.py:151](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:151), [176](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:176)  
   Interruption between Jobman `SUCCEEDED` and lifecycle `COMPLETED` leaves lifecycle ACTIVE permanently: the next tick returns early. After ordinary completion, line 145 also overwrites the reported phase with `experiment-not-active`. **Fix:** make completion reconciliation idempotent and preserve the COMPLETED phase.

9. **Minor — status omits errors and some measured progress.** [supervisor.py:161](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:161), [229](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:229)  
   Progress first observed in exited wrappers never updates `best_progress`, understating lost work. `controller_error` is persisted but excluded from status, hiding launch/capacity/verification blockers. Worker progress timestamps are also discarded. **Fix:** reconcile valid progress before branching and expose errors plus actual progress timestamps.

10. **Minor — preflight does not cover the supervisor lifecycle.** [test_preflight.py:40](/home/rebecca/geo3k-8b-v5p64-20261009/test_preflight.py:40), [supervisor.py:239](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:239)  
    Tests cover classification but never `tick()`, launch exceptions, restart adoption, fencing, status writes, or generated remote responses. Startup preflight checks existence only, so hash/config failures do not trigger exit 78. **Fix:** add isolated transition tests and connect startup configuration validation to the required exit code.

11. **Minor — unnecessary repeated work and polling drift.** [supervisor.py:132](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:132), [143](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:143), [249](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:249)  
    Checkpoint listing precedes device-idleness checks, so busy capacity causes recurring GCS listings. Every tick reconstructs `Database`, rerunning schema initialization. The interval is work duration **plus** 60 seconds. **Fix:** reuse the database, check capacity before checkpoint discovery, cache discovery appropriately, and schedule against a monotonic deadline.

Suspected concerns:

- **Major — finalized but unusable checkpoints loop indefinitely.** [supervisor.py:90](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:90) always selects the highest finalized directory. A checkpoint with corrupt/missing payload keeps being selected after restore failures. Add evidence-based fallback to an older usable checkpoint; no actual corruption was inspected.
- **Major — PID reuse can create permanent false partial exits.** [supervisor.py:47](/home/rebecca/geo3k-8b-v5p64-20261009/supervisor.py:47) checks PID existence without process start time or command identity. Reused PIDs can keep the partial branch active forever. Record and verify process identity.

What is correct:

- Normal all-exited recovery delegates the two-observation/10-minute fence to Jobman; exact `rc=1` parsing fixes the earlier probe bug.
- START/PAUSE gates, conservative SSH-error handling intent, no process killing/provisioning, and the normal subsequent-progress restore check are appropriate.
- Generated Python snippets parse; evaluation paths match the writer, and completion checks enforce region, manifest, step, and total.
- All 16 inspected recorded hashes match. Guard exit codes and systemd restart settings align, apart from the startup blocker above.
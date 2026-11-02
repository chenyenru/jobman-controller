# Round 8: Codex round-7 blocker (uncertain freeze could be withdrawn)
- stop_workers keeps partial output on subprocess.TimeoutExpired: a FROZEN line already received marks the host ' frozen'.
- finish_planned_relaunch records stop_attempts (save) BEFORE dispatching, so a controller restart knows a stop may have
  landed.
- Withdrawal after any dispatch requires verified_unfrozen(a): every host positively reports CLEAR (no process of its
  worker unit in ps state T, via the unit's cgroup v2 procs). Any failure, timeout or UNKNOWN is treated as possibly
  frozen: frozen_any is set and the stop is finished at once without a deadline (frozen workers cannot progress).
  Without any dispatch (stop_attempts 0) the plan may still be withdrawn as before.
Files: controller-v9.diff. Tests (dev A): 95 passed (incl. test_uncertain_freeze_is_finished_not_withdrawn,
test_verified_clear_dispatch_may_withdraw, test_timeout_keeps_a_received_frozen_line). Probe script syntax-checked.
Answer "Blocking issues: yes/no" + short findings.

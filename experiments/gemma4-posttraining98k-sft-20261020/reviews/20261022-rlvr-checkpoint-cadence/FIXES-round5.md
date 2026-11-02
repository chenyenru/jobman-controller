# Round 5: Codex round-4 blocker (remote stop deadline)
stop_workers(a, deadline=None): with a deadline, each host's SSH command is
  [ "$(date +%s)" -lt <deadline> ] && sudo -n systemctl stop <unit> >/dev/null 2>&1; systemctl show -p ActiveState --value <unit>
so a stop that arrives (or is executed) after the deadline does not run on that host; it reads back as still active ->
unconfirmed -> the next dispatch re-observes (boundary_now) and withdraws if training moved on. The planned path sets
deadline = min(progress.observed_at over workers) + RELAUNCH_DEADLINE (330 s) while every worker is still running; the
fastest step here is ~426 s, so no planned stop can execute after step N+1 could complete. Unplanned stops are unchanged.
Once any host is stopped, collectives cannot progress, so finishing the stop is safe.
Files: controller-v6.diff. Tests: 91 passed (incl. test_planned_stop_carries_a_remote_deadline).
Answer "Blocking issues: yes/no" + short findings.

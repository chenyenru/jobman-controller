# Round 6: Codex round-5 blocker (deadline checked before, not at, the stop action)
With a deadline, each host now runs, as root in ONE shell:
  sudo -n sh -c '[ "$(date +%s)" -lt D ] && systemctl kill --signal=SIGSTOP <unit> && systemctl stop <unit>'; systemctl show ...
The deadline test is immediately followed (same root shell, no sudo/ssh in between) by SIGSTOP to every process of the
unit's cgroup: a signal delivered at once, not a queued systemd job, so a process frozen before the deadline cannot
complete anything; `systemctl stop` then terminates them (systemd sends SIGTERM then SIGCONT). Past D nothing runs.
The residual gap is the fork/exec of `systemctl kill` after the date test (milliseconds) against >= ~96 s of margin
(D = N's update time + 330 s on the worker clock; the fastest step here is ~426 s).
Files: controller-v7.diff. Tests: 91 passed. Answer "Blocking issues: yes/no" + short findings.

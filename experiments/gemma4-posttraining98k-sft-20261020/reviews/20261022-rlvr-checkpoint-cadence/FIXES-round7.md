# Round 7: Codex round-6 blockers
1. systemctl kill is an IPC request: replaced. With a deadline each host runs ONE root shell:
   cg=$(systemctl show -p ControlGroup --value U); f=/sys/fs/cgroup$cg/cgroup.procs; [ -n "$cg" ] && [ -r "$f" ] || exit 4;
   [ "$(date +%s)" -lt D ] || exit 3; for p in $(cat "$f"); do kill -STOP "$p"; done; echo FROZEN; systemctl stop U ...; exit 0
   The systemd IPC (ControlGroup lookup) happens BEFORE the clock check; after it only the shell builtin kill(2) runs,
   signalling every process of the unit's cgroup v2 directly (workers verified: cgroup2fs, ControlGroup
   /system.slice/<unit>.service, 6 processes). Script syntax-checked locally; a nonexistent unit exits 4 doing nothing.
2. Frozen-but-not-stopped: stop results carry ' frozen' per host; planned_relaunch.frozen_any is persisted; once set the
   plan is never withdrawn (frozen workers cannot progress; their progress record only ages) and later stops run without
   a deadline until every unit is confirmed inactive.
Files: controller-v8.diff. Tests (dev A): 92 passed (incl. test_a_freeze_is_never_withdrawn,
test_planned_stop_carries_a_remote_deadline). Answer "Blocking issues: yes/no" + short findings.

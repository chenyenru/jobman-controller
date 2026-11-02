# Round 10: Codex round-9 blocker (probe masked a state-read failure)
Per pid, no pipeline: `if ! line=$(cat /proc/$p/stat 2>/dev/null); then if [ -e /proc/$p ]; then echo UNKNOWN; exit 0; fi;
continue; fi; st=${line##*") "}; st=${st%%" "*}; [ -n "$st" ] || UNKNOWN`. A pid is skipped only when /proc/<pid> is
verifiably gone; any other failure is UNKNOWN; CLEAR needs >= 1 state read and none T/t.
Tests run the real script against a fake cgroup + /proc: all running -> CLEAR; one T -> FROZEN; none readable -> UNKNOWN;
one readable + one present-but-unreadable -> UNKNOWN; one readable + one vanished -> CLEAR; comm with spaces/parens ->
CLEAR (test_controller_recovery-v11.py::test_freeze_probe_script). Files: controller-v11.diff. Dev A: 102 passed.
Answer "Blocking issues: yes/no" + short findings.

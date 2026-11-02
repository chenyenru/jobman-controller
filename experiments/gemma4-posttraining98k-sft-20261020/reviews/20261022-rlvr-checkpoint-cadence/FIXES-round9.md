# Round 9: Codex round-8 blockers
1. verified_unfrozen probe: CLEAR only on positive evidence. The cgroup path lookup must succeed, cgroup.procs must be read
   and non-empty, each process state is read from /proc/<pid>/stat (field after "comm) "), at least one state must be read,
   and none may be T/t; any failure prints UNKNOWN (-> treated as possibly frozen). A pid that vanished between listing and
   reading is skipped (it exited). Tested by running the real script against a fake cgroup and /proc (CLEAR / FROZEN /
   UNKNOWN).
2. A known freeze (frozen_any) finishes the stop without observing (no deadline; frozen workers cannot progress). With an
   unknown freeze state and failed observation the tick does nothing and retries.
Files: controller-v10.diff. Tests (dev A): 99 passed. Answer "Blocking issues: yes/no" + short findings.

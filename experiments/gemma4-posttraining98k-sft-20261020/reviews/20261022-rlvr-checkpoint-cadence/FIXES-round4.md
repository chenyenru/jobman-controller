# Round 4: Codex round-3 blockers
A worker-side gate cannot apply to the attempts that need this relaunch (A and B run entries staged before any such code),
so the guarantee is a deadline measured on the WORKER's clock:
- boundary_now(): a fresh observe() at stop-dispatch time; every worker at the N boundary (optimizer_step == N, microbatch
  == N*accum) AND its progress record's observed_at (written by the entry right after N's update returns) younger than
  RELAUNCH_WINDOW = 200 s. Step N+1 cannot finish earlier than one full step after N's update: rollout + accum microbatches,
  >= ~7.1 min on the fastest layout here (B, v5p-64; A ~12, C ~48). stop_workers' per-host SSH timeout is 180 s, so the
  stop lands <= ~380 s after N's update, before N+1 can complete. (GCP VMs are NTP-synced.)
- EVERY dispatch (first, retries, after a controller restart with an armed plan) runs boundary_now() while all workers are
  active; if it fails the plan is withdrawn (request kept) and re-armed for the next commit. Once any worker is stopped,
  collectives cannot progress, so stopping continues.
- If commits are always too slow for the window, the relaunch simply waits (natural preemption also relaunches on the new
  code); no stop happens outside the window.
Files: controller-v5.diff. Tests (dev A): 90 passed (incl. test_stale_progress_withdraws_the_planned_stop,
test_restart_with_an_armed_plan_revalidates_before_stopping). Answer "Blocking issues: yes/no" + short findings.

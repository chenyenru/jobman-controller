# Experiment status command and hourly digest

User, 2026-10-23: "make one status command. have scheduled digest. let sessions report to me directly."

## Status

```bash
exp-status          # human table (~5 s)
exp-status --json   # same data as JSON
```

`exp-status` is a symlink in `~/.local/bin` to `status.py`. The command is read-only. It shows:

- **Controller:** free disk space, and the TPU recovery service (`jobman-all-ongoing-recovery`): whether it's alive, how old its status file is, and whether the code it runs matches the code on disk.
- **Runs:** for each run registered in `sources.json`: the pool placement, the phase, the latest measured step against the total, and how old that evidence is.
- **Board-only runs:** other ACTIVE Jobman experiments, from the board (`board_status.py`).
- **TPUs:** rebecca TPUs per zone, with queued-resource states and node states.
- **NRP teacher trial:** progress for each full run.

When a run starts or retires, add it to or remove it from `sources.json`. The kinds are:

- `rlvr`: reads `controller.log` and `workers-latest.json`.
- `supervisor`: reads `supervisor-status.json`.
- `nrp`: counts the files in `models/*/responses`.

## Digest

`exp-status --digest` compares the current state with `digest-state.json` and appends to `digest-log.md` on every run. It prints `{"notify": bool, "events": [...], "progress": "..."}`.

Events are meaningful changes only:

- a run is placed on a TPU, or loses one;
- a run records its first measured step, or reaches its last step or completes;
- a run fails again without progress;
- a run's supervisor unit stops;
- a run is placed but its evidence is more than 1 h old;
- free disk drops below 8 GB;
- the recovery service becomes unhealthy;
- an NRP model finishes or becomes blocked.

Conditions that persist fire once, when they first appear.

A dedicated Claude session, "Hourly experiment digest", runs the digest hourly using a self-rescheduling one-shot timer. When `notify` is true, it sends the events to the user as a push notification. If you stop that session, the digest stops; restart it from the session's own instructions.

Tests: `test_status.py`.

## Why the disk check

At 03:34 UTC on 2026-10-23 the controller's root disk filled for a few seconds. `recover_all_ongoing`'s respawn loop died on an ENOSPC status write. The service stayed "active" but stopped restarting its 6 dead workers, so recovery for those slots halted until a manual restart at 03:48. `concurrent_recovery.py` now survives status-write failures; the backup is `concurrent_recovery.py.before-enospc-20261023`.

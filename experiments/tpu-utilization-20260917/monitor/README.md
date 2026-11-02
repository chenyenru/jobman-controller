# Rebecca TPU experiment monitor

User authorization: continue monitoring and managing GSM8K RL-Zero/GRPO, GSM8K synthetic-CoT SFT, and Qwen3 Base DeepScaleR RLVR, maximizing useful v6e/v5p utilization within the existing training safeguards.

The user systemd timer `rebecca-tpu-experiment-monitor.timer` reads the local control board approximately every five minutes. It queues a follow-up to existing task `01a0add8-b6be-7263-90c5-85d9cff8d5da` on changes in available resources, experiment placement, terminal activity, or ten-step progress milestones, and at least every 15 minutes while unfinished. Observations and dispatched messages are serialized. An ambiguous queue timeout stops further message dispatch until reviewed. The timer performs no TPU launch, shutdown, credential staging, or GCS operations itself. The existing task manages experiments through verified workload adapters under its normal permissions.

User notifications: meaningful progress, completion, failure, material capacity change, or required user action only. Unchanged checks should remain quiet. Missing/stale evidence cannot prove either health or failure.

Files:
- `latest.json`: sanitized latest local-board evidence, with original evidence timestamps.
- `last-dispatch.json`: successful daemon queue receipt, when delivery is verified.
- `dispatch-intent.json`: accepted, failed, or ambiguous dispatch state.
- `management-prompt.txt`: exact instructions queued for management.
- `/home/rebecca/tpu-utilization-20260917/status.json`: management outcomes and blockers.

The timer depends on this host's user systemd manager and the local Codex app-server accepting follow-ups. Availability-only SFT checks do not constitute automatic launch. Training recovery remains workload-specific; the manager must finish missing adapters and exact-topology smoke tests before production.

Stop monitoring with:

```bash
systemctl --user disable --now rebecca-tpu-experiment-monitor.timer
```

Inspect with:

```bash
systemctl --user status rebecca-tpu-experiment-monitor.timer
journalctl --user -u rebecca-tpu-experiment-monitor.service -n 20 --no-pager
```

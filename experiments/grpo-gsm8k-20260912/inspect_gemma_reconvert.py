#!/usr/bin/env python3
"""Inspect the tracked Gemma eager reconversion on worker 0."""

import json
import shlex
import subprocess

from jobman.database import Database

from restart_tracked_runs import ALL_RUNS
from stop_exact_gemma_sft import direct_context


REMOTE = r'''
import json
from pathlib import Path
path = Path("/home/rebecca/grpo-gsm8k-20260912/gemma4-base-reconvert-eager-v1.worker-0.status.json")
value = json.loads(path.read_text())
log = path.with_name("gemma4-base-reconvert-eager-v1.worker-0.log")
with log.open("rb") as stream:
  stream.seek(max(0, log.stat().st_size - 262144))
  tail = stream.read().decode(errors="replace")
signals = []
for line in tail.splitlines():
  low = line.lower()
  if any(term in low for term in ("wandb", "fetching", "download", "transforming", "checkpoint", "conversion", "error", "traceback", "elapsed")):
    signals.append(line[-1800:])
keep = ("run_id", "job_id", "state", "phase", "started_at", "updated_at", "last_log_at", "wandb", "wrapper_pid", "child_pid", "exit_code")
print(json.dumps({**{key: value.get(key) for key in keep}, "log_bytes": log.stat().st_size, "signals": signals[-30:], "tail": tail.splitlines()[-20:]}))
'''


def main() -> None:
    context = direct_context(Database(), ALL_RUNS[2])
    result = subprocess.run(
        [*context[0], "python3 -c " + shlex.quote(REMOTE)],
        check=True,
        capture_output=True,
        text=True,
        timeout=45,
    )
    print(result.stdout.strip())


if __name__ == "__main__":
    main()

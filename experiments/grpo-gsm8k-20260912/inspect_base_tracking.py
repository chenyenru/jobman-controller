#!/usr/bin/env python3
"""Read the exact Gemma base worker-0 tracked status over verified direct SSH."""

import json
import shlex
import subprocess

from jobman.database import Database

from restart_tracked_runs import ALL_RUNS
from stop_exact_gemma_sft import direct_context


RUN = ALL_RUNS[2]
REMOTE = r'''
import json
import os
from pathlib import Path
import re
import stat

path = Path("/home/rebecca/grpo-gsm8k-20260912/gemma4-grpo-base-start-v5p128-tracked-r1.worker-0.status.json")
fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
try:
  info = os.fstat(fd)
  if not stat.S_ISREG(info.st_mode):
    raise RuntimeError("status is not a regular file")
  value = json.loads(os.read(fd, 65536))
finally:
  os.close(fd)
keep = ("run_id", "job_id", "worker", "state", "phase", "updated_at",
        "last_log_at", "optimizer_step", "total_optimizer_steps", "wandb",
        "wrapper_pid", "child_pid", "exit_code")
log_path = path.with_name("gemma4-grpo-base-start-v5p128-tracked-r1.worker-0.log")
with log_path.open("rb") as stream:
  stream.seek(max(0, log_path.stat().st_size - 1048576))
  tail = stream.read().decode(errors="replace")
signals = []
for line in tail.splitlines():
  if re.search(r"sample|reward|accuracy|corr=|train loop|wandb|loss", line, re.I):
    signals.append(line[-2000:])
result = {key: value.get(key) for key in keep}
result["log_signals"] = signals[-40:]
print(json.dumps(result))
'''


def main() -> None:
    context = direct_context(Database(), RUN)
    command = "python3 -c " + shlex.quote(REMOTE)
    result = subprocess.run(
        [*context[0], command], check=True, capture_output=True, text=True, timeout=40
    )
    print(result.stdout.strip())


if __name__ == "__main__":
    main()

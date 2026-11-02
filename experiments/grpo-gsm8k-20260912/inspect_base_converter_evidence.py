#!/usr/bin/env python3
"""Extract bounded converter-selection evidence from the stopped Gemma run."""

import shlex
import subprocess

from jobman.database import Database

from restart_tracked_runs import ALL_RUNS
from stop_exact_gemma_sft import direct_context


REMOTE = r'''
from pathlib import Path
import re
path = Path("/home/rebecca/grpo-gsm8k-20260912/gemma4-grpo-base-start-v5p128-tracked-r1.worker-0.log")
pattern = re.compile(r"converter|transfer_state|prefuse_moe|use_weight_converter|weight sync|assignment complete", re.I)
found = []
with path.open(errors="replace") as stream:
  for line in stream:
    if pattern.search(line):
      found.append(line.rstrip()[-2400:])
print("\n".join(found[-120:]))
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
    print(result.stdout)


if __name__ == "__main__":
    main()

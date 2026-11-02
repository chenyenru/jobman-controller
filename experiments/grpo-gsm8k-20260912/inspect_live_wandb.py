#!/usr/bin/env python3
"""Read a bounded metric summary for the current Gemma GRPO W&B run."""

from __future__ import annotations

import argparse
import shlex

from restart_tracked_runs import RUNS, ssh


REMOTE = r'''
import json
import sys
import wandb

run = wandb.Api(timeout=30).run(
    "yec01764/gsm8k-grpo-maxtext-tunix/" + sys.argv[1]
)
rows = run.history(samples=40, pandas=False)
wanted = sorted({
    key
    for row in rows
    for key in row
    if any(word in key.lower() for word in (
        "step", "reward", "loss", "accuracy", "grad_norm"
    ))
})
print(json.dumps({
    "state": run.state,
    "name": run.name,
    "url": run.url,
    "keys": wanted,
    "summary": {key: run.summary.get(key) for key in wanted if key in run.summary},
    "recent": [
        {key: row.get(key) for key in wanted if key in row}
        for row in rows[-5:]
    ],
}, default=str))
'''


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wandb_run_id")
    args = parser.parse_args()
    command = (
        "/home/rebecca/grpo-gsm8k-runtime/venv/bin/python -c "
        + shlex.quote(REMOTE) + " " + shlex.quote(args.wandb_run_id)
    )
    result = ssh(RUNS[0], 0, command, capture=True, timeout=120)
    print(result.stdout.strip())


if __name__ == "__main__":
    main()

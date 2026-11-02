#!/usr/bin/env python3
"""Run a diagnostic command with a small authenticated W&B lifecycle record."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

import wandb


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--job-type", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("missing command after --")

    run = wandb.init(
        project=args.project,
        name=args.run_name,
        job_type=args.job_type,
        config={"command": command, "tracking_schema": 1},
        settings=wandb.Settings(silent=True),
    )
    print(f"WANDB_RUN_URL={run.url}", flush=True)
    started = time.time()
    child = subprocess.Popen(command)
    last_heartbeat = 0.0
    while child.poll() is None:
        now = time.time()
        if now - last_heartbeat >= 60:
            run.log({"diagnostic/elapsed_seconds": now - started})
            last_heartbeat = now
        time.sleep(5)
    elapsed = time.time() - started
    run.log({"diagnostic/elapsed_seconds": elapsed, "diagnostic/exit_code": child.returncode})
    run.finish(exit_code=child.returncode)
    return int(child.returncode or 0)


if __name__ == "__main__":
    sys.exit(main())

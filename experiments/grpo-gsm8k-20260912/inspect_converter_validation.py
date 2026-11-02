#!/usr/bin/env python3
"""Inspect all tracked workers for a Gemma converter validation attempt."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import shlex
import subprocess

from jobman.database import Database

from restart_tracked_runs import ALL_RUNS
from stop_exact_gemma_sft import direct_context


REMOTE = r'''
import json
import os
from pathlib import Path
import subprocess
job = {job!r}
worker = {worker}
status_path = Path(f"/home/rebecca/grpo-gsm8k-20260912/{{job}}.worker-{{worker}}.status.json")
log_path = status_path.with_name(f"{{job}}.worker-{{worker}}.log")
status = json.loads(status_path.read_text()) if status_path.is_file() else None
tail = ""
if log_path.is_file():
  with log_path.open("rb") as stream:
    stream.seek(max(0, log_path.stat().st_size - 131072))
    tail = stream.read().decode(errors="replace")
devices = sorted(Path("/dev/vfio").glob("[0-9]*"), key=lambda p: int(p.name))
probe = subprocess.run(["sudo", "-n", "fuser", *map(str, devices)], capture_output=True, text=True)
print(json.dumps({{
  "worker": worker,
  "status": status,
  "log_bytes": log_path.stat().st_size if log_path.is_file() else None,
  "tail": tail.splitlines()[-35:],
  "device_probe_exit": probe.returncode,
  "device_pids": (probe.stdout + " " + probe.stderr).strip(),
}}))
'''


def inspect(worker: int, job: str, context: list[list[str]]) -> dict:
    code = REMOTE.format(job=job, worker=worker)
    failure = None
    for _ in range(3):
        try:
            result = subprocess.run(
                [*context[worker], "python3 -c " + shlex.quote(code)],
                check=True,
                capture_output=True,
                text=True,
                timeout=45,
            )
            return json.loads(result.stdout)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            failure = repr(exc)
    return {"worker": worker, "inspection_error": failure}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", nargs="?", choices=("original", "eager"))
    parser.add_argument("--attempt", type=int, default=2)
    parser.add_argument("--job", help="inspect an explicit tracked Jobman job id")
    parser.add_argument("--central", action="store_true", help="inspect the user-selected central v6e-32")
    parser.add_argument("--east5", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if not args.job and not args.kind:
        parser.error("kind or --job is required")
    job = args.job or f"gemma4-converter-{args.kind}-wc-v{args.attempt}"
    run = ALL_RUNS[2]
    if args.central:
        from launch_gemma_central import RUN
        run = RUN
    if args.east5:
        from launch_gemma_east5 import RUN
        run = RUN
    context = direct_context(Database(), run)
    rows = []
    with ThreadPoolExecutor(max_workers=16) as executor:
        futures = [executor.submit(inspect, worker, job, context) for worker in range(run["workers"])]
        for future in as_completed(futures):
            rows.append(future.result())
    rows = sorted(rows, key=lambda row: row["worker"])
    if args.full:
        print(json.dumps(rows, sort_keys=True))
        return
    states = {}
    owned = []
    errors = []
    for row in rows:
        state = (row.get("status") or {}).get("state", "NO_STATUS")
        states[state] = states.get(state, 0) + 1
        if row.get("device_probe_exit") == 0 or row.get("device_pids"):
            owned.append(row["worker"])
        if row.get("inspection_error"):
            errors.append({"worker": row["worker"], "error": row["inspection_error"]})
    first = next((row for row in rows if row.get("worker") == 0), {})
    print(json.dumps({
        "job": job,
        "states": states,
        "workers_with_device_owners": owned,
        "inspection_errors": errors,
        "worker0_status": first.get("status"),
        "worker0_tail": first.get("tail", []),
    }, sort_keys=True))


if __name__ == "__main__":
    main()

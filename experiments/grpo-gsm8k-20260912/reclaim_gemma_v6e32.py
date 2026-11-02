#!/usr/bin/env python3
"""Atomically free dead QR slots and recreate Gemma's v6e-32 request."""

from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import time


PROJECT = "vision-mix"
ZONE = "us-east5-b"
DEAD = (
    "rebecca-us-east5-b-v6e8-machine-8",
    "rebecca-us-east5-b-v6e8-machine-10",
    "rebecca-us-east5-b-v6e8-machine-11",
    "rebecca-us-east5-b-v6e8-machine-12",
    "rebecca-us-east5-b-v6e8-machine-13",
)
TARGET = "rebecca-us-east5-b-v6e32-machine-9"


def run(args: list[str], *, check: bool = True, timeout: int = 180):
    return subprocess.run(
        args, check=check, capture_output=True, text=True, timeout=timeout
    )


def gcloud(*args: str, check: bool = True, timeout: int = 180):
    return run(["gcloud", *args], check=check, timeout=timeout)


def verify_dead(name: str) -> None:
    state = gcloud(
        "compute", "tpus", "queued-resources", "describe", name,
        f"--project={PROJECT}", f"--zone={ZONE}",
        "--format=value(state.state)",
    ).stdout.strip()
    if state != "FAILED":
        raise RuntimeError(f"Refusing to delete {name}: queued state is {state}")
    vm = gcloud(
        "compute", "tpus", "tpu-vm", "describe", name,
        f"--project={PROJECT}", f"--zone={ZONE}", check=False,
    )
    if vm.returncode == 0 or "NOT_FOUND" not in vm.stderr:
        raise RuntimeError(f"Refusing to delete {name}: TPU VM absence not proven")


def delete_dead(name: str) -> None:
    gcloud(
        "compute", "tpus", "queued-resources", "delete", name,
        f"--project={PROJECT}", f"--zone={ZONE}", "--quiet", timeout=300,
    )


def target_exists() -> bool:
    result = gcloud(
        "compute", "tpus", "queued-resources", "describe", TARGET,
        f"--project={PROJECT}", f"--zone={ZONE}", check=False,
    )
    return result.returncode == 0


def create_target() -> None:
    for attempt in range(1, 6):
        result = gcloud(
            "compute", "tpus", "queued-resources", "create", TARGET,
            f"--node-id={TARGET}", f"--project={PROJECT}", f"--zone={ZONE}",
            "--accelerator-type=v6e-32", "--runtime-version=v2-alpha-tpuv6e",
            "--spot", "--quiet", check=False, timeout=300,
        )
        if result.returncode == 0 or target_exists():
            return
        if attempt < 5:
            time.sleep(1)
    raise RuntimeError("Freed slots were consumed before Gemma QR creation")


def main() -> None:
    for name in DEAD:
        verify_dead(name)
    with ThreadPoolExecutor(max_workers=len(DEAD)) as executor:
        list(executor.map(delete_dead, DEAD))
    create_target()
    print(json.dumps({"deleted": list(DEAD), "created": TARGET}, sort_keys=True))


if __name__ == "__main__":
    main()

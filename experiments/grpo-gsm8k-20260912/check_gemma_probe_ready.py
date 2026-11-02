#!/usr/bin/env python3
"""Verify the fenced Gemma TPU is idle and inspect exact diagnostic inputs."""

import json

from jobman.database import Database

from restart_tracked_runs import ALL_RUNS, ssh, verify_idle


def main() -> None:
    run = ALL_RUNS[2]
    print(json.dumps(verify_idle(Database(), run), sort_keys=True))
    commands = (
        "du -sh /dev/shm/gemma4-26b-a4b-base 2>/dev/null || true; "
        "test -s /dev/shm/gemma4-26b-a4b-base/model.safetensors.index.json "
        "&& echo HF_PRESENT || echo HF_ABSENT",
        "test -s /home/rebecca/grpo-gsm8k-20260912/"
        "maxtext-cc79eb8b0172849875f9dd767946113dc9c40d28/src/maxtext/"
        "integration/vllm/validate_converter.py && echo VALIDATOR_PRESENT || "
        "echo VALIDATOR_ABSENT",
        "test -s /home/rebecca/grpo-gsm8k-20260912/.hf-token "
        "&& echo HF_TOKEN_PRESENT || echo HF_TOKEN_ABSENT; "
        "df -BG --output=avail /dev/shm /home/rebecca | tail -n +2; "
        "grep -E 'MemTotal|MemAvailable' /proc/meminfo",
    )
    for command in commands:
        result = ssh(run, 0, command, capture=True, timeout=120)
        print(result.stdout.strip())


if __name__ == "__main__":
    main()

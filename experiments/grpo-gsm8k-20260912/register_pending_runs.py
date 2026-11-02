"""Register the three blocked GRPO runs as explicit unassigned pending work."""
import json
import os
from pathlib import Path

import yaml

from jobman.board import BoardRegistry, default_registry_path
from jobman.board_assignments import request_lock
from jobman.database import Database


ROOT = Path("/home/rebecca/grpo-gsm8k-20260912")
CANDIDATE_ACCELERATORS = ["v6e-32", "v6e-64", "v5p-32", "v5p-64", "v5p-128"]
PENDING = (
    {
        "id": "qwen35-a3b-gsm8k-grpo-sft-start-20260912-r1",
        "title": "Qwen3.5 35B-A3B GSM8K GRPO · SFT start",
        "task_kind": "training", "portable_task": str(ROOT / "task-qwen-sft.yaml"),
        "compatible_accelerators": CANDIDATE_ACCELERATORS, "allowed_regions": ["us-east5"],
        "artifact_buckets": {"us-east5": ["rebecca_east5"]},
        "assigned_resource_ids": [], "priority": "high",
    },
    {
        "id": "gemma4-26b-a4b-gsm8k-grpo-base-start-20260912-r1",
        "title": "Gemma 4 26B-A4B GSM8K GRPO · base start",
        "task_kind": "training", "portable_task": str(ROOT / "task-gemma-base.yaml"),
        "compatible_accelerators": CANDIDATE_ACCELERATORS, "allowed_regions": ["us-east5"],
        "artifact_buckets": {"us-east5": ["rebecca_east5"]},
        "assigned_resource_ids": [], "priority": "high",
    },
    {
        "id": "gemma4-26b-a4b-gsm8k-grpo-sft-start-20260912-r1",
        "title": "Gemma 4 26B-A4B GSM8K GRPO · SFT start",
        "task_kind": "training", "portable_task": str(ROOT / "task-gemma-sft.yaml"),
        "compatible_accelerators": CANDIDATE_ACCELERATORS, "allowed_regions": ["us-east5"],
        "artifact_buckets": {"us-east5": ["rebecca_east5"]},
        "assigned_resource_ids": [], "priority": "high",
    },
)


def atomic(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".grpo-pending.tmp")
    try:
        with temporary.open("x") as stream:
            os.chmod(temporary, 0o600)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    database = Database()
    registry_path = default_registry_path(database)
    with request_lock(database.root):
        original = registry_path.read_text()
        payload = yaml.safe_load(original) or {"version": 1, "experiments": []}
        by_id = {item["id"]: item for item in payload.get("experiments", [])}
        for definition in PENDING:
            prior = by_id.get(definition["id"])
            if prior is not None:
                for key, value in definition.items():
                    if key != "compatible_accelerators" and prior.get(key) != value:
                        raise RuntimeError("Existing pending contract differs: " + definition["id"])
                prior["compatible_accelerators"] = list(CANDIDATE_ACCELERATORS)
            if prior is None:
                payload.setdefault("experiments", []).append(definition)
            database.register_experiment_shards(definition["id"], ["gsm8k-grpo"])
        base_id = "qwen35-a3b-gsm8k-grpo-base-start-20260912-r1"
        base = by_id.get(base_id)
        if (base is None or base.get("task_kind") != "training"
                or base.get("allowed_regions") != ["us-east5"]
                or base.get("portable_task") != str(ROOT / "task-qwen-base.yaml")):
            raise RuntimeError("Existing Qwen base launch contract changed")
        base["compatible_accelerators"] = list(CANDIDATE_ACCELERATORS)
        BoardRegistry.model_validate(payload)
        backup = ROOT / "control-board-before-expanded-candidates.yaml"
        if not backup.exists():
            atomic(backup, original)
        atomic(registry_path, yaml.safe_dump(payload, sort_keys=False))
    print(json.dumps({"pending": [item["id"] for item in PENDING]}, indent=2))


if __name__ == "__main__":
    main()

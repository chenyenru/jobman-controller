"""Static checks over a resolved config and traced phase shapes.

Passing this checker is NOT proof of memory fit, rollout correctness, or a
completed smoke. No cloud or training operations are performed here.
"""
import argparse
import hashlib
import json
from pathlib import Path


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate(config, evidence):
    errors = []
    expected = {
        "reward_functions": "correctness_reward", "reward_exact_answer": 1.0,
        "reward_white_space_format_match": 0.0, "reward_exact_format_match": 0.0,
        "reward_partial_format_match": 0.0, "penalty_incorrect_format": 0.0,
        "penalty_incorrect_answer": 0.0, "use_pathways": False,
        "async_scheduling": False, "use_weight_converter": True,
        "enable_wandb": True, "chat_template_path": "",
    }
    for key, value in expected.items():
        if config.get(key) != value:
            errors.append(f"{key}: expected {value!r}, got {config.get(key)!r}")
    for key in ("dataset_processor_path", "reward_functions_path"):
        if Path(config.get(key, "")).name != "rlzero_correctness.py":
            errors.append(f"{key}: custom correctness-only hook is required")
    if config.get("base_config"):
        errors.append("Unresolved base_config: provide the final merged runtime configuration")
    if config.get("rl", {}).get("use_agentic_rollout") is not False:
        errors.append("Agentic rollout can replace the plain prompt; disable it explicitly")
    if evidence.get("resolved_config_sha256") != config_hash(config):
        errors.append("Phase-shape evidence does not match this exact resolved config")
    if evidence.get("source") != "runtime-shape-trace":
        errors.append("Actual runtime phase-shape tracing is required; declared prompt counts are insufficient")
    for phase in ("rollout", "reference_scoring", "actor_forward", "actor_backward"):
        shapes = evidence.get("phases", {}).get(phase)
        if not shapes:
            errors.append(f"{phase}: missing actual sharding constraints")
            continue
        for shape in shapes:
            n, partitions = shape.get("axis_size"), shape.get("mesh_partitions")
            if (type(n) is not int or type(partitions) is not int or
                    n <= 0 or partitions <= 0 or n % partitions):
                errors.append(f"{phase}/{shape.get('name', 'unnamed')}: axis {n} cannot shard over {partitions}")
    if config.get("attention") == "flash":
        for key in ("local_sa_block_q", "local_sa_block_kv", "local_sa_block_kv_compute"):
            value = config.get(key)
            if type(value) is not int or value <= 0:
                errors.append(f"{key}: missing positive flash-attention block size")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resolved_config", type=Path, help="JSON exported after all runtime overrides")
    parser.add_argument("shape_evidence", type=Path)
    args = parser.parse_args()
    errors = validate(json.loads(args.resolved_config.read_text()), json.loads(args.shape_evidence.read_text()))
    print(json.dumps({"static_checks_passed": not errors, "errors": errors,
                      "end_to_end_smoke_verified": False}, indent=2))
    raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()

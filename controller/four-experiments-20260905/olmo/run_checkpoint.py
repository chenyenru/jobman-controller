#!/usr/bin/env python3
"""Run one exact step-100-protocol AIME seed for a native EasyDeL checkpoint."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code" / "workflow"))

import run as base  # noqa: E402
import task_configs  # noqa: E402
from task_configs import AIME_TASK  # noqa: E402


AIME_DATASET_REVISION = "73e1eba765ad5847cdb5d1e2e7aaf7b22b585798"
REPO = os.environ["MODEL_REPO"]
REVISION = os.environ["MODEL_REVISION"]
STEP = int(os.environ["MODEL_STEP"])
ROOT = Path(os.environ["EVAL_WORK"]).resolve()

if STEP not in (20, 40, 80):
    raise RuntimeError(f"unexpected checkpoint step: {STEP}")
if len(REVISION) != 40 or any(c not in "0123456789abcdef" for c in REVISION):
    raise RuntimeError(f"invalid pinned Hugging Face revision: {REVISION!r}")

task_configs.TASK_CONFIGS[AIME_TASK]["revision"] = AIME_DATASET_REVISION

model_path_file = ROOT / "model-path"
if not model_path_file.is_file():
    raise RuntimeError(f"missing pinned local model path: {model_path_file}")
source_model = Path(model_path_file.read_text(encoding="utf-8").strip()).resolve()
if not source_model.is_dir():
    raise RuntimeError(f"missing pinned model snapshot: {source_model}")

# Preserve the immutable Hub snapshot and create only the two compatibility
# edits used by the completed step-100 benchmark.
runtime_model = ROOT / "olmo3-runtime-model"
runtime_model.mkdir(parents=True, exist_ok=True)
for source in source_model.iterdir():
    if source.name in {"config.json", "metadata.json"}:
        continue
    target = runtime_model / source.name
    if os.path.lexists(target):
        if not target.is_symlink() or target.resolve() != source.resolve():
            raise RuntimeError(f"unexpected runtime-model entry: {target}")
        continue
    target.symlink_to(source, target_is_directory=source.is_dir())

source_config = json.loads((source_model / "config.json").read_text(encoding="utf-8"))
if source_config.get("quantization_config", object()) is None:
    source_config.pop("quantization_config")
config_tmp = runtime_model / "config.json.tmp"
config_tmp.write_text(json.dumps(source_config, indent=2, sort_keys=True) + "\n")
config_tmp.replace(runtime_model / "config.json")

source_metadata = json.loads((source_model / "metadata.json").read_text(encoding="utf-8"))
source_sidecar = json.loads(
    (source_model / "olmo3-sft-state.json").read_text(encoding="utf-8")
)
source_metadata["has_optimizer_state"] = False
metadata_path = runtime_model / "metadata.json"
if metadata_path.is_symlink():
    metadata_path.unlink()
metadata_tmp = runtime_model / "metadata.json.tmp"
metadata_tmp.write_text(json.dumps(source_metadata, sort_keys=True) + "\n")
metadata_tmp.replace(metadata_path)

base.MODEL = REPO
base.MODEL_REVISION = REVISION
base.PROTOCOL = f"olmo3-posttraining8k-step{STEP}-aime2225-tailsft-v1"
base.SHARD_COUNT = 1
base.TASKS = (AIME_TASK,)
base.EXPECTED_REQUESTS = 120 * 32
base.EXPECTED_SAMPLES = 120


_original_config = base._config


def checkpoint_config(args):
    config = _original_config(args)
    # This workflow version otherwise leaves the Hub ID in config['model'].
    # Point EasyDeL at the verified local native snapshot (including tokenizer),
    # while preserving the immutable Hub revision in config and final manifest.
    config["model"] = str(runtime_model)
    # Keep outputs made before restoring canonical model-family detection
    # separate; they omitted the validated FP32 RMSNorm / EOS compatibility.
    output = ROOT / "outputs-corrected" / f"seed-{args.seed}" / args.mode
    config["local_output_dir"] = str(output)
    config["publish_output_dir"] = str(output)
    config["prediction_checkpoint_dir"] = str(ROOT / "checkpoints-corrected" / f"seed-{args.seed}")
    # The v6e-32 slice exposes four local chips per worker. This is the only
    # topology adaptation; prompts, sampling, context, and engine settings are
    # unchanged from the completed step-100 evaluation.
    config["axis_dims"] = [int(os.environ["EXPECTED_LOCAL_CHIPS"]), 1, 1, 1, 1]
    config["prediction_checkpoint_interval"] = 8
    config["run_id"] = f"olmo3-posttraining8k-step{STEP}-aime2225-seed-{args.seed}"
    return config


def topology_is_safe(result, expected_process_count, expected_device_count, expected_local_chips):
    """Validate the PJRT-visible collective, not only explicit JAX initialization.

    Cloud TPU's PJRT runtime can discover a multi-host slice without a call to
    ``jax.distributed.initialize``.  In that case ``is_initialized()`` is false
    even though JAX exposes every process and device in the collective.  The
    exact global device ownership map is the fail-closed proof we need here.
    """
    expected_process_devices = {
        str(index): expected_local_chips for index in range(expected_process_count)
    }
    return (
        result["process_count"] == expected_process_count
        and result["device_count"] == expected_device_count
        and result["local_device_count"] == expected_local_chips
        and result["platforms"] == ["tpu"]
        and result["process_device_counts"] == expected_process_devices
        and result["process_index"] in range(expected_process_count)
        and result["local_process_indices"] == [result["process_index"]]
        and (expected_process_count > 1 or not result["distributed_initialized"])
    )


def local_topology():
    import easydel  # noqa: F401
    import jax

    devices = jax.devices()
    local_devices = jax.local_devices()
    process_device_counts = {}
    for device in devices:
        key = str(device.process_index)
        process_device_counts[key] = process_device_counts.get(key, 0) + 1
    result = {
        "distributed_initialized": jax.distributed.is_initialized(),
        "process_count": jax.process_count(),
        "process_index": jax.process_index(),
        "device_count": jax.device_count(),
        "local_device_count": jax.local_device_count(),
        "platforms": sorted({device.platform for device in devices}),
        "process_device_counts": process_device_counts,
        "local_process_indices": sorted({device.process_index for device in local_devices}),
    }
    expected_process_count = int(os.environ["EXPECTED_PROCESS_COUNT"])
    expected_device_count = int(os.environ["EXPECTED_DEVICE_COUNT"])
    expected_local_chips = int(os.environ["EXPECTED_LOCAL_CHIPS"])
    if not topology_is_safe(
        result, expected_process_count, expected_device_count, expected_local_chips
    ):
        raise RuntimeError(f"unsafe TPU worker topology: {result}")
    return result


base._config = checkpoint_config
base._topology = local_topology

# Restore the native training-state model before eSurge construction, exactly
# as in the completed step-100 benchmark.
_original_install_olmes = base._install_minimal_olmes_surface


def install_olmes_and_native_checkpoint(olmes_dir):
    _original_install_olmes(olmes_dir)
    import jax
    from eval import engine

    if not engine._is_olmo3_model(str(runtime_model)):
        raise RuntimeError("local native model path must preserve OLMo3 compatibility detection")
    if tuple(engine._effective_extra_eos_token_ids({"model": str(runtime_model)})) != (100257, 100265):
        raise RuntimeError("OLMo3 EOS compatibility differs from the step-80 reference")

    original_build = engine._build_esurge_with_olmo3_rope_cache

    def build_from_native_state(elm, **kwargs):
        state = elm.build_state(device=None)
        restored_step = int(jax.device_get(state.step))
        final_weights_only = (
            STEP == 118
            and restored_step == 0
            and int(source_sidecar.get("step", -1)) == STEP
            and source_sidecar.get("checkpoint_class") == "final"
        )
        if restored_step != STEP and not final_weights_only:
            raise RuntimeError(f"native checkpoint step mismatch: {restored_step} != {STEP}")
        return original_build(elm, **kwargs)

    engine._build_esurge_with_olmo3_rope_cache = build_from_native_state


base._install_minimal_olmes_surface = install_olmes_and_native_checkpoint


def validate_aime(config):
    root = Path(config["local_output_dir"])
    for name in ("metrics.json", "metrics-all.jsonl"):
        if not (root / name).is_file():
            raise RuntimeError(f"missing final output {name}")
    request_files = list(root.rglob("task-*-requests.jsonl"))
    if len(request_files) != 1:
        raise RuntimeError(f"expected one AIME request file, found {len(request_files)}")
    rows = [json.loads(line) for line in request_files[0].read_text().splitlines() if line]
    if len(rows) != 3840 or {str(row["task_name"]) for row in rows} != {"aime"}:
        raise RuntimeError("AIME request cardinality or identity changed")
    if len({int(row["doc_id"]) for row in rows}) != 120:
        raise RuntimeError("expected exactly 120 distinct AIME problems")
    manifest = {
        "protocol": base.PROTOCOL,
        "model": REPO,
        "model_path": str(runtime_model),
        "immutable_source_model_path": str(source_model),
        "model_revision": REVISION,
        "checkpoint_step": STEP,
        "olmes_revision": base.OLMES_REVISION,
        "aime_dataset_revision": AIME_DATASET_REVISION,
        "seed": config["generation_seed"],
        "tasks": [AIME_TASK],
        "request_count": 3840,
        "sample_count": 120,
        "complete": True,
    }
    (root / "protocol-manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


base._validate_final_output = validate_aime
raise SystemExit(base.main())

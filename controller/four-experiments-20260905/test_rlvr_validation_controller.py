"""Focused safety tests for the automatic RLVR hardware validator."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import rlvr_validation_controller as validation


def context():
    return {"deadline": validation.time.time() + 60, "resource": {
        "resource_id": "queue:0", "tpu_name": "exact-tpu", "project": "vision-mix",
        "zone": "us-east5-b", "accelerator": "v6e-32"}}


def test_validation_uses_system_manager_limits_and_unprivileged_runtime(monkeypatch):
    commands=[]
    monkeypatch.setattr(validation, '_ssh', lambda context,index,command: commands.append(command))
    attempt=dict(remote_stage='/home/rebecca/stage',validation_root='/home/rebecca/validation',
        validation_id='a'*64,bootstrap_root='/home/rebecca/bootstrap',plan_sha='b'*64,
        prompt_cap=1612,checkpoint_base='gs://rebecca_east5/validation')
    validation._launch_phase(context(),attempt,'baseline',0,'boot-id','10.0.0.1:23456')
    command=commands[0]
    assert 'sudo -n systemd-run --wait --pipe --collect --uid=rebecca' in command
    assert '--property=LimitNOFILE=1048576' in command
    assert '--property=LimitMEMLOCK=infinity' in command
    assert 'ulimit' not in command and 'systemd-run --user' not in command


def completed_receipt(path):
    path.write_bytes(validation.canonical({"status": "COMPLETE", "workers": list(range(8))}))
    return path


def test_unpromoted_plan_may_omit_production_validation(tmp_path):
    source = tmp_path / "source.tar.gz"
    source.write_bytes(b"source")
    config = tmp_path / "config.json"
    config.write_bytes(validation.canonical({
        "version": 1, "zone": "us-east5-b", "accelerator": "v6e-32", "worker_count": 8,
        "bootstrap_python": "/home/rebecca/.local/bin/python3.12",
        "hf_token_file": "/home/rebecca/.cache/huggingface/token",
        "source_subdir": "AfterPretraining", "source_sha256": validation.digest(source.read_bytes()),
        "prompt_cap": 1799, "coordinator_port": 23456,
        "checkpoint_dir": "gs://rebecca_east5/afterpretraining/rlvr/run"}))
    launcher = tmp_path / "launcher.py"
    launcher.write_bytes(b"launcher")
    deployment = {"contract": validation.CONTRACT}
    for name, path in (("source", source), ("config", config),
                       ("controller_launcher", launcher)):
        deployment[name] = {"path": str(path), "sha256": validation.digest(path.read_bytes())}
    plan = {"experiment_id": "posttraining88k-rlvr-grpo-20260905", "project": "vision-mix",
            "zone": "us-east5-b", "accelerator": "v6e-32", "reserved_resource_id": "queue:0",
            "tpu_name": "exact-tpu", "deployment": deployment}
    plan_path = tmp_path / "plan.json"
    raw = validation.canonical(plan)
    plan_path.write_bytes(raw)
    loaded, loaded_raw, _, _, _, _ = validation.load_unvalidated_plan({
        "plan_path": str(plan_path), "resource": context()["resource"]})
    assert loaded == plan
    assert loaded_raw == raw


def test_plan_promotion_is_compare_and_swap(tmp_path):
    plan_path = tmp_path / "plan.json"
    original = validation.canonical({"experiment_id": "experiment", "setting": 1})
    plan_path.write_bytes(original)
    receipt = completed_receipt(tmp_path / "receipt.json")

    promoted = validation.promote_plan(plan_path, original, receipt)
    value = json.loads(plan_path.read_bytes())
    assert promoted == value["production_validation"]
    assert promoted["status"] == "COMPLETE"
    assert promoted["receipt"] == {"path": str(receipt.resolve()),
        "sha256": validation.digest(receipt.read_bytes())}

    # A validator holding evidence for old bytes must never overwrite a newer
    # user/controller edit, even when its receipt itself is complete.
    newer = validation.canonical({"experiment_id": "experiment", "setting": 2})
    plan_path.write_bytes(newer)
    with pytest.raises(validation.Blocked, match="plan changed"):
        validation.promote_plan(plan_path, original, receipt)
    assert plan_path.read_bytes() == newer


@pytest.mark.parametrize(("state", "health"), [
    ("CREATING", "HEALTHY"), ("READY", "UNHEALTHY_MAINTENANCE"),
    ("PREEMPTED", "HEALTHY"),
])
def test_fresh_node_rejects_non_ready_or_non_healthy(monkeypatch, state, health):
    node = {"state": state, "health": health, "acceleratorType": "v6e-32",
            "networkEndpoints": [{"ipAddress": f"10.0.0.{i + 1}"} for i in range(8)]}
    monkeypatch.setattr(validation.subprocess, "run", lambda *args, **kwargs:
        SimpleNamespace(returncode=0, stdout=json.dumps(node), stderr=""))
    with pytest.raises(validation.Blocked, match="READY, HEALTHY"):
        validation.fresh_node(context())


def test_bucket_locality_mismatch_is_rejected_from_exact_metadata(monkeypatch):
    seen = []
    def fake_run(command, **kwargs):
        seen.append(command)
        return SimpleNamespace(returncode=0, stdout="EUROPE-WEST4\n", stderr="")
    monkeypatch.setattr(validation.subprocess, "run", fake_run)
    with pytest.raises(validation.Blocked, match="US-EAST5"):
        validation.exact_bucket_location(context())
    assert seen == [["gcloud", "storage", "buckets", "describe", "gs://rebecca_east5",
                     "--project=vision-mix", "--format=value(location)"]]
    assert not any("ls" in command or "cp" in command for command in seen)


def test_duplicate_worker_boot_ids_are_rejected(monkeypatch):
    calls = []
    def fake_ssh(ctx, index, command, cap=None):
        calls.append((index, command))
        return "deadbeef-dead-beef-dead-beefdeadbeef\n"
    monkeypatch.setattr(validation, "_ssh", fake_ssh)
    with pytest.raises(validation.Blocked, match="eight unique"):
        validation.boot_ids(context())
    assert sorted(index for index, _ in calls) == list(range(8))
    assert all(command == "cat -- /proc/sys/kernel/random/boot_id" for _, command in calls)

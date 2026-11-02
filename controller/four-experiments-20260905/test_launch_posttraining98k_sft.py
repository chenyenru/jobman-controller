"""Focused safety-contract tests for the external SFT launcher."""

import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import launch_posttraining98k_sft as launcher


def context(*, phase="probe"):
    profile = "gemma3-1b-pt-posttraining98k"
    value = {
        "version": 1,
        "contract": launcher.CONTRACT,
        "launcher_sha256": hashlib.sha256(Path(launcher.__file__).read_bytes()).hexdigest(),
        "experiment_id": "gemma3-1b-pt-posttraining98k-sft-20260906",
        "shard_id": "full-mixture-seed0",
        "profile": profile,
        "resource": {"resource_id": "q:0", "tpu_name": "exact-v6e8", "project": "vision-mix",
                     "zone": "us-east5-b", "accelerator": "v6e-8",
                     "experiment_id": "gemma3-1b-pt-posttraining98k-sft-20260906"},
        "expected_workers": 1,
        "model": {"repo_id": launcher.SPECS[profile]["model"][0],
                  "revision": launcher.SPECS[profile]["model"][1]},
        "dataset": dict(launcher.DATASET),
        "transport": "direct-hugging-face",
        "gcs_access": False,
        "normalization": "none",
        "wandb": dict(launcher.WANDB),
        "final_repo": launcher.SPECS[profile]["final_repo"],
        "recovery_repo": launcher.SPECS[profile]["final_repo"] + "-full-state-recovery",
        "run": None,
        "lost_run_ids": [],
        "lost_runs": [],
    }
    if phase == "launch":
        value["run"] = {"run_id": "a" * 32, "claim_token": "b" * 32,
                        "resource_id": "q:0", "tpu_name": "exact-v6e8",
                        "zone": "us-east5-b", "created_at": time.time()}
        value["deadline"] = time.time() + 120
        value["resume"] = {"mode": "fresh", "optimizer_step": 0}
    return value


def test_contract_pins_dataset_and_rejects_incomplete_restore():
    value = context(phase="launch")
    assert launcher.validate_context(json.dumps(value), "launch")["dataset"] == launcher.DATASET
    value["dataset"]["revision"] = "c" * 40
    with pytest.raises(RuntimeError, match="immutable SFT launch contract"):
        launcher.validate_context(json.dumps(value), "launch")
    value = context(phase="launch")
    value["resume"] = {"mode": "huggingface", "optimizer_step": 50}
    with pytest.raises(RuntimeError, match="recovery receipt"):
        launcher.validate_context(json.dumps(value), "launch")


def test_contract_accepts_only_exact_lost_run_hf_resume_layout():
    value = context(phase="launch")
    lost = {"run_id": "c" * 32, "claim_token": "d" * 32,
            "experiment_id": value["experiment_id"], "resource_id": "prior-q:7",
            "tpu_name": "prior-exact-v6e8", "zone": "us-east5-b"}
    value["lost_run_ids"] = [lost["run_id"]]
    value["lost_runs"] = [lost]
    value["resume"] = {
        "mode": "huggingface", "transport": "direct-hugging-face", "gcs_access": False,
        "producer_run_id": lost["run_id"], "producer_claim_token": lost["claim_token"],
        "profile": value["profile"], "repo_id": launcher.checkpoint_repo_id(
            value["recovery_repo"], lost["run_id"], 10
        ),
        "revision": "e" * 40, "optimizer_step": 10, "process_count": 1,
        "source_manifest_sha256": "f" * 64, "checkpoint_path_prefix": "workers",
        "checkpoint_manifest_path": "manifest.json", "checkpoint_manifest_sha256": "1" * 64,
        "pointer_repo_id": value["recovery_repo"], "pointer_revision": "2" * 40,
        "pointer_path": f"runs/{lost['run_id']}/latest-recovery.json",
        "pointer_manifest_sha256": "3" * 64,
    }
    assert launcher.validate_context(json.dumps(value), "launch")["resume"] == value["resume"]
    value["resume"]["pointer_repo_id"] = launcher.recovery_pointer_repo_id(
        value["recovery_repo"], lost["run_id"]
    )
    value["resume"]["pointer_path"] = "latest-recovery.json"
    assert launcher.validate_context(json.dumps(value), "launch")["resume"] == value["resume"]
    value["resume"]["pointer_repo_id"] = value["recovery_repo"]
    with pytest.raises(RuntimeError, match="recovery receipt"):
        launcher.validate_context(json.dumps(value), "launch")
    value["resume"]["pointer_repo_id"] = launcher.recovery_pointer_repo_id(
        value["recovery_repo"], lost["run_id"]
    )
    value["resume"]["process_count"] = 8
    with pytest.raises(RuntimeError, match="recovery receipt"):
        launcher.validate_context(json.dumps(value), "launch")


def test_contract_rejects_unapproved_recovery_publication_recompute():
    value = context(phase="launch")
    lost = {
        "run_id": "c" * 32,
        "claim_token": "d" * 32,
        "experiment_id": value["experiment_id"],
        "resource_id": "prior-q:7",
        "tpu_name": "prior-exact-v6e8",
        "zone": "us-east5-b",
        "runtime_failure": "RuntimeError: periodic HF recovery upload failed for worker 0",
    }
    value["lost_run_ids"] = [lost["run_id"]]
    value["lost_runs"] = [lost]
    value["resume"] = {
        "mode": "fresh",
        "optimizer_step": 0,
        "retry_of": lost["run_id"],
        "recompute_reason": "confirmed-direct-hf-recovery-publication-failure",
    }

    with pytest.raises(RuntimeError, match="failed-before-production retry"):
        launcher.validate_context(json.dumps(value), "launch")

    value["lost_runs"][0]["runtime_failure"] = "RuntimeError: unrelated failure"
    with pytest.raises(RuntimeError, match="failed-before-production retry"):
        launcher.validate_context(json.dumps(value), "launch")


@pytest.mark.parametrize(("token_present", "topology_ok", "accepted"), [
    (False, True, True), (True, True, True), (True, False, False),
])
def test_preclaim_probe_reports_token_absence_but_requires_exact_device_topology(
    monkeypatch, token_present, topology_ok, accepted
):
    value = context()
    payload = {
        "index": 0, "observed_at": time.time(), "instance_name": "worker-exact",
        "zone": "us-east5-b", "accelerator": None, "local_device_count": 8,
        "device_topology_ok": topology_ok, "token_present": token_present,
        "runtime_base": launcher.RUNTIME_BASE,
        "runtime_free_bytes": launcher.MIN_RUNTIME_FREE_BYTES,
        "linger_enabled": False,
        "device_idle": True, "assigned_work_active": False, "claim_token": None,
        "state": "ABSENT", "completion": None,
    }
    monkeypatch.setattr(
        launcher, "gcloud",
        lambda *args, **kwargs: "JOBMAN_REMOTE_SFT_PROBE=" + json.dumps(payload),
    )
    if accepted:
        assert launcher.probe_worker(value, 0)["token_present"] is token_present
    else:
        with pytest.raises(RuntimeError, match="metadata identity mismatch"):
            launcher.probe_worker(value, 0)


def test_idle_multihost_local_preflight_marker_skew_is_exactly_retryable(monkeypatch):
    value = context(phase="launch")
    value["expected_workers"] = 2
    claim = value["run"]["claim_token"]
    common = {
        "observed_at": time.time(),
        "device_idle": True,
        "assigned_work_active": False,
        "unit_active": False,
        "claim_token": claim,
        "state": "ABSENT",
        "completion": None,
        "resume": None,
        "hf_recovery_error": None,
        "failed_before_production": None,
        "preproduction_failure_ambiguous": False,
    }
    workers = [
        {**common, "index": 0, "phase": "TRAINING", "preflight_marker_present": True},
        {**common, "index": 1, "phase": "PREFLIGHT", "preflight_marker_present": False},
    ]
    monkeypatch.setattr(launcher, "probe_worker", lambda _context, index: workers[index])

    observed = launcher.probe(value)

    receipt = observed["failed_before_production"]
    assert observed["state"] == "ABSENT"
    assert observed["preproduction_failure_ambiguous"] is False
    assert receipt["failure_kind"] == "multihost-local-preflight-marker-skew"
    assert receipt["marker_present_workers"] == [0]
    payload = {key: item for key, item in receipt.items() if key != "manifest_sha256"}
    assert receipt["manifest_sha256"] == launcher.canonical_sha256(payload)


def test_probe_aggregates_publication_failure_deterministically(monkeypatch):
    value = context(phase="launch")
    value["expected_workers"] = 3
    common = {
        "observed_at": time.time(), "device_idle": True,
        "assigned_work_active": False, "unit_active": False,
        "claim_token": value["run"]["claim_token"], "state": "ABSENT",
        "phase": "TRAINING", "completion": None, "resume": None,
        "hf_recovery_error": None, "failed_before_production": None,
        "preproduction_failure_ambiguous": False,
        "preflight_marker_present": True,
    }
    stage = {
        "version": 1, "run_id": value["run"]["run_id"], "profile": value["profile"],
        "step": 50, "stage": "MODEL_SERIALIZATION_UPLOAD_STARTED",
        "observed_at": time.time(),
    }
    workers = [
        {**common, "index": 0, "publication_failure": "ValueError: upload failed",
         "publication_stage": stage, "runtime_failure": "RuntimeError: trainer exited"},
        {**common, "index": 1, "publication_failure": None, "publication_stage": None,
         "runtime_failure": None},
        {**common, "index": 2, "publication_failure": "ValueError: upload failed",
         "publication_stage": dict(stage), "runtime_failure": "RuntimeError: trainer exited"},
    ]
    monkeypatch.setattr(launcher, "probe_worker", lambda _context, index: workers[index])

    observed = launcher.probe(value)

    assert observed["publication_failure"] == "ValueError: upload failed"
    assert [worker["publication_failure"] for worker in observed["workers"]] == [
        "ValueError: upload failed", None, "ValueError: upload failed",
    ]
    assert observed["publication_stage"] == stage
    assert observed["runtime_failure"] == "RuntimeError: trainer exited"


def test_remote_probe_reads_only_bounded_sanitized_publication_marker(tmp_path, monkeypatch):
    run_id = "a" * 32
    failure = tmp_path / run_id / "hf-publication" / "PUBLICATION_FAILED.txt"
    failure.parent.mkdir(parents=True)
    failure.write_bytes(
        b"RuntimeError:\x00 Authorization: Bearer secret-token hf_abcdefghijk\n"
        + b"x" * 5000
    )
    stage = {
        "version": 1, "run_id": run_id, "profile": "gemma3-1b-pt-posttraining98k",
        "step": 50, "stage": "MODEL_GATHER_STARTED", "observed_at": time.time(),
    }
    (failure.parent / "PUBLICATION_STAGE.json").write_text(json.dumps(stage))
    monkeypatch.setenv("JOBMAN_RUN_ID", run_id)
    monkeypatch.setenv("JOBMAN_CLAIM_TOKEN", "b" * 32)
    monkeypatch.setenv("JOBMAN_LOST_RUNS_JSON", "[]")
    monkeypatch.setenv("JOBMAN_EXPECTED_ACCELERATOR", "v6e-8")
    monkeypatch.setenv("JOBMAN_PROFILE", "gemma3-1b-pt-posttraining98k")
    monkeypatch.setenv("JOBMAN_RUNTIME_BASE", str(tmp_path))

    namespace = {}
    exec(launcher.REMOTE_PROBE.split("trainer_needle=", 1)[0], namespace)

    observed = namespace["publication_failure"]
    assert len(observed) == 1000
    assert observed.endswith(" [truncated]")
    assert "\x00" not in observed and "secret-token" not in observed
    assert "hf_abcdefghijk" not in observed
    assert "[REDACTED]" in observed and "[REDACTED_HF_TOKEN]" in observed
    assert namespace["publication_stage"] == stage


def test_runtime_failure_tail_requires_positive_failed_inactivity(tmp_path, monkeypatch):
    run_id = "a" * 32
    scope_log = tmp_path / run_id / "scope-0.log"
    scope_log.parent.mkdir(parents=True)
    scope_log.write_bytes(
        b"old output\n" * 1000
        + b"HfHubHTTPError: 503 upstream unavailable request id abc\x00 "
          b"Authorization: Bearer secret-token hf_abcdefghijk\n"
        + b"ordinary stack detail\n" * 400
        + b"fatal trainer exit\n"
        + b"RuntimeError: periodic HF recovery upload failed for worker 0\n"
    )
    monkeypatch.setenv("JOBMAN_RUN_ID", run_id)
    monkeypatch.setenv("JOBMAN_CLAIM_TOKEN", "b" * 32)
    monkeypatch.setenv("JOBMAN_LOST_RUNS_JSON", "[]")
    monkeypatch.setenv("JOBMAN_EXPECTED_ACCELERATOR", "v6e-8")
    monkeypatch.setenv("JOBMAN_PROFILE", "gemma3-1b-pt-posttraining98k")
    monkeypatch.setenv("JOBMAN_RUNTIME_BASE", str(tmp_path))
    namespace = {}
    exec(launcher.REMOTE_PROBE.split("trainer_needle=", 1)[0], namespace)

    kwargs = {
        "trainer_active": False, "held": False, "unit_active": False,
        "claimed_active": False, "identity_ok": True,
        "runtime_state": "FAILED", "unit_failed": False,
    }
    observed = namespace["guarded_runtime_failure"](scope_log, **kwargs)

    assert 0 < len(observed) <= 1500
    assert "HfHubHTTPError: 503 upstream unavailable" in observed
    assert "periodic HF recovery upload failed for worker 0" in observed
    assert "ordinary stack detail" not in observed and "secret-token" not in observed
    assert "hf_abcdefghijk" not in observed
    for active_guard in ("trainer_active", "held", "unit_active", "claimed_active"):
        assert namespace["guarded_runtime_failure"](
            scope_log, **{**kwargs, active_guard: True}
        ) is None
    assert namespace["guarded_runtime_failure"](
        scope_log, **{**kwargs, "identity_ok": False, "runtime_state": "RUNNING"}
    ) is None


def test_preclaim_probe_reuses_persisted_marker_skew_only_behind_fresh_idleness(monkeypatch):
    value = context()
    value["expected_workers"] = 2
    lost = {"run_id": "a" * 32, "claim_token": "b" * 32}
    receipt = {
        "producer_run_id": lost["run_id"],
        "claim_token": lost["claim_token"],
        "phase": "PREFLIGHT",
        "preflight_marker_present": False,
        "failure_kind": "multihost-local-preflight-marker-skew",
        "marker_present_workers": [0],
        "worker_count": 2,
        "worker_receipt_sha256": ["c" * 64, "d" * 64],
    }
    receipt["manifest_sha256"] = launcher.canonical_sha256(receipt)
    value["lost_runs"] = [{**lost, "failed_before_production": receipt}]
    common = {
        "observed_at": time.time(),
        "device_idle": True,
        "assigned_work_active": False,
        "unit_active": False,
        "claim_token": lost["claim_token"],
        "state": "ABSENT",
        "completion": None,
        "resume": None,
        "hf_recovery_error": None,
        "preproduction_failure_ambiguous": False,
    }
    workers = [
        {**common, "index": 0, "phase": "TRAINING", "preflight_marker_present": True,
         "failed_before_production": None},
        {**common, "index": 1, "phase": "PREFLIGHT", "preflight_marker_present": False,
         "failed_before_production": {"manifest_sha256": "e" * 64}},
    ]
    monkeypatch.setattr(launcher, "probe_worker", lambda _context, index: workers[index])

    observed = launcher.probe(value)

    assert observed["state"] == "ABSENT"
    assert observed["preproduction_failure_ambiguous"] is False
    assert observed["failed_before_production"] == receipt

    workers[0]["device_idle"] = False
    blocked = launcher.probe(value)
    assert blocked["preproduction_failure_ambiguous"] is True
    assert blocked["failed_before_production"] is None


def test_controller_token_must_be_owned_regular_mode_600(tmp_path):
    token = tmp_path / "token"
    token.write_text("secret")
    token.chmod(0o600)
    assert launcher.validate_controller_token(token) == token
    token.chmod(0o640)
    with pytest.raises(RuntimeError, match="owner/mode/file"):
        launcher.validate_controller_token(token)
    token.chmod(0o600)
    link = tmp_path / "token-link"
    link.symlink_to(token)
    with pytest.raises(RuntimeError, match="owner/mode/file"):
        launcher.validate_controller_token(link)


def test_exact_preproduction_failure_receipt_authorizes_only_bound_retry():
    value = context(phase="launch")
    lost = {"run_id": "c" * 32, "claim_token": "d" * 32,
            "experiment_id": value["experiment_id"], "resource_id": "prior-q:7",
            "tpu_name": "prior-exact-v6e8", "zone": "us-east5-b"}
    value["lost_run_ids"] = [lost["run_id"]]
    value["lost_runs"] = [lost]
    receipt = {
        "producer_run_id": lost["run_id"], "claim_token": lost["claim_token"],
        "phase": "PREFLIGHT", "preflight_marker_present": False, "worker_count": 1,
        "worker_receipt_sha256": ["e" * 64],
    }
    receipt["manifest_sha256"] = launcher.canonical_sha256(receipt)
    value["resume"] = {"mode": "fresh", "optimizer_step": 0, "retry_of": lost["run_id"],
                       "failed_before_production": receipt}
    assert launcher.validate_context(json.dumps(value), "launch")["resume"] == value["resume"]
    value["resume"]["failed_before_production"]["phase"] = "TRAINING"
    with pytest.raises(RuntimeError, match="failed-before-production"):
        launcher.validate_context(json.dumps(value), "launch")


def test_cross_resource_lost_history_is_bound_to_same_experiment():
    value = context()
    lost = {"run_id": "c" * 32, "claim_token": "d" * 32,
            "experiment_id": value["experiment_id"], "resource_id": "prior-q:7",
            "tpu_name": "prior-exact-v6e8", "zone": "us-east5-b"}
    value["lost_run_ids"] = [lost["run_id"]]
    value["lost_runs"] = [lost]

    assert launcher.validate_context(json.dumps(value), "probe")["lost_runs"] == [lost]
    value["lost_runs"][0]["experiment_id"] = "different-experiment"
    with pytest.raises(RuntimeError, match="LOST-run identities"):
        launcher.validate_context(json.dumps(value), "probe")


def test_launch_uses_detached_scope_and_probe_accepts_historical_services(monkeypatch):
    value = context(phase="launch")
    worker = {"index": 0}
    commands = []

    def capture(_context, _index, verb, *args, **_kwargs):
        assert verb == "ssh"
        commands.append(next(arg.removeprefix("--command=") for arg in args
                             if arg.startswith("--command=")))
        return ""

    monkeypatch.setattr(launcher, "gcloud", capture)
    launcher.launch_worker(value, worker, "worker-exact", "f" * 64)

    command = commands[0]
    assert "setsid --fork systemd-run --user --scope --collect" in command
    assert "loginctl enable-linger rebecca" in command
    assert "--property=Type=exec" not in command
    assert "scope-0.log" in command
    assert "SFT_RESUME_JSON=" in command
    assert f"SFT_LOCAL_ROOT={launcher.RUNTIME_BASE}/" in command
    assert "('.scope','.service')" in launcher.REMOTE_PROBE


def test_staging_uses_root_disk_and_reuses_identical_token(monkeypatch, tmp_path):
    value = context(phase="launch")
    capsule = tmp_path / "source.tar.gz"
    capsule.write_bytes(b"capsule")
    token = tmp_path / "token"
    token.write_text("secret")
    calls = []

    def capture(_context, _index, verb, *args, **_kwargs):
        calls.append((verb, args))
        return ""

    monkeypatch.setattr(launcher, "gcloud", capture)
    launcher.stage_worker(value, {"index": 0}, capsule, "a" * 64, "b" * 64, token)

    rendered = "\n".join(" ".join(args) for _verb, args in calls)
    assert launcher.REMOTE_BASE.startswith("/home/rebecca/")
    assert launcher.REMOTE_BASE in rendered
    assert "cmp -s" in rendered


def test_remote_pointer_requires_canonical_hash_and_response_commit(monkeypatch, tmp_path):
    token = tmp_path / "token"
    token.write_text("hf_secret")
    token.chmod(0o600)
    source = launcher.REMOTE_PROBE.split("\nrun_id=", 1)[0].replace(
        "/home/rebecca/.cache/huggingface/token", str(token)
    )
    namespace = {}
    exec(source, namespace)
    monkeypatch.setenv("JOBMAN_RECOVERY_REPO", "dureduck/private-recovery")
    monkeypatch.setenv("JOBMAN_PROFILE", "gemma3-1b-pt-posttraining98k")
    monkeypatch.setenv("JOBMAN_EXPECTED_WORKERS", "1")
    lost = {"run_id": "a" * 32, "claim_token": "b" * 32}
    pointer = {
        "version": 2, "transport": "direct-hugging-face", "gcs_access": False,
        "run_id": lost["run_id"], "profile": "gemma3-1b-pt-posttraining98k",
        "optimizer_step": 10, "process_count": 1, "source_manifest_sha256": "c" * 64,
        "checkpoint_repo_id": launcher.checkpoint_repo_id(
            "dureduck/private-recovery", lost["run_id"], 10
        ), "checkpoint_revision": "d" * 40,
        "checkpoint_path_prefix": "workers", "checkpoint_manifest_path": "manifest.json",
        "checkpoint_manifest_sha256": "e" * 64,
        "contains_model_state": True, "contains_optimizer_state": True,
    }
    pointer["manifest_sha256"] = launcher.canonical_sha256(pointer)

    checkpoint_manifest = {
        "version": 2, "transport": "direct-hugging-face", "gcs_access": False,
        "run_id": lost["run_id"], "profile": pointer["profile"], "optimizer_step": 10,
        "process_count": 1, "source_manifest_sha256": "c" * 64,
        "checkpoint_repo_id": pointer["checkpoint_repo_id"],
        "checkpoint_path_prefix": "workers", "contains_model_state": True,
        "contains_optimizer_state": True,
    }
    checkpoint_manifest["manifest_sha256"] = launcher.canonical_sha256(checkpoint_manifest)
    pointer["checkpoint_manifest_sha256"] = checkpoint_manifest["manifest_sha256"]
    pointer["manifest_sha256"] = launcher.canonical_sha256(
        {key: item for key, item in pointer.items() if key != "manifest_sha256"}
    )

    class Response:
        def __init__(self, payload, revision):
            self.payload = payload
            self.headers = {"x-repo-commit": revision}

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self, _limit):
            return json.dumps(self.payload).encode()

    def urlopen(request, **_kwargs):
        if "/resolve/main/" in request.full_url:
            return Response(pointer, "f" * 40)
        return Response(checkpoint_manifest, "d" * 40)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    resume = namespace["hf_recovery_pointer"](lost)
    assert resume["repo_id"] == pointer["checkpoint_repo_id"]
    assert resume["revision"] == "d" * 40
    assert resume["pointer_revision"] == "f" * 40
    assert resume["pointer_repo_id"] == launcher.recovery_pointer_repo_id(
        "dureduck/private-recovery", lost["run_id"]
    )
    assert resume["pointer_path"] == "latest-recovery.json"

    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *_args, **_kwargs: Response(pointer, ""),
    )
    with pytest.raises(RuntimeError, match="x-repo-commit"):
        namespace["hf_recovery_pointer"](lost)


def test_remote_pointer_falls_back_to_exact_legacy_path_only_when_new_is_absent(
    monkeypatch, tmp_path
):
    token = tmp_path / "token"
    token.write_text("hf_secret")
    token.chmod(0o600)
    source = launcher.REMOTE_PROBE.split("\nrun_id=", 1)[0].replace(
        "/home/rebecca/.cache/huggingface/token", str(token)
    )
    namespace = {}
    exec(source, namespace)
    base_repo = "dureduck/private-recovery"
    monkeypatch.setenv("JOBMAN_RECOVERY_REPO", base_repo)
    monkeypatch.setenv("JOBMAN_PROFILE", "gemma3-1b-pt-posttraining98k")
    monkeypatch.setenv("JOBMAN_EXPECTED_WORKERS", "1")
    lost = {"run_id": "a" * 32, "claim_token": "b" * 32}
    checkpoint_repo = launcher.checkpoint_repo_id(base_repo, lost["run_id"], 10)
    checkpoint_manifest = {
        "version": 3, "transport": "direct-hugging-face", "gcs_access": False,
        "run_id": lost["run_id"], "profile": "gemma3-1b-pt-posttraining98k",
        "optimizer_step": 10, "process_count": 1,
        "source_manifest_sha256": "c" * 64,
        "checkpoint_repo_id": checkpoint_repo,
        "checkpoint_path_prefix": "workers", "checkpoint_layout": "worker-tar-v1",
        "contains_model_state": True, "contains_optimizer_state": True,
    }
    checkpoint_manifest["manifest_sha256"] = launcher.canonical_sha256(
        checkpoint_manifest
    )
    pointer = {
        **checkpoint_manifest,
        "checkpoint_revision": "d" * 40,
        "checkpoint_manifest_path": "manifest.json",
        "checkpoint_manifest_sha256": checkpoint_manifest["manifest_sha256"],
    }
    pointer.pop("manifest_sha256")
    pointer["manifest_sha256"] = launcher.canonical_sha256(pointer)
    calls = []

    def hf_json(repo_id, revision, path, _token, missing_ok=False):
        calls.append((repo_id, revision, path, missing_ok))
        if len(calls) == 1:
            return None, None
        if len(calls) == 2:
            return pointer, "e" * 40
        return checkpoint_manifest, "d" * 40

    namespace["hf_json"] = hf_json
    resume = namespace["hf_recovery_pointer"](lost)
    assert calls[:2] == [
        (
            launcher.recovery_pointer_repo_id(base_repo, lost["run_id"]),
            "main", "latest-recovery.json", True,
        ),
        (
            base_repo, "main",
            f"runs/{lost['run_id']}/latest-recovery.json", True,
        ),
    ]
    assert resume["pointer_repo_id"] == base_repo
    assert resume["pointer_path"] == f"runs/{lost['run_id']}/latest-recovery.json"

    malformed_calls = []
    namespace["hf_json"] = lambda *args, **kwargs: (
        malformed_calls.append((args, kwargs)) or ({"version": 3}, "f" * 40)
    )
    with pytest.raises(RuntimeError, match="canonical manifest hash"):
        namespace["hf_recovery_pointer"](lost)
    assert len(malformed_calls) == 1


def test_remote_recovery_falls_back_only_across_absent_newer_pointers(tmp_path):
    token = tmp_path / "token"
    token.write_text("hf_secret")
    token.chmod(0o600)
    source = launcher.REMOTE_PROBE.split("\nrun_id=", 1)[0].replace(
        "/home/rebecca/.cache/huggingface/token", str(token)
    )
    namespace = {}
    exec(source, namespace)
    older = {"run_id": "a" * 32, "claim_token": "b" * 32}
    newer = {"run_id": "c" * 32, "claim_token": "d" * 32}
    durable = {"mode": "huggingface", "producer_run_id": older["run_id"],
               "optimizer_step": 30}
    calls = []

    def missing_newer(candidate):
        calls.append(candidate["run_id"])
        return None if candidate is newer else durable

    namespace["hf_recovery_pointer"] = missing_newer
    assert namespace["latest_hf_recovery_pointer"]([older, newer]) == durable
    assert calls == [newer["run_id"], older["run_id"]]

    calls.clear()

    def malformed_newer(candidate):
        calls.append(candidate["run_id"])
        if candidate is newer:
            raise RuntimeError("HF pointer canonical manifest hash mismatch")
        return durable

    namespace["hf_recovery_pointer"] = malformed_newer
    with pytest.raises(RuntimeError, match="canonical manifest hash mismatch"):
        namespace["latest_hf_recovery_pointer"]([older, newer])
    assert calls == [newer["run_id"]]


def test_all_worker_barrier_requires_identical_hf_resume(monkeypatch):
    value = context()
    value["expected_workers"] = 2
    resume = {"mode": "huggingface", "optimizer_step": 10}

    def worker(_context, index):
        return {
            "index": index, "state": "ABSENT", "device_idle": True,
            "failed_before_production": None, "preproduction_failure_ambiguous": False,
            "hf_recovery_error": None, "resume": dict(resume),
        }

    monkeypatch.setattr(launcher, "probe_worker", worker)
    assert launcher.probe(value)["resume"] == resume
    monkeypatch.setattr(
        launcher, "probe_worker",
        lambda _context, index: {**worker(_context, index), "resume": {
            **resume, "optimizer_step": 10 + index,
        }},
    )
    result = launcher.probe(value)
    assert result["resume"] is None
    assert result["preproduction_failure_ambiguous"] is True

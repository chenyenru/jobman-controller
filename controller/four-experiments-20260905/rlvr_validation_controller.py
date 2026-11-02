"""Fail-closed automatic hardware validation for the East5 RLVR plan.

The controller operates on one exact, already-created TPU VM.  It has no TPU
lifecycle verbs and never transfers or lists Cloud Storage objects.  The only
Cloud Storage control-plane call reads metadata for the exact checkpoint
bucket before validation is allowed to touch that bucket.

``run(context_path)`` expects an immutable JSON object with this shape::

  {"version": 1, "created_at": 1234, "deadline": 8434,
   "plan_path": "/absolute/rlvr-posttraining88k-plan.json",
   "state_root": "/home/rebecca/.../rlvr-validation-state",
   "jobman_root": "/home/rebecca/.local/state/jobman",
   "hf_token_file": "/home/rebecca/.cache/huggingface/token",
   "resource": {"resource_id": "queue:0", "tpu_name": "name",
                "project": "vision-mix", "zone": "us-east5-b",
                "accelerator": "v6e-32"}}

The caller must create a new context for a new controller attempt.  An
incomplete attempt on the same eight boot incarnations is deliberately not
retried because an interrupted distributed launch is ambiguous.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
from urllib.parse import urlparse
from rlvr_controller_launcher import topology, regional_policy


PROJECT = "vision-mix"
ZONE = "us-east5-b"
ACCELERATOR = "v6e-32"
WORKERS = 8
BUCKET = "rebecca_east5"
BUCKET_LOCATION = "US-EAST5"
CONTRACT = "rlvr-east5-v6e32-controller-v1"
UV_VERSION = "0.8.15"
PYTHON_VERSION = "3.12"
MAX_CONTEXT_AGE = 120
MAX_DEADLINE_SECONDS = 7200
REMOTE_TOKEN = "/home/rebecca/.cache/huggingface/token"


from rlvr_controller_launcher import (partition_workers,partition_node,physical_worker,partition_command,
    partition_environment,logical_accelerator)

class Blocked(RuntimeError):
    """A safety precondition was not positively established."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_exact(path, limit=64 * 1024 * 1024):
    path = Path(path)
    if not path.is_absolute() or path.is_symlink() or not path.is_file():
        raise Blocked("an exact absolute regular local file is required")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise Blocked("exact local input exceeds its size bound")
    return data


def create_once(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        with path.open("xb") as stream:
            os.chmod(path, 0o600)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError as exc:
        raise Blocked("this boot-incarnation validation attempt already exists") from exc
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def _run(command, *, timeout, env=None):
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, env=env)
    if result.returncode:
        # Never include stdout: private bootstrap libraries must not be able to
        # make a credential part of a propagated controller exception.
        raise Blocked("bounded command failed: stderr=" + result.stderr[-800:] + " stdout=" + result.stdout[-2000:])
    return result.stdout


def _remaining(context, cap=None):
    value = int(context["deadline"] - time.time())
    if value <= 0:
        raise Blocked("validation context deadline expired")
    return max(1, min(value, cap)) if cap else value


def _gcloud(resource, verb, *arguments, worker=None, timeout=60):
    if verb not in {"describe", "ssh", "scp"}:
        raise Blocked("TPU lifecycle operations are prohibited")
    command = ["gcloud", "compute", "tpus", "tpu-vm", verb]
    if verb == "scp":
        command.extend(arguments)
    else:
        command.append(resource["tpu_name"])
        command.extend(arguments)
    topology(resource)
    command.extend(["--project=" + PROJECT, "--zone=" + resource['zone']])
    if worker is not None:
        command.append("--worker=" + str(physical_worker(resource,worker)))
    return _run(command, timeout=timeout)


def _ssh(context, index, command, *, cap=None):
    return _gcloud(context["resource"], "ssh", "--command=" + partition_command(context["resource"],index,command), worker=index,
                   timeout=_remaining(context, cap))


def _scp_to(context, index, paths, destination, *, cap=300):
    arguments = [str(path) for path in paths]
    arguments.append(context["resource"]["tpu_name"] + ":" + destination)
    _gcloud(context["resource"], "scp", *arguments, worker=index,
            timeout=_remaining(context, cap))


def _scp_from(context, index, source, destination, *, cap=300):
    remote = context["resource"]["tpu_name"] + ":" + source
    _gcloud(context["resource"], "scp", remote, str(destination), worker=index,
            timeout=_remaining(context, cap))


def load_context(path):
    raw = read_exact(path, 1024 * 1024)
    try:
        context = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise Blocked("validation context is malformed") from exc
    resource = context.get("resource", {})
    topology(resource)
    now = time.time()
    if (context.get("version") != 1
            or resource.get("project") != PROJECT
            or not re.fullmatch(r"[a-z][a-z0-9-]{1,62}", str(resource.get("tpu_name", "")))
            or not isinstance(resource.get("resource_id"), str)
            or type(context.get("created_at")) not in (int, float)
            or not 0 <= now - context["created_at"] <= MAX_CONTEXT_AGE
            or type(context.get("deadline")) not in (int, float)
            or not now < context["deadline"] <= context["created_at"] + MAX_DEADLINE_SECONDS):
        raise Blocked("expired or invalid exact East5 v6e-32 validation context")
    for key in ("plan_path", "state_root", "jobman_root", "hf_token_file"):
        value = Path(str(context.get(key, "")))
        if not value.is_absolute():
            raise Blocked(key + " must be absolute")
    state_root = Path(context["state_root"])
    if state_root == Path("/home/rebecca") or Path("/home/rebecca") not in state_root.parents:
        raise Blocked("validation state root must be a dedicated directory under /home/rebecca")
    token = Path(context["hf_token_file"])
    token_info = token.stat()
    if (token.is_symlink() or not stat.S_ISREG(token_info.st_mode)
            or token_info.st_uid != os.getuid() or stat.S_IMODE(token_info.st_mode) & 0o077
            or not 1 <= token_info.st_size <= 64 * 1024):
        raise Blocked("HF token must be a nonempty owner-only regular local file")
    context["_raw"] = raw
    return context


def load_unvalidated_plan(context):
    raw = read_exact(context["plan_path"], 8 * 1024 * 1024)
    try:
        plan = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise Blocked("RLVR plan is malformed") from exc
    resource = context["resource"]
    spec = topology(resource)
    if "production_validation" in plan:
        raise Blocked("plan already contains production_validation; it is not an unpromoted plan")
    if (plan.get("experiment_id") != regional_policy(resource)['experiment_id']
            or plan.get("project") != PROJECT or plan.get("zone") != resource['zone']
            or plan.get("accelerator") != resource['accelerator']
            or plan.get("reserved_resource_id") != resource["resource_id"]
            or plan.get("tpu_name") != resource["tpu_name"]):
        raise Blocked("plan and exact reserved TPU identity differ")
    deployment = plan.get("deployment", {})
    if deployment.get("contract") != spec['contract']:
        raise Blocked("RLVR controller contract is absent")
    artifacts = {}
    artifact_sha = {}
    for name in ("source", "config", "controller_launcher"):
        spec = deployment.get(name, {})
        if not re.fullmatch(r"[0-9a-f]{64}", str(spec.get("sha256", ""))):
            raise Blocked("artifact digest is absent")
        data = read_exact(spec.get("path"))
        if digest(data) != spec["sha256"]:
            raise Blocked("immutable " + name + " artifact changed")
        artifacts[name] = (Path(spec["path"]), data)
        artifact_sha[name] = spec["sha256"]
    try:
        config = json.loads(artifacts["config"][1])
    except (ValueError, TypeError) as exc:
        raise Blocked("RLVR config is malformed") from exc
    required = {"version": 1, "zone": resource['zone'], "accelerator": logical_accelerator(resource),
                "worker_count": topology(resource)['worker_count'], "bootstrap_python": "/home/rebecca/.local/bin/python3.12",
                "hf_token_file": REMOTE_TOKEN, "source_subdir": "AfterPretraining"}
    if resource['accelerator']=='v5p-128':
        required.update(global_device_count=topology(resource)['device_count'],mesh=topology(resource)['mesh'])
    if any(config.get(key) != value for key, value in required.items()):
        raise Blocked("RLVR config topology/runtime paths differ")
    if (config.get("source_sha256") != artifact_sha["source"]
            or type(config.get("prompt_cap")) is not int
            or not 1 <= config["prompt_cap"] <= 32768
            or type(config.get("coordinator_port")) is not int
            or not 1024 <= config["coordinator_port"] <= 65535):
        raise Blocked("RLVR config does not bind the source/prompt/coordinator")
    checkpoint = str(config.get("checkpoint_dir", ""))
    parsed = urlparse(checkpoint)
    if parsed.scheme != "gs" or parsed.netloc != regional_policy(resource)['bucket'] or not parsed.path.startswith("/afterpretraining/rlvr/"):
        raise Blocked("validation checkpoint root is not the exact East5 bucket namespace")
    payload = dict(plan)
    plan_sha = digest(canonical(payload))
    return plan, raw, artifacts, artifact_sha, config, plan_sha


def fresh_node(context):
    spec=topology(context['resource'])
    workers=spec['worker_count']
    raw = _gcloud(context["resource"], "describe", "--format=json",
                  timeout=_remaining(context, 30))
    try:
        node = partition_node(context["resource"],json.loads(raw))
    except (ValueError, TypeError) as exc:
        raise Blocked("fresh TPU describe returned malformed JSON") from exc
    endpoints = node.get("networkEndpoints", [])
    addresses = [item.get("ipAddress") for item in endpoints if isinstance(item, dict)]
    if (node.get("state") != "READY" or node.get("health") != "HEALTHY"
            or node.get("acceleratorType") != context['resource']['accelerator'] or len(endpoints) != workers
            or len(addresses) != workers
            or any(not re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", str(ip)) for ip in addresses)
            or len(set(addresses)) != workers):
        raise Blocked("fresh TPU must be READY, HEALTHY, matching topology with all unique endpoints")
    return node


def exact_bucket_location(context):
    policy=regional_policy(context['resource'])
    command = ["gcloud", "storage", "buckets", "describe", "gs://" + policy['bucket'],
               "--project=" + PROJECT, "--format=value(location)"]
    # Cold gcloud startup plus the Storage control-plane request can exceed 30
    # seconds even though this is one exact metadata read, not a listing.
    location = _run(command, timeout=_remaining(context, 120)).strip().upper()
    if location != policy['region'].upper():
        raise Blocked("checkpoint bucket location is not exactly " + policy['region'].upper())
    return location


def jobman_guard(context):
    """Revalidate the live assignment and RUNNING capacity hold.

    Imports stay local so this standalone validation module cannot introduce a
    top-level cycle into the production recovery adapter.
    """
    try:
        from jobman.database import Database
        from rlvr_recovery import Adapter
        Adapter(Database(Path(context["jobman_root"])),
                experiment_id=regional_policy(context['resource'])['experiment_id'],
                plan_path=Path(context['plan_path'])).guard(context["resource"])
    except Blocked:
        raise
    except Exception as exc:
        raise Blocked("live Jobman assignment/capacity-hold guard failed: " + str(exc)[:600]) from exc


def boot_ids(context):
    command = "cat -- /proc/sys/kernel/random/boot_id"
    workers=topology(context['resource'])['worker_count']
    with ThreadPoolExecutor(max_workers=workers) as pool:
        values = list(pool.map(lambda index: _ssh(context, index, command, cap=60).strip(),
                               range(workers)))
    if (any(not re.fullmatch(r"[0-9a-f]{8}(?:[0-9a-f-]{0,55}[0-9a-f])?", value)
            for value in values) or len(set(values)) != workers):
        raise Blocked("exactly eight unique current TPU worker boot IDs are required")
    return values


def fence(context, expected_endpoints, expected_boot_ids):
    node = fresh_node(context)
    endpoints = [item["ipAddress"] for item in node["networkEndpoints"]]
    current_boot_ids = boot_ids(context)
    if endpoints != expected_endpoints or current_boot_ids != expected_boot_ids:
        raise Blocked("TPU endpoint or boot incarnation changed during validation")


def _safe_extract(archive, destination):
    destination = Path(destination)
    destination.mkdir(mode=0o700)
    with tarfile.open(archive, "r:gz") as bundle:
        members = bundle.getmembers()
        if (not members or any(item.name.startswith("/") or ".." in Path(item.name).parts
                               or not (item.isfile() or item.isdir()) for item in members)):
            raise Blocked("source archive contains an unsafe member")
        bundle.extractall(destination, members=members)


def _validation_identity(repo, plan_sha, artifact_sha):
    source = ("import json;"
              "from posttraining.rlvr.production_resume import ADAPTER_VERSION,SOURCE_HASHES;"
              "print(json.dumps({'adapter':ADAPTER_VERSION,'runtime_sources':SOURCE_HASHES},"
              "sort_keys=True,separators=(',',':')))" )
    env = dict(os.environ, PYTHONPATH=str(repo), PYTHONNOUSERSITE="1")
    value = json.loads(_run([sys.executable, "-c", source], timeout=30, env=env))
    validation_id = digest(canonical(dict(plan_sha256=plan_sha,
        artifact_sha256=artifact_sha, adapter=value["adapter"],
        runtime_sources=value["runtime_sources"])))
    return validation_id


def _stage_worker(context, attempt, index, expected_boot):
    print(json.dumps(dict(phase='staging',worker=index,status='STARTED',observed_at=time.time())),flush=True)
    remote = attempt["remote_stage"]
    create = ("set -euo pipefail; umask 077; test ! -e " + shlex.quote(remote)
              + "; install -d -m 700 " + shlex.quote(remote))
    _ssh(context, index, create, cap=60)
    _scp_to(context, index, (attempt["source"], attempt["config"],
                             Path(context["hf_token_file"])), remote + "/")
    source_name = Path(attempt["source"]).name
    config_name = Path(attempt["config"]).name
    token_name = Path(context["hf_token_file"]).name
    python = "/home/rebecca/.local/bin/python3.12"
    uv = "/home/rebecca/.local/bin/uv"
    installer = remote + "/uv-installer-" + UV_VERSION + ".sh"
    extract = ("import hashlib,json,tarfile;from pathlib import Path;"
        f"a=Path({(remote+'/'+source_name)!r});c=Path({(remote+'/'+config_name)!r});"
        f"assert hashlib.sha256(a.read_bytes()).hexdigest()=={attempt['source_sha']!r};"
        f"assert hashlib.sha256(c.read_bytes()).hexdigest()=={attempt['config_sha']!r};"
        "t=tarfile.open(a,'r:gz');m=t.getmembers();"
        "assert m and all(not x.name.startswith('/') and '..' not in Path(x.name).parts "
        "and (x.isdir() or x.isfile()) for x in m);"
        f"t.extractall({(remote+'/repo')!r},members=m);t.close()")
    repo = remote + "/repo/AfterPretraining"
    bootstrap_root = attempt["bootstrap_root"] + "-" + str(index)
    entry = repo + "/posttraining/rlvr/bootstrap_full_mixture.sh"
    script = "\n".join((
        "set -euo pipefail", "umask 077",
        "test \"$(cat -- /proc/sys/kernel/random/boot_id)\" = " + shlex.quote(expected_boot),
        "install -d -m 700 /home/rebecca/.cache/huggingface",
        "install -m 600 " + shlex.quote(remote + "/" + token_name) + " " + REMOTE_TOKEN,
        "rm -- " + shlex.quote(remote + "/" + token_name),
        "if ! test -x " + uv + " || ! test \"$(" + uv + " --version)\" = 'uv " + UV_VERSION + "'; then",
        "  test ! -e " + shlex.quote(installer),
        "  curl --fail --location --silent --show-error "
            + shlex.quote("https://astral.sh/uv/" + UV_VERSION + "/install.sh")
            + " --output " + shlex.quote(installer),
        "  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HF_HOME "
            "UV_NO_MODIFY_PATH=1 UV_INSTALL_DIR=/home/rebecca/.local/bin sh " + shlex.quote(installer),
        "fi",
        "test \"$(" + uv + " --version)\" = 'uv " + UV_VERSION + "'",
        "if ! test -x " + python + " || ! " + python
            + " -c " + shlex.quote("import sys;assert sys.version_info[:2]==(3,12)") + "; then",
        "  env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HF_HOME " + uv
            + " python install " + PYTHON_VERSION,
        "fi",
        python + " -c " + shlex.quote("import sys;assert sys.version_info[:2]==(3,12)"),
        "python_real=$(readlink -f " + python + ")",
        "case \"$python_real\" in /home/rebecca/.local/share/uv/python/cpython-3.12.*-linux-x86_64-gnu/bin/python3.12) ;; *) exit 37 ;; esac",
        "test ! -e " + shlex.quote(remote + "/repo"),
        python + " -c " + shlex.quote(extract),
        "RLVR_BOOTSTRAP_PYTHON=\"$python_real\" " + shlex.quote(entry)
            + " --root " + shlex.quote(bootstrap_root) + " --zone " + context['resource']['zone']
            + " --accelerator " + logical_accelerator(context['resource'])
            + " --worker-index " + str(index) + " --hf-token-file " + REMOTE_TOKEN,
        "test \"$(cat -- /proc/sys/kernel/random/boot_id)\" = " + shlex.quote(expected_boot),
    ))
    output = _ssh(context, index, script)
    try:
        result = json.loads(output.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise Blocked("TPU bootstrap returned no exact completion receipt") from exc
    if result.get("status") != "ASSETS_AND_CPU_CONTRACTS_READY" or result.get("production_validated") is not False:
        raise Blocked("TPU bootstrap did not finish in its fail-closed prepared state")
    print(json.dumps(dict(phase='staging',worker=index,status='COMPLETE',observed_at=time.time())),flush=True)
    return index


def _launch_phase(context, attempt, phase, index, expected_boot, coordinator):
    if phase not in {"baseline", "resume"}:
        raise Blocked("unknown validation phase")
    print(json.dumps(dict(phase=phase,worker=index,status='STARTED',observed_at=time.time())),flush=True)
    repo = attempt["remote_stage"] + "/repo/AfterPretraining"
    launcher = repo + "/posttraining/rlvr/launch_hardware_validation.sh"
    root = attempt["validation_root"]
    env = {
        "RLVR_PYTHON": attempt["bootstrap_root"] + "-" + str(index) + "/venv/bin/python",
        "RLVR_ASSET_ROOT": attempt["bootstrap_root"] + "-" + str(index),
        "RLVR_VALIDATION_ROOT": root,
        "RLVR_VALIDATION_ID": attempt["validation_id"],
        "RLVR_PLAN_SHA256": attempt["plan_sha"],
        "RLVR_COORDINATOR_ADDRESS": coordinator,
        "RLVR_PROCESS_INDEX": str(index),
        "RLVR_ZONE": context['resource']['zone'],
        "RLVR_ACCELERATOR": logical_accelerator(context['resource']),
        "RLVR_PROMPT_CAP": str(attempt["prompt_cap"]),
        "RLVR_RECIPE": attempt.get("recipe","posttraining98k-grpo"),
        "RLVR_VALIDATION_CHECKPOINT_BASE": attempt["checkpoint_base"],
        "RLVR_VALIDATION_DEADLINE": str(int(context["deadline"])),
    }
    env.update(partition_environment(context["resource"],index))
    assignments = " ".join(shlex.quote(key + "=" + value) for key, value in env.items())
    # A user manager inherits the SSH login hard limit and cannot raise it.
    # The system manager sets limits before dropping privileges to the SSH user.
    unit = 'rlvr-validation-' + attempt['validation_id'][:20] + '-' + phase + '-' + str(index)
    command = ("set -euo pipefail; test \"$(cat -- /proc/sys/kernel/random/boot_id)\" = "
               + shlex.quote(expected_boot)
               + "; sudo -n systemd-run --wait --pipe --collect --uid=rebecca"
               + " --property=Type=exec --property=UMask=0077 --property=LimitNOFILE=1048576 --property=LimitMEMLOCK=infinity"
               + " --unit=" + shlex.quote(unit) + " /usr/bin/env " + assignments + " "
               + shlex.quote(launcher) + " " + phase
               + "; test \"$(cat -- /proc/sys/kernel/random/boot_id)\" = "
               + shlex.quote(expected_boot))
    _ssh(context, index, command)
    print(json.dumps(dict(phase=phase,worker=index,status='COMPLETE',observed_at=time.time())),flush=True)
    return index


def _parallel(function, workers=WORKERS):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        completed = list(pool.map(function, range(workers)))
    if sorted(completed) != list(range(workers)):
        raise Blocked("not all eight TPU workers completed the bounded phase")


def promote_plan(plan_path, expected_raw, receipt_path):
    """Add COMPLETE validation iff the plan's raw bytes still match.

    The advisory lock serializes validation controllers.  The byte comparison
    is deliberately inside the lock and promotion is one fsync'd replacement.
    """
    plan_path = Path(plan_path)
    receipt_path = Path(receipt_path).resolve()
    receipt_raw = read_exact(receipt_path, 8 * 1024 * 1024)
    receipt = json.loads(receipt_raw)
    if receipt.get("status") != "COMPLETE":
        raise Blocked("aggregated production validation receipt is not COMPLETE")
    lock_path = plan_path.with_name(plan_path.name + ".validation.lock")
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        os.fchmod(fd, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        current = read_exact(plan_path, 8 * 1024 * 1024)
        if current != expected_raw:
            raise Blocked("plan changed after validation began; refusing receipt promotion")
        value = json.loads(current)
        if "production_validation" in value:
            raise Blocked("plan acquired a validation field during this attempt")
        value["production_validation"] = {"status": "COMPLETE", "receipt": {
            "path": str(receipt_path), "sha256": digest(receipt_raw)}}
        promoted = json.dumps(value, indent=2, ensure_ascii=False).encode() + b"\n"
        temporary_fd, temporary = tempfile.mkstemp(prefix=".plan-validation-", dir=plan_path.parent)
        try:
            os.fchmod(temporary_fd, stat.S_IMODE(plan_path.stat().st_mode))
            with os.fdopen(temporary_fd, "wb") as stream:
                stream.write(promoted)
                stream.flush()
                os.fsync(stream.fileno())
            # Re-check after preparing the replacement to narrow the window
            # against writers that do not honor the controller lock.
            if read_exact(plan_path, 8 * 1024 * 1024) != expected_raw:
                raise Blocked("plan changed during atomic receipt promotion")
            os.replace(temporary, plan_path)
            temporary = None
            directory = os.open(plan_path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if temporary is not None and os.path.exists(temporary):
                os.unlink(temporary)
    finally:
        os.close(fd)
    return value["production_validation"]


def run(context_path):
    context = load_context(context_path)
    workers=topology(context['resource'])['worker_count']
    plan, plan_raw, artifacts, artifact_sha, config, plan_sha = load_unvalidated_plan(context)
    jobman_guard(context)
    # This exact metadata check precedes every possible validation GCS payload
    # access.  No bucket/object listing is present anywhere in this controller.
    exact_bucket_location(context)
    node = fresh_node(context)
    endpoints = [item["ipAddress"] for item in node["networkEndpoints"]]
    boots = boot_ids(context)

    state_root = Path(context["state_root"])
    state_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    if state_root.is_symlink():
        raise Blocked("validation state root cannot be a symlink")
    # Locally extract only the already checksum-bound source.  The validation
    # ID comes from constants inside that immutable capsule.
    pre_id = digest(canonical(dict(plan_sha256=plan_sha, artifact_sha256=artifact_sha,
                                   boot_ids=boots)))
    attempt_dir = state_root / pre_id
    try:
        attempt_dir.mkdir(mode=0o700)
    except FileExistsError as exc:
        raise Blocked("this exact eight-boot validation attempt already exists") from exc
    create_once(attempt_dir / "context.json", context["_raw"])
    local_artifacts = {}
    for name, (_, data) in artifacts.items():
        path = attempt_dir / (name + "-" + digest(data))
        create_once(path, data)
        local_artifacts[name] = path
    repo_archive = attempt_dir / "aggregate-source"
    _safe_extract(local_artifacts["source"], repo_archive)
    repo = repo_archive / "AfterPretraining"
    validation_id = _validation_identity(repo, plan_sha, artifact_sha)
    boot_digest = digest(canonical(boots))
    attempt_id = validation_id[:16] + "-" + boot_digest[:16]
    attempt = {
        "source": local_artifacts["source"], "config": local_artifacts["config"],
        "source_sha": artifact_sha["source"], "config_sha": artifact_sha["config"],
        "plan_sha": plan_sha, "prompt_cap": config["prompt_cap"],
        "recipe": config.get("recipe",{}).get("name","posttraining98k-grpo"),
        "validation_id": validation_id,
        "remote_stage": "/home/rebecca/rlvr-validation-stage-" + attempt_id,
        "bootstrap_root": "/home/rebecca/posttraining8k-rlvr-bootstrap-" + artifact_sha["source"],
        "validation_root": "/home/rebecca/posttraining8k-rlvr-validation-" + attempt_id,
        "checkpoint_base": "gs://" + regional_policy(context['resource'])['bucket'] + "/afterpretraining/rlvr/validation/"
                           + validation_id + "/attempts/" + boot_digest,
    }
    create_once(attempt_dir / "boot-fence.json", canonical(dict(
        tpu_name=context["resource"]["tpu_name"], endpoints=endpoints, boot_ids=boots,
        validation_id=validation_id, checkpoint_base=attempt["checkpoint_base"])))

    # A plan match and early guard are not authorization after preparation of
    # local attempt state.  Re-read Jobman immediately before the first remote
    # write so assignment changes or a lost capacity hold fail closed.
    jobman_guard(context)
    fence(context, endpoints, boots)
    _parallel(lambda index: _stage_worker(context, attempt, index, boots[index]), workers)
    fence(context, endpoints, boots)
    coordinator = endpoints[0] + ":" + str(config["coordinator_port"])
    _parallel(lambda index: _launch_phase(context, attempt, "baseline", index,
                                           boots[index], coordinator), workers)
    fence(context, endpoints, boots)
    _parallel(lambda index: _launch_phase(context, attempt, "resume", index,
                                           boots[index], coordinator), workers)
    fence(context, endpoints, boots)

    results_dir = attempt_dir / "worker-results"
    results_dir.mkdir(mode=0o700)
    result_paths = []
    for index in range(workers):
        destination = results_dir / ("resume-" + str(index) + ".json")
        if destination.exists():
            raise Blocked("worker result collection is not create-once")
        _scp_from(context, index, attempt["validation_root"] + "/resume.json", destination)
        os.chmod(destination, 0o600)
        result_paths.append(destination)
    fence(context, endpoints, boots)

    receipt_path = attempt_dir / "production-validation.json"
    if receipt_path.exists():
        raise Blocked("production validation aggregation is not create-once")
    command = [sys.executable, "-m", "posttraining.rlvr.production_validation",
               "--plan", str(context["plan_path"]),
               "--source", str(local_artifacts["source"]),
               "--config", str(local_artifacts["config"]),
               "--controller-launcher", str(local_artifacts["controller_launcher"])]
    for result in result_paths:
        command.extend(["--worker-result", str(result)])
    command.extend(["--output", str(receipt_path)])
    env = dict(os.environ, PYTHONPATH=str(repo), PYTHONNOUSERSITE="1")
    env["RLVR_RECIPE"]=config.get("recipe",{}).get("name","posttraining98k-grpo")
    _run(command, timeout=_remaining(context, 300), env=env)
    promotion = promote_plan(context["plan_path"], plan_raw, receipt_path)
    if context.get('validation_claim'):
        from jobman.database import Database
        from jobman.external import ExternalRuns
        ExternalRuns(Database(Path(context['jobman_root']))).observe(context['validation_claim'],'SUCCEEDED',
            output_uri=str(receipt_path),output_checksum=digest(receipt_path.read_bytes()),
            detail='Partition hardware full-state validation completed and immutable receipt promoted.')
    return {"status": "COMPLETE", "validation_id": validation_id,
            "receipt": promotion["receipt"], "boot_ids": boots}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run(args.context)
    print(json.dumps(result, sort_keys=True, separators=(",", ":")), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

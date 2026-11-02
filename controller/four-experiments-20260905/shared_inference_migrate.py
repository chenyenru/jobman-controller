"""Approved legacy -> unfinished-only inference cutover; never TPU lifecycle.

Preflight retains outputs but sends no signals. Apply pins all four identities,
retains canonical-first, then terminates only exact pidfd-bound evaluator trees.
The shared controller is enabled only after durable final retention and two
successful idle/absence probes at least 30 seconds apart release every old claim.
All copies are local-disk SSH, never GCS. No remote directory discovery occurs.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import copy
import fcntl
import hashlib
import inspect
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time

from jobman.database import Database
from jobman.external import ExternalRuns
import inference_worker as common
import inference_recovery as canonical_adapter
import v4_recovery as replica_adapter
import v4_evaluations as replica
from shared_chunks import SharedChunks, canonical, digest, logical_manifest, _immutable, _local, _mkdir, _fsync_dir, _contained
from shared_inference_controller import atomic, control_root

ACTIVE = {"LAUNCHING", "RUNNING", "UNKNOWN"}
ABSENCE_GAP = 31

# Remote process discovery is confined to kernel /proc. Artifact inspection is
# limited to one pinned manifest and its exact 480 indexed checkpoint paths.
REMOTE = r'''
import json,os,re,signal,sys,time,urllib.request
from pathlib import Path
q=json.loads(sys.argv[1])
req=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})
assert urllib.request.urlopen(req,timeout=10).read().decode().rsplit('/',1)[-1]==q['zone'],'zone mismatch'
boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
assert boot==q['boot_id'],'boot changed after observation'

def info(pid):
    p=Path('/proc')/str(pid)
    try:
        fields=(p/'stat').read_text().rsplit(')',1)[1].split()
        if fields[0]=='Z':return None
        return dict(pid=pid,start_ticks=fields[19],parent=int(fields[1]),uid=p.stat().st_uid)
    except (FileNotFoundError,ProcessLookupError):return None

def same(expected):
    value=info(expected['pid'])
    if value is None:return None
    assert value['start_ticks']==expected['start_ticks'],'PID reused'
    assert value['uid']==os.getuid(),'unexpected process owner'
    return value

expected=q['processes']
assert isinstance(expected,list) and len(expected)<=128
assert all(type(p['pid']) is int and p['pid']>1 and isinstance(p['start_ticks'],str) and p['start_ticks'].isdigit() for p in expected)
family='accel' if q['zone']=='us-central2-b' else 'vfio'
count=4 if family=='accel' else 8
if q['action']=='discover':
    base=Path('/home/rebecca/four-experiments-20260905/olmo')/('step-'+str(q['step']))
    log=base/'v4-replica-20260905/evaluation.log' if family=='accel' else base/'logs/seed-0-corrected.log'
    allowed=base/'v4-replica-20260905/checkpoints/seed-0' if family=='accel' else base/'checkpoints-corrected/seed-0'
    log=local(log);allowed=local(allowed)
    assert log.is_file(),'producer log unavailable'
    with log.open('rb') as stream:
        size=stream.seek(0,2);stream.seek(0);begin=stream.read(16*1024*1024)
        stream.seek(max(0,size-16*1024*1024));end=stream.read(16*1024*1024)
    matches=re.findall(r'(?:to|from) (\S+)/predictions-\d{6}\.jsonl',(begin+b'\n'+end).decode(errors='replace'))
    assert matches,'no generation path in bounded producer log segments'
    directory=local(matches[-1])
    assert directory.parent==allowed,'logged generation escaped exact checkpoint root'
    manifest_path=directory/'manifest.json'
    assert not manifest_path.is_symlink() and manifest_path.is_file() and manifest_path.stat().st_size<=4*1024*1024
    manifest=json.loads(manifest_path.read_bytes())
    assert checkpoint_manifest(manifest,q['step'])==directory.name,'logged generation digest mismatch'
    result=dict(manifest=manifest,generation=directory.name,source='bounded-explicit-producer-log',observed_at=time.time())
elif q['action']=='inspect':
    roots=[]
    for expected_process in expected:
        value=same(expected_process)
        if value is not None:roots.append(value)
    # Freeze every descendant of a verified evaluator/launcher; new descendants
    # discovered later must be preflighted, never hit by a process-group signal.
    all_processes={}
    for p in Path('/proc').iterdir():
        if p.name.isdecimal():
            value=info(int(p.name))
            if value is not None:all_processes[value['pid']]=value
    selected={p['pid']:p for p in roots}
    for _ in range(128):
        extra={pid:value for pid,value in all_processes.items() if value['parent'] in selected and pid not in selected}
        if not extra:break
        assert all(value['uid']==os.getuid() for value in extra.values()),'foreign descendant'
        selected.update(extra)
        assert len(selected)<=128,'unexpected process tree size'
    users=device_pids(family,count)
    assert users is not None,'device ownership unknown'
    assert set(users).issubset(selected),'unattributed TPU device owner'
    for value in selected.values():assert same(value) is not None,'process changed during inspection'
    generation=q['generation']
    assert re.fullmatch('generation-[0-9a-f]{24}',generation)
    base=Path('/home/rebecca/four-experiments-20260905/olmo')/('step-'+str(q['step']))
    base=base/'v4-replica-20260905/checkpoints/seed-0' if family=='accel' else base/'checkpoints-corrected/seed-0'
    directory=local(base/generation)
    manifest_path=local(directory/'manifest.json')
    assert manifest_path.is_file(),'deterministic generation manifest missing'
    manifest=json.loads(manifest_path.read_text())
    assert checkpoint_manifest(manifest,q['step'])==generation,'generation manifest changed'
    assert hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()==q['manifest_sha256'],'producer manifest differs from pinned manifest'
    available=[]
    for i in range(480):
        path=directory/('predictions-%06d.jsonl'%i)
        assert not path.is_symlink(),'symlink checkpoint refused'
        if path.is_file():available.append(i)
    result=dict(processes=sorted(selected.values(),key=lambda value:value['pid']),boot_id=boot,
        device_pids=users,idle=not selected and not users,manifest=manifest,generation=generation,
        available=available,generated_count=len(available)*8,observed_at=time.time())
elif q['action']=='stop':
    assert hasattr(os,'pidfd_open') and hasattr(signal,'pidfd_send_signal'),'race-free pidfd signaling unavailable'
    handles=[]
    try:
        # Validate/open every identity before sending the first signal. A reused
        # numeric PID can never redirect a signal after its pidfd is obtained.
        for expected_process in expected:
            value=same(expected_process)
            if value is None:continue
            fd=os.pidfd_open(value['pid'],0)
            handles.append((value,fd))
            assert same(value) is not None,'process changed while acquiring pidfd'
        assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
        signaled=[]
        for value,fd in handles:
            try:signal.pidfd_send_signal(fd,signal.SIGTERM,None,0);signaled.append(value['pid'])
            except ProcessLookupError:pass
        result=dict(signaled=signaled,boot_id=boot,observed_at=time.time())
    finally:
        for value,fd in handles:os.close(fd)
else:raise RuntimeError('unknown migration action')
print(json.dumps(result,separators=(',',':')))
'''


def remote_source():
    return ("import hashlib,json,re,subprocess\nfrom pathlib import Path\n"
            + "LOCAL_FS=" + repr(common.LOCAL_FS) + "\nREVISIONS=" + repr(common.REVISIONS) + "\n"
            + "\n".join(inspect.getsource(f) for f in
                         (common.local, common.checkpoint_manifest, common.device_pids)) + REMOTE)


def process_key(process):
    return process["pid"], process["start_ticks"]


def assert_same_processes(expected, current):
    if (expected["boot_id"] != current["boot_id"]
            or {process_key(p) for p in expected["processes"]} != {process_key(p) for p in current["processes"]}):
        raise RuntimeError("legacy process identity changed; no signal authorized")


class Migration:
    def __init__(self, db, *, clock=time.time, sleep=time.sleep):
        self.db, self.clock, self.sleep = db, clock, sleep
        self.store = ExternalRuns(db)
        self.canonical = canonical_adapter.Adapter(db)
        self.replica = replica_adapter.Adapter(db)
        self.ledger = SharedChunks(db.root / "shared-inference")
        self.root = control_root(db)
        _mkdir(self.root)
        self.journal_path = self.root / "migration.json"

    def resolve(self):
        targets = []
        for step in (20, 40):
            experiment = canonical_adapter.SPECS[step]["id"]
            for kind, resource, shard, zone in (
                    ("canonical", canonical_adapter.SPECS[step]["initial"], "seed-0", "us-east5-b"),
                    ("v4", replica.resource(step), replica.SHARD, replica.ZONE)):
                rows = [row for row in self.store.rows(experiment)
                        if row["resource_id"] == resource and row["shard_id"] == shard and row["state"] in ACTIVE]
                if len(rows) != 1 or rows[0]["zone"] != zone:
                    raise RuntimeError(f"need one exact active legacy claim for step {step} {kind}")
                run = rows[0]
                current = self.db.resource(resource)
                if not current or current["tpu_name"] != run["tpu_name"]:
                    raise RuntimeError("legacy resource name changed")
                if self.clock() - run["created_at"] < 600:
                    raise RuntimeError("legacy claim launch uncertainty interval not over")
                targets.append({"step": step, "kind": kind, "run": run})
        return targets

    def call(self, target, action, observation):
        run = target["run"]
        request = dict(action=action, zone=run["zone"], step=target["step"],
                       boot_id=observation["boot_id"], processes=observation["processes"],
                       generation=common.checkpoint_manifest(observation["manifest"], target["step"]),
                       manifest_sha256=digest(canonical(observation["manifest"])))
        command = "python3 -c " + shlex.quote(remote_source()) + " " + shlex.quote(json.dumps(request))
        result = subprocess.run(["gcloud", "compute", "tpus", "tpu-vm", "ssh", run["tpu_name"],
                                 "--project=vision-mix", "--zone=" + run["zone"], "--worker=0", "--command=" + command],
                                capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise RuntimeError(f"step {target['step']} {target['kind']} {run['tpu_name']}: exact migration {action} failed: " + result.stderr[-900:])
        return json.loads(result.stdout.strip().splitlines()[-1])

    def cache(self, target, generation):
        root = self.canonical.root(target["step"]) if target["kind"] == "canonical" else self.replica.root(target["run"])
        return _local(root / generation)

    def candidate_manifest(self, target, observation):
        if observation.get("manifest") is not None:
            return observation["manifest"]
        # Exact deterministic fallback when bounded noisy logs no longer contain
        # a generation path. This never searches or guesses among directories.
        root = self.canonical.root(target["step"])
        generation = (root / "generation").read_text()
        if not re.fullmatch(r"generation-[0-9a-f]{24}", generation):
            raise RuntimeError("no immutable canonical generation index")
        manifest = json.loads((root / generation / "manifest.json").read_bytes())
        if common.checkpoint_manifest(manifest, target["step"]) != generation:
            raise RuntimeError("retained canonical manifest mismatch")
        if target["kind"] == "v4":
            manifest = copy.deepcopy(manifest)
            manifest["checkpoint_identity"]["axis_dims"] = [4, 1, 1, 1, 1]
        return manifest

    def snapshot(self, target, *, expected=None):
        run, step = target["run"], target["step"]
        observation = (self.canonical.probe(run, step, run["claim_token"]) if target["kind"] == "canonical"
                       else self.replica.probe(run, step))
        if observation.get("state") not in {"RUNNING", "ABSENT", "SUCCEEDED"}:
            raise RuntimeError("legacy workload state is uncertain")
        if not observation.get("boot_id") or not isinstance(observation.get("processes"), list):
            raise RuntimeError("fresh exact legacy process identity unavailable")
        retained_root = self.canonical.root(step) if target["kind"] == "canonical" else self.replica.root(run)
        fingerprint_path = retained_root / "runtime-fingerprint"
        if (not observation.get("runtime_fingerprint") or not fingerprint_path.is_file()
                or fingerprint_path.read_text() != observation["runtime_fingerprint"]):
            raise RuntimeError("fresh legacy runtime fingerprint differs from retained producer")
        discovered = observation.get("manifest") is None and expected is None
        observation["manifest"] = expected["manifest"] if expected else self.candidate_manifest(target, observation)
        if discovered:
            observation["manifest"] = self.call(target, "discover", observation)["manifest"]
        # Post-stop checks also inspect the exact frozen old descendants, even
        # if legacy process discovery no longer finds a wrapper or runner.
        if expected is not None:
            if observation["boot_id"] != expected["boot_id"]:
                raise RuntimeError("boot changed during migration; final outputs cannot be verified")
            roots = {process_key(p): p for p in observation["processes"] + expected["processes"]}
            observation["processes"] = list(roots.values())
        inspected = self.call(target, "inspect", observation)
        inspected["legacy_state"] = observation["state"]
        inspected["legacy_idle"] = observation.get("idle") is True
        if self.clock() - inspected["observed_at"] > 120 or inspected["observed_at"] > self.clock() + 5:
            raise RuntimeError("migration observation stale or clock-skewed")
        return inspected

    def retain_all(self, target, observation):
        manifest, generation = observation["manifest"], observation["generation"]
        if common.checkpoint_manifest(manifest, target["step"]) != generation:
            raise RuntimeError("generation identity mismatch")
        available = observation["available"]
        if (len(set(available)) != len(available)
                or any(type(n) is not int or not 0 <= n < 480 for n in available)):
            raise RuntimeError("invalid available chunk index")
        cache = self.cache(target, generation)
        _immutable(cache / "manifest.json", json.dumps(manifest, sort_keys=True).encode())
        _immutable(cache.parent / "generation", generation.encode())
        for offset in range(0, len(available), 32):
            batch = [number for number in available[offset:offset + 32]
                     if not _contained(cache, cache / f"predictions-{number:06d}.jsonl").exists()]
            while batch:
                if shutil.disk_usage(self.db.root).free < 1536 * 1024 ** 2 + 512 * 1024 ** 2:
                    raise RuntimeError("insufficient controller disk headroom for safe retention")
                run = target["run"]
                if target["kind"] == "canonical":
                    fetched = self.canonical.call(run, target["step"], "export", generation=generation, numbers=batch)
                else:
                    fetched = self.replica.call(run, target["step"], "export", generation=generation, numbers=batch)
                if not fetched:
                    raise RuntimeError("remote advertised retained chunks were not returned")
                for key, encoded in fetched.items():
                    number = int(key)
                    if number not in batch or key != str(number):
                        raise RuntimeError("unrequested chunk returned")
                    data = base64.b64decode(encoded, validate=True)
                    common.validate_chunk(data, manifest, number)
                    path = _contained(cache, cache / f"predictions-{number:06d}.jsonl")
                    _immutable(path, data)
                    provenance = {"run_id": run["run_id"], "tpu_name": run["tpu_name"],
                                  "region": run["zone"].rsplit("-", 1)[0], "sha256": digest(data),
                                  "migration": True, "canonical_progress": target["kind"] == "canonical"}
                    _immutable(path.with_suffix(".provenance.json"), canonical(provenance))
                batch = [number for number in batch if str(number) not in fetched]
        for number in available:
            path = _contained(cache, cache / f"predictions-{number:06d}.jsonl")
            data = path.read_bytes()
            common.validate_chunk(data, manifest, number)
            provenance = json.loads(_contained(cache, path.with_suffix(".provenance.json")).read_bytes())
            if provenance.get("sha256") != digest(data):
                raise RuntimeError("retained producer provenance checksum mismatch")
        return {"directory": str(cache), "retained": len(available) * 8}

    def import_all(self, targets):
        results = []
        canonical_targets = {target["step"]: target for target in targets if target["kind"] == "canonical"}
        for target in sorted(targets, key=lambda t: (t["kind"] != "canonical", t["step"])):
            observation = target["observation"]
            experiment = target["run"]["experiment_id"]
            canonical_target = canonical_targets[target["step"]]
            canonical_manifest = canonical_target["observation"]["manifest"]
            if digest(canonical(logical_manifest(observation["manifest"]))) != digest(canonical(logical_manifest(canonical_manifest))):
                results.append(self.quarantine_covered_prefix_cache(target, canonical_target))
                continue
            self.ledger.add_experiment(experiment, observation["manifest"])
            results.append(self.ledger.import_directory(experiment, self.cache(target, observation["generation"]),
                {"run_id": target["run"]["run_id"], "resource_id": target["run"]["resource_id"],
                 "tpu_name": target["run"]["tpu_name"], "zone": target["run"]["zone"],
                 "kind": target["kind"], "boot_id": observation["boot_id"],
                 "processes": observation["processes"]}))
        return results

    def quarantine_covered_prefix_cache(self, target, canonical_target):
        """Preserve incompatible legacy duplicates, never mix their protocol.

        This narrow exception is allowed only for observed v4 step20 prefix
        caching=true, and only when every retained prediction already has an
        independently validated completed canonical counterpart. Any unique
        useful work or any other protocol difference blocks the cutover.
        """
        manifest = target["observation"]["manifest"]
        canonical_manifest = canonical_target["observation"]["manifest"]
        normalized = logical_manifest(manifest)
        canonical_normalized = logical_manifest(canonical_manifest)
        if (target["step"] != 20 or target["kind"] != "v4"
                or normalized["checkpoint_identity"].get("enable_prefix_caching") is not True
                or canonical_normalized["checkpoint_identity"].get("enable_prefix_caching") is not False):
            raise RuntimeError("incompatible legacy protocol cannot be imported or silently discarded")
        normalized["checkpoint_identity"]["enable_prefix_caching"] = False
        missing_parser_metadata = ("tool_parser" not in normalized["checkpoint_identity"]
                                   and "tool_parser" in canonical_normalized["checkpoint_identity"]
                                   and canonical_normalized["checkpoint_identity"]["tool_parser"] is None)
        if missing_parser_metadata:
            # This comparison permits archival quarantine only; it does NOT
            # assert the old parser was disabled or change its producer manifest.
            normalized["checkpoint_identity"]["tool_parser"] = None
        if normalized != canonical_normalized:
            raise RuntimeError("legacy replica has another incompatible protocol/request field")
        cache = self.cache(target, target["observation"]["generation"])
        canonical_cache = self.cache(canonical_target, canonical_target["observation"]["generation"])
        chunks = []
        for number in range(480):
            path = _contained(cache, cache / f"predictions-{number:06d}.jsonl")
            if not path.is_file():
                continue
            data = path.read_bytes()
            common.validate_chunk(data, manifest, number)
            counterpart = _contained(canonical_cache, canonical_cache / path.name)
            if not counterpart.is_file():
                raise RuntimeError(f"incompatible v4 step20 chunk {number} has no completed canonical counterpart; cutover blocked")
            canonical_data = counterpart.read_bytes()
            common.validate_chunk(canonical_data, canonical_manifest, number)
            original_provenance = json.loads(_contained(cache, path.with_suffix(".provenance.json")).read_bytes())
            canonical_provenance = json.loads(_contained(canonical_cache, counterpart.with_suffix(".provenance.json")).read_bytes())
            if (original_provenance.get("sha256") != digest(data)
                    or canonical_provenance.get("sha256") != digest(canonical_data)):
                raise RuntimeError("quarantine requires verified original and canonical provenance")
            chunks.append({"chunk_number": number, "original_sha256": digest(data),
                           "canonical_sha256": digest(canonical_data), "original_provenance": original_provenance,
                           "canonical_provenance": canonical_provenance})
        record = {"kind": "protocol-incompatible-duplicate-only-quarantine",
                  "reason": "Legacy v4 step20 enabled prefix caching; canonical disables it. Never normalized or merged.",
                  "legacy_tool_parser_metadata_missing": missing_parser_metadata,
                  "experiment_id": target["run"]["experiment_id"], "source_directory": str(cache),
                  "original_producer_manifest": manifest, "canonical_manifest_sha256": digest(canonical(canonical_manifest)),
                  "all_retained_predictions_have_valid_canonical_counterparts": True, "chunks": chunks}
        receipt = self.root / "quarantine" / (digest(canonical(record)) + ".json")
        _immutable(receipt, canonical(record))
        result = {"quarantined_predictions": len(chunks) * 8, "quarantine_receipt": str(receipt),
                  "reason": "incompatible prefix-cache protocol; all retained chunks covered by canonical"}
        target["quarantine"] = result
        return result

    def save(self, journal):
        atomic(self.journal_path, journal)
        # A stop-intent journal must survive power loss before a signal can be
        # sent. fsync(file) alone does not durably publish a renamed directory entry.
        _fsync_dir(self.root)

    def preflight(self):
        targets = self.resolve()
        def prepare(target):
            print(json.dumps({"phase": "PROBING", "step": target["step"], "kind": target["kind"],
                              "tpu_name": target["run"]["tpu_name"]}), flush=True)
            observation = self.snapshot(target)
            if not observation["processes"] or not observation["device_pids"]:
                raise RuntimeError("expected active exact evaluator/device owner not found")
            target["observation"] = observation
            print(json.dumps({"phase": "RETAINING", "step": target["step"], "kind": target["kind"],
                              "available_predictions": observation["generated_count"]}), flush=True)
            target["retention"] = self.retain_all(target, observation)
            print(json.dumps({"phase": "RETAINED", "step": target["step"], "kind": target["kind"],
                              "retained_predictions": target["retention"]["retained"]}), flush=True)
            return target
        with ThreadPoolExecutor(max_workers=4) as executor:
            targets = list(executor.map(prepare, targets))
        # Validate both experiments and both hardware protocols before any
        # process can receive a signal. First insertion is canonical identity.
        imports = self.import_all(targets)
        journal = {"version": 1, "phase": "PREFLIGHTED", "at": self.clock(), "targets": targets, "imports": imports}
        self.save(journal)
        return journal

    @staticmethod
    def absent(observation):
        return (not observation["processes"] and not observation["device_pids"]
                and observation["idle"] is True and observation["legacy_idle"] is True
                and observation["legacy_state"] in {"ABSENT", "SUCCEEDED"})

    def apply(self):
        existing = json.loads(self.journal_path.read_bytes()) if self.journal_path.is_file() else None
        if existing and existing.get("phase") in {"STOPPING", "STOPPED", "RELEASING"}:
            journal = existing
        elif existing and existing.get("phase") == "ENABLED":
            return existing
        else:
            journal = self.preflight()
        targets = journal["targets"]
        # All four are rechecked as one pre-signal barrier, not check-and-stop
        # target-by-target. A failure here sends no new signals anywhere.
        for target in targets:
            current = self.snapshot(target, expected=target["observation"])
            if not target.get("stop_intent"):
                assert_same_processes(target["observation"], current)
            else:
                old = {process_key(p) for p in target["observation"]["processes"]}
                if not {process_key(p) for p in current["processes"]}.issubset(old):
                    raise RuntimeError("unrecognized process after partial cutover; refusing signals")
            self.retain_all(target, current)
        journal["phase"] = "STOPPING"
        self.save(journal)
        for target in targets:
            if target.get("stop_ack"):
                continue
            # Record intent before dispatch so interrupted SSH can be safely
            # reconciled on rerun without assuming the signal failed.
            target["stop_intent"] = self.clock()
            self.save(journal)
            target["stop_ack"] = self.call(target, "stop", target["observation"])
            self.save(journal)
        journal["phase"] = "STOPPED"
        self.save(journal)
        first = {}
        # Poll exact local kernel identities; no inference from SSH failure.
        # A bounded grace window is diagnostic only, never a lease-steal timer.
        deadline = self.clock() + 180
        while len(first) < len(targets):
            for target in targets:
                token = target["run"]["claim_token"]
                if token in first:
                    continue
                observation = self.snapshot(target, expected=target["observation"])
                self.retain_all(target, observation)
                if self.absent(observation):
                    first[token] = observation
                elif self.clock() >= deadline:
                    raise RuntimeError("exact evaluator or lock still active after SIGTERM; shared controller stays disabled")
            if len(first) < len(targets):
                self.sleep(3)
        # Repeat immutable imports only after every old writer is absent.
        journal["imports_after_stop"] = self.import_all(targets)
        journal["phase"] = "RELEASING"
        self.save(journal)
        for target in targets:
            token = target["run"]["claim_token"]
            current = next(row for row in self.store.rows(target["run"]["experiment_id"]) if row["claim_token"] == token)
            if current["state"] == "LOST":
                continue
            if current["state"] not in ACTIVE:
                raise RuntimeError("old external claim completed/superseded during migration")
            self.store.observe(token, "ABSENT", detail=json.dumps({"phase": "shared-migration-fenced", "evidence": first[token]}), now=first[token]["observed_at"])
        remaining = max(0, max(o["observed_at"] for o in first.values()) + ABSENCE_GAP - self.clock())
        if remaining:
            self.sleep(remaining)
        for target in targets:
            token = target["run"]["claim_token"]
            second = self.snapshot(target, expected=target["observation"])
            if not self.absent(second) or second["observed_at"] - first[token]["observed_at"] < 30:
                raise RuntimeError("second independent absence/idle confirmation failed")
            self.retain_all(target, second)
            current = next(row for row in self.store.rows(target["run"]["experiment_id"]) if row["claim_token"] == token)
            if current["state"] != "LOST":
                current = self.store.observe(token, "ABSENT", detail=json.dumps({"phase": "shared-migration-fenced", "evidence": second}), now=second["observed_at"])
            if current["state"] != "LOST":
                raise RuntimeError("old external claim was not released")
            target["final_absence"] = second
            self.save(journal)
        self.import_all(targets)
        self.ledger.check_integrity()
        atomic(self.root / "control.json", {"enabled": True, "migration": str(self.journal_path),
               "enabled_at": self.clock(), "sampling_schedule": "shared-chunk-seed-v1"})
        _fsync_dir(self.root)
        journal["phase"] = "ENABLED"
        self.save(journal)
        return journal


def summary(journal):
    return {"phase": journal["phase"], "targets": [
        {"step": t["step"], "kind": t["kind"], "tpu_name": t["run"]["tpu_name"],
         "retained_before_stop": t["retention"]["retained"], "signal_acknowledged": bool(t.get("stop_ack")),
         "quarantined_predictions": t.get("quarantine", {}).get("quarantined_predictions", 0),
         "absence_confirmed": bool(t.get("final_absence"))} for t in journal["targets"]]}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--apply", action="store_true")
    parser.add_argument("--wait-lock-seconds", type=float, default=180)
    args = parser.parse_args()
    db = Database()
    with common.local(db.root / "external-inference-controller.lock").open("a") as lock:
        deadline = time.monotonic() + max(0, args.wait_lock_seconds)
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise RuntimeError("active recovery cycle still owns global lock; nothing changed")
                time.sleep(0.5)
        migration = Migration(db)
        result = migration.apply() if args.apply else migration.preflight()
        print(json.dumps(summary(result), sort_keys=True))


if __name__ == "__main__":
    main()

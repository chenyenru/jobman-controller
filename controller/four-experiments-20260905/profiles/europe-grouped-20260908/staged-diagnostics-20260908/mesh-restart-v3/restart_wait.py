"""Wait boundedly for the existing fleet fence, then use the frozen controller.

No lock replacement, controller/source edits, or VM action occurs on import.
Only the explicit preflight/execute/verify CLI dispatches the corresponding
reviewed controller API after the same exclusive fleet lock is acquired.
"""
from contextlib import contextmanager
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import stat
import sys
import time

CONTROLLER=Path('/tmp/geo3k-restart-controller-20260908/restart_controller.py')
CONTROLLER_SHA='4bddb474d8762941dc3bd9b3aba86324f716a352d778b1b27362a000658a145c'
LOCK_PATH=Path('/home/rebecca/.local/state/jobman/external-inference-controller.lock')
LOCK_IDENTITY=(os.makedev(8,1),650605)
MAX_WAIT_SECONDS=300.0
POLL_SECONDS=0.5


class FleetLockRefused(RuntimeError):pass
class FleetLockTimeout(FleetLockRefused):pass


def need(condition,reason):
    if not condition:raise FleetLockRefused(reason)


def identity(info):return info.st_dev,info.st_ino


@contextmanager
def bounded_fleet_lock(path,*,expected_identity,wait_seconds=MAX_WAIT_SECONDS):
    """Acquire one existing inode; timeout never grants authority or replaces it."""
    need(type(wait_seconds) in (int,float) and math.isfinite(wait_seconds) and 0<wait_seconds<=MAX_WAIT_SECONDS,
         'Fleet lock wait must be finite, positive, and at most 300 seconds')
    path=Path(path)
    need(path.is_absolute() and path.resolve()==path,'Fleet lock path must be absolute without symlinks')
    # No O_CREAT: absence/replacement is a fence error, not a new lock namespace.
    descriptor=os.open(path,os.O_RDWR|os.O_NOFOLLOW|os.O_CLOEXEC)
    acquired=False;started=time.monotonic();deadline=started+wait_seconds
    def unchanged():
        opened=os.fstat(descriptor);current=path.stat(follow_symlinks=False)
        need(stat.S_ISREG(opened.st_mode) and stat.S_ISREG(current.st_mode) and
             identity(opened)==identity(current)==tuple(expected_identity) and opened.st_nlink==current.st_nlink==1
             and path.resolve()==path,'Fleet lock inode/path changed; do not bypass the existing fence')
    try:
        while True:
            unchanged()
            remaining=deadline-time.monotonic()
            if remaining<=0:raise FleetLockTimeout('Existing fleet cycle did not release its lock within the bounded wait')
            try:
                fcntl.flock(descriptor,fcntl.LOCK_EX|fcntl.LOCK_NB)
                acquired=True
            except BlockingIOError:
                time.sleep(min(POLL_SECONDS,remaining))
                continue
            unchanged()
            if time.monotonic()>deadline:
                raise FleetLockTimeout('Fleet lock acquisition completed after its bounded deadline')
            yield dict(path=str(path),device=expected_identity[0],inode=expected_identity[1],
                wait_seconds=time.monotonic()-started)
            return
    finally:
        try:
            if acquired:fcntl.flock(descriptor,fcntl.LOCK_UN)
        finally:os.close(descriptor)


def controller_module():
    raw=CONTROLLER.read_bytes()
    need(hashlib.sha256(raw).hexdigest()==CONTROLLER_SHA,'Frozen reviewed restart controller changed')
    name='frozen_geo3k_restart_wait_controller'
    spec=importlib.util.spec_from_file_location(name,CONTROLLER)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    exec(compile(raw,str(CONTROLLER),'exec'),module.__dict__)
    return module


def dispatch(action,inputs,environment,controller,*,wait_seconds=MAX_WAIT_SECONDS):
    need(action in {'preflight','execute','verify'},'Unsupported wrapper action')
    path=Path(environment.root)/'external-inference-controller.lock'
    need(path==LOCK_PATH,'Existing controller fleet-lock path differs')
    # Instance-only override. Controller.execute performs its own owner preflight
    # and then all metadata/action phases while holding this one acquisition.
    environment.lock=lambda:bounded_fleet_lock(path,expected_identity=LOCK_IDENTITY,wait_seconds=wait_seconds)
    if action=='preflight':
        with environment.lock() as lock:
            environment.fence()
            need(environment.intent() is None,'Existing restart intent requires reconciliation')
            owner=environment.healthy_owner()
            return dict(status='OWNER_AND_INSTALLED_MODULE_PREFLIGHT_PASSED',owner=owner,
                lock_wait_seconds=lock['wait_seconds'],restart_intent_created=False,trainer_stopped=False)
    instance=controller.Controller(inputs,environment)
    return instance.execute() if action=='execute' else instance.verify()


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('preflight','execute','verify'))
    parser.add_argument('--preparation',type=Path,required=True)
    parser.add_argument('--final-manifest',type=Path,required=True)
    parser.add_argument('--final-manifest-sha256',required=True)
    parser.add_argument('--lock-wait-seconds',type=float,default=MAX_WAIT_SECONDS)
    args=parser.parse_args(argv)
    need(math.isfinite(args.lock_wait_seconds) and 0<args.lock_wait_seconds<=MAX_WAIT_SECONDS,'Invalid bounded fleet-lock wait')
    controller=controller_module()
    preparation,prep_sha=controller.load_json(args.preparation,with_sha=True)
    manifest=controller.load_json(args.final_manifest,expected=args.final_manifest_sha256)
    inputs=controller.validate_inputs(preparation,manifest,args.final_manifest_sha256,preparation_file_sha256=prep_sha)
    environment=controller.LiveEnvironment(inputs)
    result=dispatch(args.action,inputs,environment,controller,wait_seconds=args.lock_wait_seconds)
    print(json.dumps(result,sort_keys=True,indent=2),flush=True)
    return result


if __name__=='__main__':
    try:main()
    except Exception as error:
        print(json.dumps(dict(status='REFUSED_OR_UNKNOWN',error_type=type(error).__name__,
            reason=str(error) if isinstance(error,FleetLockRefused) else 'Retain claim and reconcile existing exact restart metadata')),file=sys.stderr)
        raise SystemExit(1)

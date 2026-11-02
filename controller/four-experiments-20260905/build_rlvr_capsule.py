"""Build create-once deterministic RLVR source/config launch artifacts."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile
from rlvr_controller_launcher import TOPOLOGIES, topology, regional_policy

REPO=Path('/home/rebecca/repo/AfterPretraining')
FILES=(
    'posttraining/tpu_partition.py','posttraining/__init__.py','posttraining/rlvr/__init__.py','posttraining/rlvr/bootstrap_full_mixture.py',
    'posttraining/rlvr/bootstrap_full_mixture.sh','posttraining/rlvr/continuation.py',
    'posttraining/rlvr/diagnostic_trainer.py','posttraining/rlvr/diagnostics.py',
    'posttraining/rlvr/embedding_sharding.py','posttraining/rlvr/full_mixture.py',
    'posttraining/rlvr/launch_full_mixture.sh','posttraining/rlvr/launch_hardware_validation.sh',
    'posttraining/rlvr/overfit.py','posttraining/rlvr/production_finalize.py',
    'posttraining/rlvr/production_resume.py','posttraining/rlvr/production_runtime.py',
    'posttraining/rlvr/production_validation.py','posttraining/rlvr/runtime.py','posttraining/rlvr/topology.py',
    'posttraining/rlvr/recipe.py','posttraining/rlvr/rlzero_trainer.py','posttraining/rlvr/sampling_logps.py',
    'posttraining/rlvr/sequential_grpo.py','posttraining/rlvr/smoke.py',
    'posttraining/rlvr/test/__init__.py','posttraining/rlvr/test/check_runtime.py',
    'posttraining/rlvr/test/check_sequential_runtime.py','posttraining/rlvr/test/check_embedding_sharding_runtime.py',
    'posttraining/rlvr/test/test_continuation.py','posttraining/rlvr/test/test_diagnostic_trainer.py',
    'posttraining/rlvr/test/test_diagnostics.py','posttraining/rlvr/test/test_full_mixture.py',
    'posttraining/rlvr/test/test_overfit.py','posttraining/rlvr/test/test_runtime.py',
    'posttraining/rlvr/test/test_smoke.py','data/__init__.py','data/answers.py',
    'eval/__init__.py','eval/easydel_compat.py','eval/olmo3_rmsnorm_compat.py',
    'posttraining/sft/__init__.py','posttraining/sft/profiles.py','posttraining/sft/checkpoint_config.py')


def immutable(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    try:
        with path.open('xb') as stream:stream.write(data)
    except FileExistsError:
        if path.read_bytes()!=data:raise RuntimeError('refusing to replace a different launch artifact')


def capsule(repo=REPO):
    buffer=io.BytesIO()
    with gzip.GzipFile(fileobj=buffer,mode='wb',mtime=0,filename='') as compressed:
        with tarfile.open(fileobj=compressed,mode='w') as archive:
            for relative in FILES:
                path=repo/relative
                data=path.read_bytes()
                info=tarfile.TarInfo('AfterPretraining/'+relative);info.size=len(data);info.mtime=0
                info.uid=info.gid=0;info.uname=info.gname='';info.mode=0o755 if relative.endswith('.sh') else 0o644
                archive.addfile(info,io.BytesIO(data))
    return buffer.getvalue()


def build(output,*,prompt_cap,bootstrap_python='/home/rebecca/.local/bin/python3.12',accelerator='v6e-32',zone=None):
    if type(prompt_cap) is not int or not 1<=prompt_cap<=32768:raise ValueError('measured prompt cap required')
    if accelerator not in TOPOLOGIES:raise ValueError('unsupported RLVR topology')
    resource=dict(accelerator=accelerator,zone=zone or TOPOLOGIES[accelerator]['zone'])
    spec=topology(resource);policy=regional_policy(resource)
    archive=capsule();source=output/'rlvr-source.tar.gz';immutable(source,archive)
    config=dict(version=1,zone=spec['zone'],accelerator=accelerator,worker_count=spec['worker_count'],
        global_device_count=spec['device_count'],mesh=spec['mesh'],
        source_sha256=hashlib.sha256(archive).hexdigest(),source_subdir='AfterPretraining',
        bootstrap_root_scheme='source-sha256-worker-v1',
        bootstrap_python=bootstrap_python,hf_token_file='/home/rebecca/.cache/huggingface/token',
        prompt_cap=prompt_cap,learning_rate=1e-6,beta=0.04,checkpoint_every=25,
        checkpoint_dir='gs://'+policy['bucket']+'/afterpretraining/rlvr/olmo3-base-posttraining98k-'+
            ('europe-v6e32-' if policy['region']=='europe-west4' else '')+'20260907-r1',
        coordinator_port=23456,final_repo=policy['final_repo'])
    data=json.dumps(config,sort_keys=True,separators=(',',':')).encode()+b'\n'
    target=output/'rlvr-config.json';immutable(target,data)
    return dict(source=source,source_sha256=config['source_sha256'],config=target,
                config_sha256=hashlib.sha256(data).hexdigest())


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prompt-cap',type=int,required=True);parser.add_argument('--bootstrap-python',default='/home/rebecca/.local/bin/python3.12')
    parser.add_argument('--accelerator',choices=tuple(TOPOLOGIES),default='v6e-32')
    parser.add_argument('--zone')
    args=parser.parse_args(argv);print(json.dumps({k:str(v) for k,v in build(args.output,prompt_cap=args.prompt_cap,
        bootstrap_python=args.bootstrap_python,accelerator=args.accelerator,zone=args.zone).items()},sort_keys=True));return 0


if __name__=='__main__':raise SystemExit(main())

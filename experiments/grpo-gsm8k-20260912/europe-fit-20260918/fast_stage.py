"""Reuse verified staging on the same selected TPU; strict existing SSH trust."""
import hashlib,json,shlex,subprocess,sys
from pathlib import Path


def install(x):
    sys.path.insert(0,'/home/rebecca/controller/four-experiments-20260905')
    from board_cloud_reader import ExactTpuReader
    from jobman.board_probe import _known_host_aliases
    identity=x.Database().resource_observation_identity(x.RESOURCE)
    if identity['tpu_name']!=x.TPU:raise ValueError('Selected TPU changed')
    node=ExactTpuReader().describe(identity)
    endpoint=node['networkEndpoints'][0]
    ip=endpoint.get('accessConfig',{}).get('externalIp') or endpoint['ipAddress']
    alias=_known_host_aliases(node,1,Path('/home/rebecca/.ssh/google_compute_known_hosts'))[0]
    opts=['-i','/home/rebecca/.ssh/google_compute_engine','-o','BatchMode=yes',
          '-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile=/home/rebecca/.ssh/google_compute_known_hosts',
          '-o','HostKeyAlias='+alias,'-o','ConnectTimeout=15']
    def ssh(code,timeout=180):
        return subprocess.run(['ssh',*opts,'rebecca@'+ip,code],text=True,capture_output=True,check=True,timeout=timeout).stdout
    x.ssh=ssh
    def stage(store,receipt):
        x.current(store,receipt)
        assets=Path('/home/rebecca/gemma4-26b-gsm8k-20260911/model-assets')
        files=[x.ROOT/n for n in x.NAMES]+[assets/n for n in ('config.json','generation_config.json','model.safetensors.index.json','processor_config.json','tokenizer.json','tokenizer_config.json')]
        hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        check="import pathlib,hashlib,json,netrc; expected="+repr(hashes)+"; assert netrc.netrc('/home/rebecca/.netrc').authenticators('api.wandb.ai')[2]; print(json.dumps([p for p,h in expected.items() if not pathlib.Path(p).exists() or hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()!=h]))"
        missing=json.loads(ssh('python3 -c '+shlex.quote(check)))
        for parent in sorted({str(Path(p).parent) for p in missing}):
            paths=[p for p in missing if str(Path(p).parent)==parent]
            ssh('mkdir -p '+shlex.quote(parent))
            subprocess.run(['scp',*opts,'--',*paths,'rebecca@'+ip+':'+parent+'/'],text=True,capture_output=True,check=True,timeout=180)
        if json.loads(ssh('python3 -c '+shlex.quote(check))):raise ValueError('Staged source checksum mismatch')
        ssh('chmod 700 '+shlex.join([str(x.ROOT/n) for n in ('external_entry.sh','run_nonpathways.sh','tracked_entry.py')]))
        receipt['phase']='STAGED';receipt['changed_files']=missing;x.write(x.RECEIPT,receipt)
    x.stage=stage

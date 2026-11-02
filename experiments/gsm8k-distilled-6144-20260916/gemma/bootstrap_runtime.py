"""Build the pinned SFT runtime on its prepared worker; no training or credentials."""
import fcntl,hashlib,json,os,platform,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
WORK=Path('/home/rebecca/gemma4-cot6144-runtime')
MAXTEXT='cc79eb8b0172849875f9dd767946113dc9c40d28'
TUNIX='c4ec573d29e4c3a3955b348256d464b119c8a6d1'

def requirements(provenance):
    import re
    if provenance['python']!='3.12.14':raise ValueError('Unvalidated Python version')
    rows=provenance['distributions'];seen=set();lines=[]
    for row in rows:
        name=row['name'];version=row['version'];key=name.lower().replace('_','-')
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',name) or not re.fullmatch(r'[A-Za-z0-9.+!_-]+',version) or key in seen:raise ValueError('Invalid or duplicate package pin')
        seen.add(key)
        if key not in ('maxtext','google-tunix'):lines.append(name+'=='+version)
    if not {'maxtext','google-tunix','jax','jaxlib','libtpu'}<=seen:raise ValueError('Required runtime pins missing')
    return '\n'.join(sorted(lines))+'\n'

def main():
    from regional_checkpoint import local_tree
    from launch_once import validate_binding
    from checkpoint_lifecycle import atomic
    a=json.loads((ROOT/'saved-attempt.json').read_text())
    # Identity binding here is additional to controller's fenced transport.
    e={k:a[k] for k in ['run_id','resource_id','cloud_node_id','cloud_create_time','identity']}
    validate_binding(a,e,os.environ)
    if platform.python_version()!='3.12.14':raise ValueError('Bootstrap must use staged Python3.12.14')
    local_tree(ROOT)
    if WORK.resolve()!=WORK:raise ValueError("Runtime path is not canonical")
    local_tree(WORK if WORK.exists() else WORK.parent)
    uv=os.environ["SFT_UV"]
    if subprocess.check_output([uv,"--version"],text=True,timeout=10).strip().split()[:2]!=["uv","0.12.15"]:raise ValueError("Pinned builder uv0.12.15 required")
    with (ROOT/'worker-launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        subprocess.run(['python3',str(ROOT/'device_guard.py')],check=True,timeout=30)
        WORK.mkdir(parents=True,exist_ok=True)
        prov=json.loads((ROOT/'runtime-installed-provenance.json').read_text());pins=requirements(prov)
        source=ROOT/'runtime-source-review/prepared/sharding_utils.py'
        if hashlib.sha256(source.read_bytes()).hexdigest()!=prov['sharding_sha256']:raise ValueError('Prepared patch changed')
        inputs=hashlib.sha256((pins+prov['sharding_sha256']+MAXTEXT+TUNIX).encode()).hexdigest()
        owner=WORK/'bootstrap-owner.json'
        if owner.exists() and json.loads(owner.read_text())!={'run_id':a['run_id'],'inputs_sha256':inputs}:raise ValueError('Existing runtime belongs to another setup')
        if not owner.exists():
            with owner.open('x') as f:json.dump({'run_id':a['run_id'],'inputs_sha256':inputs},f)
        (WORK/'requirements-pinned.txt').write_text('\n'.join(line for line in pins.splitlines() if not line.startswith(('torch==','torchvision==')))+'\n')
        with (WORK/'bootstrap.log').open('ab',buffering=0) as log:
            def run(phase,command,timeout):
                atomic(WORK/'bootstrap-status.json',dict(run_id=a['run_id'],phase=phase,at=time.time(),exit_code=None))
                try:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=timeout)
                except Exception as exc:
                    atomic(WORK/'bootstrap-status.json',dict(run_id=a['run_id'],phase=phase,at=time.time(),exit_code=getattr(exc,'returncode',None),error=type(exc).__name__));raise
            import sys
            python=WORK/'venv/bin/python';maxtext=WORK/'maxtext'
            if not python.exists():run('CREATE_VENV',[uv,'venv','--python',sys.executable,str(WORK/'venv')],120)
            if not maxtext.exists():run('INIT_SOURCE',['git','init',str(maxtext)],30)
            run('FETCH_PINNED_MAXTEXT',['git','-C',str(maxtext),'fetch','--depth=1','https://github.com/AI-Hypercomputer/maxtext.git',MAXTEXT],180)
            run('CHECKOUT_PINNED_MAXTEXT',['git','-C',str(maxtext),'checkout','--detach',MAXTEXT],30)
            # No resolver substitutions: replay the tested inventory, then exact sources.
            run('INSTALL_PINNED_PACKAGES',[uv,'pip','install','--python',str(python),'--no-deps','-r',str(WORK/'requirements-pinned.txt')],1800)
            run('INSTALL_PINNED_CPU_TORCH',[uv,'pip','install','--python',str(python),'--no-deps','--index-url','https://download.pytorch.org/whl/cpu',*[line for line in pins.splitlines() if line.startswith(('torch==','torchvision=='))]],900)
            run('INSTALL_PINNED_SOURCES',[uv,'pip','install','--python',str(python),'--no-deps','-e',str(maxtext),'google-tunix @ https://github.com/google/tunix/archive/'+TUNIX+'.zip'],600)
            patch_path=subprocess.check_output([str(python),'-c',"import importlib.util;print(importlib.util.find_spec('tunix').submodule_search_locations[0]+'/sft/sharding_utils.py')"],text=True,timeout=30).strip()
            target=Path(patch_path);original='14b43cc8f911e3890cf7cd1e73f9be2ab3492f8d6046df98848bd9ed72e980e2'
            if hashlib.sha256(target.read_bytes()).hexdigest() not in (original,prov['sharding_sha256']):raise ValueError('Unexpected Tunix source before patch')
            target.write_bytes(source.read_bytes())
            actual=json.loads(subprocess.check_output([str(python),'-c',"import importlib.metadata,json;print(json.dumps({d.metadata['Name'].lower().replace('_','-'):d.version for d in importlib.metadata.distributions()}))"],text=True,timeout=30))
            for row in prov['distributions']:
                if actual.get(row['name'].lower().replace('_','-'))!=row['version']:raise ValueError('Installed version differs: '+row['name'])
            atomic(WORK/'bootstrap-status.json',dict(run_id=a['run_id'],phase='RUNTIME_INSTALLED_NOT_TPU_VALIDATED',at=time.time(),exit_code=0,inputs_sha256=inputs,declared_conflict='Tunix requires jax<0.11; tested inventory pins0.11; full-model smoke still required'))
if __name__=='__main__':main()

"""Run bounded inference checks using each v4's existing region-local source."""
import shlex
import subprocess
from prefetch_v4 import TARGETS

ADAPT=r'''
import ast, json, os, subprocess, sys, urllib.request
from pathlib import Path
root=Path('/home/rebecca/four-experiments-20260905/olmo')/f'step-{STEP}'
assert subprocess.check_output(['findmnt','-T',str(root),'-n','-o','FSTYPE'],text=True).strip() in {'ext4','xfs','btrfs'}
req=urllib.request.Request('http://metadata.google.internal/computeMetadata/v1/instance/zone',headers={'Metadata-Flavor':'Google'})
assert urllib.request.urlopen(req,timeout=10).read().decode().endswith('/us-central2-b')
manifest=json.loads((root/'model-manifest.json').read_text())
assert manifest['verified'] is True and manifest['checkpoint_step']==STEP and manifest['revision']==REVISION
devices=[str(p) for p in Path('/dev/vfio').glob('[0-9]*')]+[str(p) for p in Path('/dev').glob('accel*')]
assert devices,'No local accelerator devices'
owners=subprocess.run(['sudo','-n','fuser',*devices],capture_output=True,text=True)
assert owners.returncode==1 and not owners.stderr.strip(), 'Accelerator busy or unable to check owners'
for key in ['HF_TOKEN','HUGGING_FACE_HUB_TOKEN','TPU_PROCESS_BOUNDS','TPU_CHIPS_PER_PROCESS_BOUNDS','TPU_VISIBLE_CHIPS','JAX_COORDINATOR_ADDRESS','JAX_PROCESS_ID','JAX_PROCESS_COUNT']:
    os.environ.pop(key,None)
os.environ.update(ENABLE_DISTRIBUTED_INIT='0',JAX_PLATFORMS='tpu',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',HF_HUB_ETAG_TIMEOUT='60',HF_HUB_DOWNLOAD_TIMEOUT='120',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',JAX_COMPILATION_CACHE_DIR=str(root/'jax-cache'))
source=Path('/home/rebecca/olmo3-step118-aime2225-v4-20260904/run_checkpoint.py')
for part in ['repo','olmes','workflow']:sys.path.insert(0,str(source.parent/'code'/part))
tree=ast.parse(source.read_text())
assert isinstance(tree.body[-1],ast.Raise) and ast.unparse(tree.body[-1])=='raise SystemExit(base.main())'
tree.body.pop()
replaced=set()
for node in tree.body:
    if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
        name=node.targets[0].id
        if name=='runtime_model':
            node.value=ast.parse('ROOT / "olmo3-runtime-model"',mode='eval').body
            replaced.add(name)
        elif name in {'REPO','REVISION','STEP','ROOT'}:
            value={'REPO':f'dureduck/Olmo-3-7B-PostTraining8K-SFT-step-{STEP}','REVISION':REVISION,'STEP':STEP,'ROOT':str(root)}[name]
            node.value=ast.parse(f'Path({value!r})' if name=='ROOT' else repr(value),mode='eval').body
            replaced.add(name)
    if isinstance(node,ast.If) and ast.unparse(node.test)=='STEP not in (80, 118)':
        node.test=ast.parse('STEP not in (20, 40, 80, 118)',mode='eval').body
        replaced.add('step_guard')
assert replaced=={'REPO','REVISION','STEP','ROOT','runtime_model','step_guard'}
ns={'__file__':str(source),'__name__':'regional_validation'}
exec(compile(ast.fix_missing_locations(tree),str(source),'exec'),ns)
base=ns['base'];base.SHARD_COUNT=1
original_config=base._config
def bounded_config(args):
    c=original_config(args)
    # OLMES fractional limits use ceil: 0.001 * 120 AIME docs selects one.
    c.update(limit=0.001,max_output_tokens=32,enable_prefix_caching=False,
             prediction_checkpoint_interval=8,run_id=f'olmo3-step{STEP}-seed0-v4-runtime-validation')
    return c
base._config=bounded_config
def validate(c):
    folder=Path(c['local_output_dir'])
    assert (folder/'metrics.json').is_file() and (folder/'metrics-all.jsonl').is_file()
    files=list(folder.rglob('task-*-requests.jsonl'));assert len(files)==1
    rows=[json.loads(line) for line in files[0].read_text().splitlines() if line]
    assert len(rows)==32 and len({r['doc_id'] for r in rows})==1 and {r['task_name'] for r in rows}=={'aime'}
    result=dict(validation_complete=True,benchmark_complete=False,checkpoint_step=STEP,
        model_revision=REVISION,seed=0,request_count=32,sample_count=1,max_output_tokens=32,local_chips=4)
    (root/'v4-validation-result.json').write_text(json.dumps(result,indent=2))
    return result
base._validate_final_output=validate
sys.argv=['validation','finalize','--seed','0','--shard-index','0','--work',str(root/'validation'),
    '--repo-root',str(source.parent/'code'/'repo'),'--olmes-dir',str(source.parent/'code'/'olmes'),
    '--model-path',str(ns['runtime_model'])]
raise SystemExit(base.main())
'''

def main():
    for tpu,step,revision in TARGETS:
        root=f'/home/rebecca/four-experiments-20260905/olmo/step-{step}'
        code=f'STEP={step!r};REVISION={revision!r}\n'+ADAPT
        # Fail closed if preparation isn't done. Never stop the downloader.
        command=(f'test -f {root}/model-manifest.json || exit 3\n'
            f'nohup flock -n {root}/v4-validation.lock /home/rebecca/.venvs/posttraining8k-sft/bin/python -u -c '
            +shlex.quote(code)+f' >>{root}/v4-validation.log 2>&1 </dev/null & echo VALIDATION_PID=$!')
        result=subprocess.run(['gcloud','compute','tpus','tpu-vm','ssh',tpu,'--project=vision-mix',
            '--zone=us-central2-b','--worker=0','--command='+command])
        print(tpu,'validation launch status',result.returncode,flush=True)

if __name__=='__main__':main()

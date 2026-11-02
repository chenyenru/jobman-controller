
import fcntl,os,sys,time
from pathlib import Path
STEP=int(sys.argv[1]);REVISION=sys.argv[2];TOKEN=sys.argv[3];DEADLINE=float(sys.argv[4])
assert STEP in (20,40) and len(TOKEN)==32 and time.time()<=DEADLINE
root=Path('/home/rebecca/four-experiments-20260905/olmo')/f'step-{STEP}'
held=(root/'v4-replica.lock').open('a');fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
os.environ['JOBMAN_V4_REPLICA_TOKEN']=TOKEN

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

work=root/'v4-replica-20260905'
original_config=base._config
def full_config(args):
    c=original_config(args)
    assert c['axis_dims']==[4,1,1,1,1] and c['generation_seed']==0 and c['limit'] is None
    c.update(prediction_checkpoint_interval=8,
             run_id=f'olmo3-step{STEP}-aime2225-seed0-v4-replica-20260905')
    return c
base._config=full_config
original_install=base._install_minimal_olmes_surface
def install(olmes):
    original_install(olmes)
    from eval import engine
    assert engine._is_olmo3_model(str(ns['runtime_model']))
    assert tuple(engine._effective_extra_eos_token_ids({'model':str(ns['runtime_model'])}))==(100257,100265)
base._install_minimal_olmes_surface=install
original_validate=base._validate_final_output
def validate(c):
    result=original_validate(c)
    result.update(run_kind='hardware-replica',accelerator='v4-8',zone='us-central2-b',
                  canonical_progress=False,external_claim_token=TOKEN)
    (Path(c['local_output_dir'])/'protocol-manifest.json').write_text(json.dumps(result,sort_keys=True))
    return result
base._validate_final_output=validate
sys.argv=['v4-replica','finalize','--seed','0','--shard-index','0','--work',str(work),
    '--repo-root',str(source.parent/'code'/'repo'),'--olmes-dir',str(source.parent/'code'/'olmes'),
    '--model-path',str(ns['runtime_model'])]
print('V4_FULL_EVALUATION_START step='+str(STEP)+' seed=0 requests=3840 canonical_progress=false',flush=True)
raise SystemExit(base.main())

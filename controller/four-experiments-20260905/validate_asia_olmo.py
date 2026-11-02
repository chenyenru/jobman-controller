"""Bounded 4-chip OLMo validation; never counts as a completed benchmark."""
import shlex
from prepare_asia_olmo import GUARD, ROOT, ssh

VALIDATE = r'''
import ast, fcntl, json, os, sys
from pathlib import Path
root=Path('/home/rebecca/four-experiments-20260905/olmo-asia-65f80875496d')
work=root/'step-20'
receipt=json.loads((work/'model-manifest.json').read_text())
assert receipt['verified'] and receipt['revision']=='3fe7c5882eb3b978b1b1fae021a1f8a0186e5654' and receipt['checkpoint_step']==20
prior=Path('/home/rebecca/olmo3-base-tailsft-olmes-20260901')
code=root/'code'
if not code.exists(): code.symlink_to(prior/'code',target_is_directory=True)
assert code.resolve()==prior/'code'
for name in ['HF_TOKEN','HUGGING_FACE_HUB_TOKEN','JAX_COORDINATOR_ADDRESS','JAX_PROCESS_ID','JAX_PROCESS_COUNT','TPU_PROCESS_BOUNDS','TPU_CHIPS_PER_PROCESS_BOUNDS','TPU_VISIBLE_CHIPS','RAY_ADDRESS']:
    os.environ.pop(name,None)
os.environ.update(MODEL_STEP='20',MODEL_REPO='dureduck/Olmo-3-7B-PostTraining8K-SFT-step-20',
    MODEL_REVISION='3fe7c5882eb3b978b1b1fae021a1f8a0186e5654',EVAL_WORK=str(work),
    EXPECTED_LOCAL_CHIPS='4',ENABLE_DISTRIBUTED_INIT='0',JAX_PLATFORMS='tpu',
    HF_HUB_DISABLE_IMPLICIT_TOKEN='1',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',
    HF_HOME=str(work/'hf-runtime'),JAX_COMPILATION_CACHE_DIR=str(work/'validation-jax-cache'))
for path in [prior/'code/repo',prior/'code/olmes',prior/'runtime',prior/'venv/lib/python3.12/site-packages',prior/'code/workflow']:
    sys.path.insert(0,str(path))
held=(root/'validation.lock').open('a');fcntl.flock(held,fcntl.LOCK_EX|fcntl.LOCK_NB)
source=root/'run_checkpoint.py'
tree=ast.parse(source.read_text())
assert isinstance(tree.body[-1],ast.Raise) and ast.unparse(tree.body[-1])=='raise SystemExit(base.main())'
tree.body.pop()
ns={'__file__':str(source),'__name__':'asia_validation'}
exec(compile(tree,str(source),'exec'),ns)
base=ns['base'];original=base._config
def bounded(args):
    c=original(args)
    output=work/'asia-validation-output'
    c.update(limit=0.001,max_output_tokens=32,enable_prefix_caching=False,
        run_id='olmo3-step20-seed0-asia-v6e32-worker0-validation',
        local_output_dir=str(output),publish_output_dir=str(output),
        prediction_checkpoint_dir=str(work/'asia-validation-checkpoints'))
    return c
base._config=bounded
def validate(c):
    output=Path(c['local_output_dir'])
    assert (output/'metrics.json').is_file() and (output/'metrics-all.jsonl').is_file()
    files=list(output.rglob('task-*-requests.jsonl'));assert len(files)==1
    rows=[json.loads(line) for line in files[0].read_text().splitlines() if line]
    assert len(rows)==32 and len({r['doc_id'] for r in rows})==1 and {r['task_name'] for r in rows}=={'aime'}
    result={'validation_complete':True,'benchmark_complete':False,'checkpoint_step':20,
        'model_revision':os.environ['MODEL_REVISION'],'seed':0,'request_count':32,
        'sample_count':1,'max_output_tokens':32,'local_chips':4,'region':'asia-northeast1'}
    (work/'asia-validation-result.json').write_text(json.dumps(result,indent=2))
    print('ASIA_OLMO_RUNTIME_VALIDATED '+json.dumps(result),flush=True)
    return result
base._validate_final_output=validate
sys.argv=['validation','finalize','--seed','0','--shard-index','0','--work',str(work/'validation'),
    '--repo-root',str(prior/'code/repo'),'--olmes-dir',str(prior/'code/olmes'),
    '--model-path',str(ns['runtime_model'])]
raise SystemExit(base.main())
'''

def main():
    print(ssh('python3 -c '+shlex.quote(GUARD)).stdout,flush=True)
    command='nohup /home/rebecca/.venvs/posttraining8k-sft/bin/python -u -c '+shlex.quote(VALIDATE)
    command+=' >>'+ROOT+'/validation.log 2>&1 </dev/null & echo VALIDATION_PID=$!'
    print(ssh(command).stdout,flush=True)

if __name__=='__main__':main()

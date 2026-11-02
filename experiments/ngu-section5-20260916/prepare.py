import os,json,pathlib,hashlib,subprocess,time
R=pathlib.Path(__file__).parent
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1'
def save(n,x):
 p=R/n;t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2));t.replace(p)
def phase(s):save('prepare-status.json',{'phase':s,'at':time.time()});print(s,flush=True)
phase('DOWNLOADING_PINNED_MODEL')
from huggingface_hub import snapshot_download,hf_hub_download
m=json.loads((R/'models-metadata.json').read_text());d=json.loads((R/'datasets-metadata.json').read_text())
snapshot_download('Qwen/Qwen3-4B-Base',revision=m['sha'],local_dir=R/'model',token=False,max_workers=4)
phase('DOWNLOADING_PINNED_DATASET')
f=hf_hub_download('mnoukhov/deepscaler-10k-rlvr','data/train-00000-of-00001.parquet',repo_type='dataset',revision=d['sha'],local_dir=R/'data',token=False)
import pyarrow.parquet as pq
rows=pq.read_table(f).to_pylist();assert len(rows)==10000
save('dataset-preview.json',{'count':len(rows),'first':rows[0],'parquet_sha256':hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()})
phase('CONVERTING_PINNED_MODEL_CPU')
T=pathlib.Path('/home/rebecca/gemma4-26b-gsm8k-runtime-v6e8-east5')
cmd=[str(T/'venv/bin/python'),'-m','maxtext.checkpoint_conversion.to_maxtext',str(T/'maxtext/src/maxtext/configs/base.yml'),'model_name=qwen3-4b','base_output_directory='+str(R/'checkpoint'),'hardware=cpu','skip_jax_distributed_system=True','scan_layers=False','async_checkpointing=False','--hf_model_path',str(R/'model')]
env=os.environ.copy();env.update(JAX_PLATFORMS='cpu',MAXTEXT_ROOT=str(T/'maxtext'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
subprocess.run(cmd,env=env,check=True)
phase('PREPARED')

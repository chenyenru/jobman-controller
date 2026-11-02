"""Execute the resolved production command with required multihost routing."""
import json,os
from pathlib import Path
REQUIRED={'MAXTEXT_VLLM_GLOBAL_MESH':'1','VLLM_ENABLE_V1_MULTIPROCESSING':'0','NEW_MODEL_DESIGN':'1','NUM_PRECOMPILE_WORKERS':'1'}
def validate_environment(env):
 for key,value in REQUIRED.items():
  if env.get(key)!=value:raise RuntimeError('Missing multihost production setting: '+key+'='+value)
def main():
 p=json.loads((Path(__file__).parent/'plan.json').read_text());validate_environment(os.environ)
 # All hosts use a fresh per-attempt cache, avoiding different cache-hit paths.
 run=os.environ['GRPO_RUN_ID'];assert len(run)==32 and all(c in '0123456789abcdef' for c in run)
 cache=Path('/home/rebecca/grpo-gsm8k-runtime')/('jax-cache-'+run);cache.mkdir(exist_ok=True)
 os.environ['JAX_COMPILATION_CACHE_DIR']=str(cache);os.environ['VLLM_XLA_CACHE_PATH']=str(cache)
 os.execv(p['command'][0],p['command'])
if __name__=='__main__':main()

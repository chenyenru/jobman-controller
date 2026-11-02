import importlib.metadata as md,json
from pathlib import Path
r=Path(__file__).parent
vs=json.loads((r/'runtime-versions.json').read_text())
for n in ['jax','jaxlib','libtpu','flax','orbax-checkpoint','tensorstore','transformers','torch','numpy','vllm','qwix']:
 assert md.version(n)==vs[n],(n,md.version(n),vs[n])
import maxtext.integration.vllm.maxtext_vllm_adapter as adapter
from vllm import LLM
print('Core runtime versions match proven diagnostic; imports passed',flush=True)

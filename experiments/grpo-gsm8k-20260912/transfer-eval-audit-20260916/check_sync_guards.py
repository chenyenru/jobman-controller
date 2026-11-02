"""Execute copied live guard/shape functions on tiny synthetic trees."""
import ast,functools,json,logging,re
from pathlib import Path
import jax,jax.numpy as jnp,numpy as np
from flax import nnx
from flax.traverse_util import flatten_dict
D=Path(__file__).parent
scope=dict(jax=jax,jnp=jnp,np=np,nnx=nnx,flatten_dict=flatten_dict,re=re,logging=logging,functools=functools)
def load(path,names):
 tree=ast.parse(path.read_text());nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
 exec(compile('from __future__ import annotations\n'+ast.unparse(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),scope)
load(D.parent/'v6e32-smoke-validation/maxtext_vllm_rollout.py',{'validate_direct_sync_layer_coverage'})
a=np.arange(4,dtype=np.float32)
source={'decoder':{'layers_0':{'kernel':a}}};target={'decoder':{'layers_0':{'kernel':a},'decoder_norm':{'scale':a}},'token_embedder':{'embedding':a}}
count=scope['validate_direct_sync_layer_coverage'](source,target)
assert count==1
load(D/'tunix__generate__utils.py',{'_align_per_axis','_jit_repeat_axes','_align_to_model_shape'})
scope.update(_MOE_MLP_WEIGHTS=frozenset({'wi','wi_0','wi_1'}),ShapeMismatchError=ValueError)
value=scope['_align_to_model_shape'](jnp.array([2.,3.]),jnp.zeros(4),'token_embedder.embedding')
np.testing.assert_array_equal(value,np.array([2.,2.,3.,3.]))
report={'coverage_guard_accepts_missing_embedding_and_final_norm':True,'arbitrary_embedding_shape_mismatch_silently_repeated':np.asarray(value).tolist(),'scope':'Synthetic reproductions of validation gaps; not evidence these parameters were wrong in the live run'}
(D/'sync-guard-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

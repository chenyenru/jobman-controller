"""Execute routing operations extracted from the failed runtime's sources."""
import ast,json,types
from pathlib import Path
import jax,jax.numpy as jnp
import numpy as np
D=Path(__file__).parent

def functions():
    src=ast.parse((D/'sources/maxtext.layers.moe.py').read_text())
    method=next(n for n in ast.walk(src) if isinstance(n,ast.FunctionDef) and n.name=='get_topk')
    enum=types.SimpleNamespace(GEMMA4='gemma4',DEEPSEEK='deepseek',DEEPSEEK4='deepseek4',LLAMA4='llama4')
    ns={'jax':jax,'jnp':jnp,'ctypes':types.SimpleNamespace(DecoderBlockType=enum)}
    exec(compile(ast.Module(body=[method],type_ignores=[]),'<actual actor get_topk>','exec'),ns)
    src=ast.parse((D/'sources/tpu_inference.layers.common.fused_moe_gmm.py').read_text())
    score=next(n for n in src.body if isinstance(n,ast.FunctionDef) and n.name=='apply_scoring_fn')
    fused=next(n for n in src.body if isinstance(n,ast.FunctionDef) and n.name=='fused_moe_func')
    start=next(i for i,n in enumerate(fused.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='topk_weights' for t in n.targets))
    end=next(i for i,n in enumerate(fused.body[start:],start) if isinstance(n,ast.If) and ast.unparse(n.test)=='renormalize')+1
    fn=ast.parse('def native(gating_output, topk, scoring_fn="softmax", hash_based_topk_indices=None, expert_score_correction_bias=None, renormalize=True):\n pass').body[0]
    fn.body=fused.body[start:end]+ast.parse('return topk_weights, topk_indices').body
    ns['envs']=types.SimpleNamespace(MOE_APPROX_TOPK=False)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[score,fn],type_ignores=[])),'<actual fused router>','exec'),ns)
    model=types.SimpleNamespace(config=types.SimpleNamespace(use_random_routing=False,model_name='gemma4-26b',decoder_block='gemma4',norm_topk_prob=True,model_call_mode='train',fuse_expert_scales=False),is_hash_routing=False,num_experts_per_tok=8,dtype=jnp.bfloat16,per_expert_scale=None)
    return lambda x:ns['get_topk'](model,x,None),ns['native']

if __name__=='__main__':
 actor,native=functions();rng=np.random.default_rng(42)
 # Small BF16 router logits lose differences after BF16 exp/softmax.
 x=jnp.asarray(rng.normal(scale=.01,size=(256,128)),dtype=jnp.bfloat16)
 a,ai=actor(x);b,bi=native(x,8)
 ai=np.asarray(ai);bi=np.asarray(bi);changed=np.any(np.sort(ai,axis=-1)!=np.sort(bi,axis=-1),axis=-1)
 i=int(np.flatnonzero(changed)[0]);result={'tokens':len(ai),'different_selected_expert_sets':int(changed.sum()),'example':{'token':i,'logits':np.asarray(x[i],dtype=np.float32).tolist(),'actor_experts':ai[i].tolist(),'inference_experts':bi[i].tolist()},'logit_source':'deterministic synthetic BF16 logits, seed42, std0.01; not captured model activations','max_weight_difference_positionwise':float(jnp.max(jnp.abs(a-b)))}
 (D/'routing-reproduction.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='example'}))

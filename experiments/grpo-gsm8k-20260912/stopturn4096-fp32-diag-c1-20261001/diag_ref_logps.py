"""Forward-only reference-logprob diagnostic on the production stack (8 hosts, 32 chips).

The fp32 smoke (run f96081e4e232, 2026-10-01) produced reference per-token logprobs that are
healthy for microbatch 0 and garbage (-29 nats from some position onward) for 31/64 rows of
microbatch 1. This script rebuilds the reference model exactly as train_rl does (same config
argv, same from_pretrained, same tunix compute_per_token_logps under jax.jit) and scores the
exact 128 sequences from the two saved microbatches under several conditions:

  A  fp32 weights, 128 rows in original order          (reproduce)
  B  fp32 weights, 128 rows reversed                   (garbage follows rows or shard position?)
  C  fp32 weights, the 64 rows of microbatch 1 alone   (batch-composition dependence)
  D  bf16 weights (fp32 state cast in place), 128 rows (is it fp32-specific?)

Prints one DIAG_ROWS line per condition with per-row {mean, n_bad, first_bad, shard, process}.
No training, no vLLM, no checkpoint writes. Exits 0 when done.
"""
import base64,json,os,sys,time
from pathlib import Path
import numpy as np

P=Path(__file__).resolve().parent
PREPARED=[P/'prepared'/'f96081e4e232-0.json',P/'prepared'/'f96081e4e232-1.json']
TEMPERATURE=0.9   # decode_sampling_temperature; tunix scores with the rollout temperature
PAD_ID,EOS_ID=0,1

def arr(v):
    s=v['shards'][0]['data'];return np.frombuffer(base64.b64decode(s['__array__']),dtype=s['dtype']).reshape(s['shape']).copy()

def load_rows():
    prompts,completions,masks,refs=[],[],[],[]
    for f in PREPARED:
        p=json.load(f.open())['payload'][0]
        prompts.append(arr(p['prompt_ids']));completions.append(arr(p['completion_ids']));masks.append(arr(p['completion_mask']));refs.append(arr(p['ref_per_token_logps']))
    return np.concatenate(prompts),np.concatenate(completions),np.concatenate(masks).astype(bool),np.concatenate(refs)

def summarize(name,logps,mask,order,sharding,shape):
    import jax
    dev_rows={}
    for d,idx in sharding.devices_indices_map(shape).items():
        rs=idx[0];dev_rows[(rs.start or 0,rs.stop or shape[0])]=d
    rows=[]
    for i in range(shape[0]):
        m=mask[i];lp=logps[i]
        bad=np.where((lp<-20)&m)[0]
        dev=next(d for (a,b),d in dev_rows.items() if a<=i<b)
        rows.append(dict(row=int(order[i]),mean=round(float(lp[m].mean()),3) if m.any() else None,n_bad=int(len(bad)),first_bad=int(bad[0]) if len(bad) else None,process=int(dev.process_index),device=int(dev.id)))
    nbad=sum(1 for r in rows if r['n_bad']);print(f'DIAG_SUMMARY {name}: rows_with_garbage={nbad}/{shape[0]}',flush=True)
    print('DIAG_ROWS '+json.dumps(dict(condition=name,rows=rows)),flush=True)
    return rows

def main():
    import layouts;layouts.current()
    import jax
    jax.distributed.initialize(initialization_timeout=300)
    assert jax.process_count()==8 and jax.device_count()==32
    import gemma_bounded_init;gemma_bounded_init.install()
    import jax.numpy as jnp
    from flax import nnx
    from jax.sharding import NamedSharding,PartitionSpec as Pspec
    from maxtext.trainers.post_train.rl import train_rl
    from maxtext.utils import model_creation_utils
    from maxtext.configs import types
    from tunix.rl import common
    from flax.linen import partitioning as nn_partitioning
    from jax.experimental import multihost_utils
    argv=sys.argv  # same yml + overrides as production
    with train_rl._tpu_inference_compat_patches():
        trainer_config,_,trainer_devices,_=model_creation_utils.setup_configs_and_devices(argv,None,config_class=types.RLConfig)
        print('DIAG_CONFIG '+json.dumps(dict(weight_dtype=str(trainer_config.weight_dtype),dtype=str(trainer_config.dtype),attention=trainer_config.attention,load=trainer_config.load_parameters_path)),flush=True)
        model,mesh=model_creation_utils.from_pretrained(trainer_config,devices=trainer_devices,wrap_with_tunix_adapter=True,tokenizer_pad_id=PAD_ID)
        print('DIAG_MODEL_LOADED',flush=True)
        prompts,completions,mask,saved_ref=load_rows()
        print('DIAG_SAVED_REF rows_with_garbage=%d/128'%sum(1 for i in range(128) if ((saved_ref[i]<-20)&mask[i]).any()),flush=True)
        spec=Pspec(tuple(trainer_config.data_sharding[0]))
        def score(name,order,graphdef,state):
            pr=jnp.asarray(prompts[order]);co=jnp.asarray(completions[order])
            # Same context as tunix's reference path: mesh + MaxText logical axis rules.
            with mesh,nn_partitioning.axis_rules(trainer_config.logical_axis_rules):
                sh=NamedSharding(mesh,spec);pr=jax.device_put(pr,sh);co=jax.device_put(co,sh)
                t0=time.time()
                out=common.compute_per_token_logps(graphdef,state,prompt_tokens=pr,completion_tokens=co,pad_id=PAD_ID,eos_id=EOS_ID,stop_gradient=True,temperature=TEMPERATURE)
                out=jax.block_until_ready(out)
            logps=np.asarray(multihost_utils.process_allgather(out,tiled=True)).astype(np.float32)   # output rows are spread over all 8 hosts
            print(f'DIAG_TIME {name} {time.time()-t0:.1f}s shape={logps.shape}',flush=True)
            return summarize(name,logps,mask[order],order,sh,pr.shape)
        graphdef,state=nnx.split(model)
        n=128;order=np.arange(n)
        def score_chunked(name,chunk,graphdef,state,repeat=1):
            """Exactly tunix rl_cluster.get_ref_per_token_logps: shard the full batch, slice the sharded
            arrays per chunk, call the jitted function per chunk, concatenate."""
            from tunix.rl import utils as rl_utils
            pr=jnp.asarray(prompts);co=jnp.asarray(completions)
            with mesh,nn_partitioning.axis_rules(trainer_config.logical_axis_rules):
                sh=NamedSharding(mesh,spec);pr=jax.device_put(pr,sh);co=jax.device_put(co,sh)
                for r in range(repeat):
                    outs=[];t0=time.time()
                    for sl in rl_utils.chunk_slices_by_size(stop=n,step=chunk):
                        outs.append(common.compute_per_token_logps(graphdef,state,prompt_tokens=pr[sl],completion_tokens=co[sl],pad_id=PAD_ID,eos_id=EOS_ID,stop_gradient=True,temperature=TEMPERATURE))
                    out=jax.block_until_ready(jnp.concatenate(outs,axis=0))
                logps=np.asarray(multihost_utils.process_allgather(out,tiled=True)).astype(np.float32)
                print(f'DIAG_TIME {name} {time.time()-t0:.1f}s chunk={chunk} repeat={repeat} shape={logps.shape}',flush=True)
                return summarize(name,logps,mask,order,sh,pr.shape)
        # Production chunking first (the suspect), then controls.
        score_chunked('E_fp32_chunk64_as_production',64,graphdef,state)
        score_chunked('F_fp32_chunk64_second_pass',64,graphdef,state,repeat=2)
        score_chunked('G_fp32_chunk8_bf16_era',8,graphdef,state)
        score_chunked('H_fp32_chunk128_single',128,graphdef,state)
        a=score('A_fp32_original',order,graphdef,state)
        score('B_fp32_reversed',order[::-1].copy(),graphdef,state)
        score('C_fp32_mb1_only',np.arange(64,128),graphdef,state)
        # D: identical values, bf16 storage (the restore was lossless, so this is the bf16 run's model)
        bf16_state=jax.tree.map(lambda x:x.astype(jnp.bfloat16) if hasattr(x,'dtype') and jnp.issubdtype(x.dtype,jnp.floating) else x,state)
        jax.block_until_ready(bf16_state)
        d=score('D_bf16_original',order,graphdef,bf16_state)
        agree=sum(1 for x,y in zip(a,d) if (x['n_bad']>0)==(y['n_bad']>0))
        print('DIAG_DONE fp32_vs_bf16_same_garbage_rows=%d/128'%agree,flush=True)

if __name__=='__main__':main()

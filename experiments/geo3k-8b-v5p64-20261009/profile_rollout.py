"""Profile the 8B Geo3K vanilla rollout: per-step decode time and memory per mesh layout and batch size.

Runs on all eight hosts (generate_in_chunks exchanges vision shapes across hosts), using the trainer's
own rollout code and real Geo3K training prompts (first rollout batch, 5 generations each). Loads only
the rollout model (no actor/reference/optimizer). Writes nothing to GCS.

usage: profile_rollout.py <layouts: tp1,tp4,fsdp4> <batches: 16,64> <max_new_tokens> [trace]
"""
import copy,dataclasses,gc,json,logging,os,sys,time
logging.basicConfig(level=logging.INFO,format='%(asctime)s %(name)s %(message)s')
from pathlib import Path
R=Path('/home/rebecca/geo3k-8b-v5p64-20261009');OUT=R/'profile'
import jax,jax.numpy as jnp,numpy as np
from qwen3vl.grpo import data,runtime
from qwen3vl.grpo import config as config_lib
from qwen3vl import model as model_lib,params as params_lib
from qwen3vl.rollout import qwen3vl_vanilla_rollout
from qwen3vl.utils import load_processor
from tunix.rl.rollout import base_rollout

layouts=sys.argv[1].split(',');batches=[int(b) for b in sys.argv[2].split(',')];max_new=int(sys.argv[3]);trace='trace' in sys.argv[4:]
CONFIG=config_lib.load_config(['--config',str(R/'config-train.yaml'),
  '--set','vision.forced_length=65536','--set','vision.forced_windows=65','--set','vision.forced_hw=65536',
  '--set',f'rollout.max_new_tokens={max_new}','--set','training.dapo_overlong_buffer_length=0',
  '--set',f'training.dapo_overlong_max_response_length={max_new}','--set','logging.wandb_enabled=false',
  '--set','runtime.run_id=qwen3vl-8b-geo3k-profile'])
runtime.initialize_jax(rollout_engine='vanilla')
rank=jax.process_index();OUT.mkdir(exist_ok=True)
log=lambda **kw:print('PROFILE '+json.dumps(dict(rank=rank,at=time.time(),**kw)),flush=True)

model_dir=CONFIG.model_id
processor=load_processor(model_dir)
size=processor.image_processor.size;size['longest_edge']=CONFIG.max_image_pixels;processor.image_processor.max_pixels=CONFIG.max_image_pixels
mcfg=getattr(model_lib.ModelConfig,'qwen3vl_8b')();mcfg.decoder_attention_backend=CONFIG.decoder_attention_backend
rcfg=dataclasses.replace(mcfg,remat_config=model_lib.RematConfig.NONE)
rollout_config=base_rollout.RolloutConfig(max_tokens_to_generate=CONFIG.max_new_tokens,max_prompt_length=CONFIG.rollout_prompt_len,
  temperature=CONFIG.temperature,top_p=CONFIG.top_p,top_k=CONFIG.top_k,eos_tokens=runtime.qwen_stop_token_ids(processor),return_logprobs=True)  # as runtime.build_rollout_engine
rollout_config.seed=1  # the runner sets a per-step seed before each rollout; chunk seeds derive from it

# Real training prompts: this host's 64 prompts of rollout batch 0, five generations each (as in training).
order=json.loads((R/'train-order-240.json').read_text());ds=data._load_hf_dataset(CONFIG.dataset_id,'train')
prompts=[];images=[]
for local in range(64):
    row=data.PrepareGeo3K().map(dict(ds[order[(local//16)*128+rank*16+local%16]]))
    p=data.apply_chat_template(processor,row['question'],CONFIG.system_prompt)
    prompts+= [p]*5;images+=[row['image']]*5

def chip_memory():
    out=[]
    for d in jax.local_devices():
        s=d.memory_stats() or {}
        out.append(dict(in_use_gib=round(s.get('bytes_in_use',0)/2**30,2),peak_gib=round(s.get('peak_bytes_in_use',0)/2**30,2)))
    return out

meshes={'tp1':lambda:runtime.make_local_rollout_mesh(False),'fsdp4':lambda:runtime.make_local_rollout_mesh(True),'tp4':runtime.make_local_tensor_parallel_mesh}
step_key=-5000
for layout in layouts:
    t=time.time();mesh=meshes[layout]()
    model=params_lib.create_model_from_safe_tensors(model_dir,rcfg,mesh=mesh,dtype=jnp.bfloat16)
    rollout=qwen3vl_vanilla_rollout.Qwen3VLVanillaRollout(model=model,processor=processor,cache_config_or_size=CONFIG.rollout_cache_size,
        forced_vision_length=CONFIG.forced_vision_length,forced_vision_windows=CONFIG.forced_vision_windows,forced_vision_hw=CONFIG.forced_vision_hw)
    del model
    log(event='loaded',layout=layout,mesh=str(mesh.devices.shape),load_sec=round(time.time()-t,1),memory=chip_memory())
    for B in batches:
        times=[]
        try:
            step_key-=1
            out=runtime.generate_in_chunks(rollout,prompts[:2*B],images[:2*B],copy.copy(rollout_config),2,step_key,host_config=CONFIG,
                progress_callback=lambda i,n,sec:times.append(sec))
            lens=[len(x) for x in out.tokens]
            per_chunk=[max(lens[i*B:(i+1)*B]) for i in range(2)]
            res=dict(event='measured',layout=layout,batch=B,chunk_sec=[round(x,2) for x in times],max_generated=per_chunk,
                     mean_generated=round(float(np.mean(lens)),1),ms_per_step_warm=round(1000*times[1]/max(per_chunk[1],1),2),
                     tokens_per_sec_warm=round(sum(lens[B:2*B])/times[1],1),memory=chip_memory())
            log(**res)
            if trace and rank==0 and B==batches[-1]:
                tdir=OUT/f"xprof-{layout}{os.environ.get('PROFILE_TAG','')}-b{B}";step_key-=1
                with jax.profiler.trace(str(tdir)):
                    runtime.generate_in_chunks(rollout,prompts[:B],images[:B],copy.copy(rollout_config),1,step_key,host_config=CONFIG)
                log(event='traced',layout=layout,batch=B,dir=str(tdir))
            elif trace and B==batches[-1]:
                step_key-=1;runtime.generate_in_chunks(rollout,prompts[:B],images[:B],copy.copy(rollout_config),1,step_key,host_config=CONFIG)
        except Exception as exc:
            log(event='failed',layout=layout,batch=B,error=f'{type(exc).__name__}: {exc}'[:600],memory=chip_memory())
            raise
    # Correctness: greedy answers on 16 distinct prompts per host, compared across layouts afterwards (tp1 = reference).
    g=copy.copy(rollout_config);g.temperature=0.0;g.top_p=1.0;g.top_k=None;g.seed=0;g.max_tokens_to_generate=min(256,max_new)
    step_key-=1
    gout=runtime.generate_in_chunks(rollout,prompts[::5][:16],images[::5][:16],g,1,step_key,host_config=CONFIG)
    (OUT/f"greedy-{layout}{os.environ.get('PROFILE_TAG','')}-rank{rank}.json").write_text(json.dumps(dict(layout=layout,rank=rank,texts=list(gout.text))))
    log(event='greedy-saved',layout=layout,n=len(gout.text))
    del rollout;gc.collect();jax.clear_caches()
log(event='done')

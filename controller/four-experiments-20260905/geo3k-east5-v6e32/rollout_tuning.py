"""In-process rollout batching benchmark; never performs optimizer updates."""
import copy
import json
import os
from pathlib import Path
import time
import numpy as np
from qwen3vl.grpo import runtime


def install():
    original=runtime.generate_in_chunks
    selected=None
    report_path=Path(os.environ['GEO3K_SHARED'])/'rollout-batching-profile.json'

    def run_chunks(rollout, prompts, images, config, batch):
        outputs=[]
        elapsed=[]
        for start in range(0,len(prompts),batch):
            stop=start+batch
            shape=rollout.measure_vision_shape(images[start:stop])
            # Match production's bucket resolver, with aggregate caps scaled
            # for the candidate batch; no per-image resizing changes.
            target=runtime.resolve_actor_vision_padding_targets(
                np.asarray([[shape]],dtype=np.int32),
                max_patches=batch*1024,max_windows=batch+1,max_hw=batch*1024,
            )[0]
            rollout.set_vision_padding_target(target)
            begin=time.perf_counter()
            output=rollout.generate(prompts=prompts[start:stop],images=images[start:stop],
                rollout_config=config,row_seeds=list(range(16000+start,16000+stop)))
            # generate() materializes tokens/logps on host before returning.
            elapsed.append(time.perf_counter()-begin)
            outputs.append(output)
        return outputs,sum(elapsed)

    def flatten(outputs,name):
        return [row for output in outputs for row in getattr(output,name)]

    def compare(reference,candidate):
        for key in ('tokens','left_padded_prompt_tokens','terminated'):
            a,b=flatten(reference,key),flatten(candidate,key)
            if len(a)!=len(b) or any(not np.array_equal(x,y) for x,y in zip(a,b)):
                return {'passed':False,'reason':key+' differs'}
        a,b=flatten(reference,'logprobs'),flatten(candidate,'logprobs')
        if len(a)!=len(b):return {'passed':False,'reason':'logprob row count differs'}
        worst=0.0
        for x,y in zip(a,b):
            x,y=np.asarray(x),np.asarray(y)
            if x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
                return {'passed':False,'reason':'invalid logprob shape/values'}
            worst=max(worst,float(np.max(np.abs(x-y))) if x.size else 0.0)
        # Require exact sampling and tight probability agreement; this is a
        # batching-parity gate, not a claim of identical stochastic training.
        return {'passed':worst<=0.01,'max_abs_logprob_error':worst,'atol':0.01}

    def wrapped(rollout,prompt_texts,images,rollout_config,num_splits,step,
                host_config=None,progress_callback=None):
        nonlocal selected
        if selected is None:
            assert len(prompt_texts)>=32 and len(prompt_texts)%32==0
            selected=8
            saved_caps=rollout.vision_hard_caps
            saved_target=rollout._active_vision_padding_target
            config=copy.deepcopy(rollout_config)
            config.max_tokens_to_generate=128
            config.return_logprobs=True
            indices=np.linspace(0,len(prompt_texts)-1,32,dtype=int).tolist()
            benchmark_prompts=[prompt_texts[i] for i in indices]
            benchmark_images=[images[i] for i in indices]
            rows=[]
            reference=None
            print('GEO3K_BATCH_BENCHMARK_START',flush=True)
            try:
                for batch in (8,16,32):
                    rollout._forced_vision_length=batch*1024
                    rollout._forced_vision_windows=batch+1
                    rollout._forced_vision_hw=batch*1024
                    # Warm every shape using exactly the same input set.
                    run_chunks(rollout,benchmark_prompts,benchmark_images,config,batch)
                    outputs,seconds=run_chunks(rollout,benchmark_prompts,benchmark_images,config,batch)
                    if reference is None:reference=outputs
                    parity=compare(reference,outputs)
                    row={'batch':batch,'seconds':seconds,'completions_per_second':32/seconds,
                         'max_new_tokens':128,'parity':parity}
                    rows.append(row)
                    print('GEO3K_BATCH_BENCHMARK='+json.dumps(row),flush=True)
                valid=[r for r in rows if r['parity']['passed']]
                best=min(valid,key=lambda r:r['seconds'])
                if best['seconds']<rows[0]['seconds']*0.9:selected=best['batch']
            finally:
                rollout._forced_vision_length,rollout._forced_vision_windows,rollout._forced_vision_hw=saved_caps
                rollout.set_vision_padding_target(saved_target)
            report={'rows':rows,'input_row_indices':indices,'selected_batch':selected,'baseline_batch':8,
                    'scope':'128-token rollout batching parity and throughput; optimizer validation pending'}
            report_path.write_text(json.dumps(report,indent=2))
            print('GEO3K_BATCH_SELECTED='+json.dumps(report),flush=True)
            # Record the measured effective runtime choice in the existing run.
            import wandb
            if wandb.run is not None:
                wandb.config.update({'profile_selected_rollout_batch':selected,
                                     'profile_batching_report':report},allow_val_change=True)
        rollout._forced_vision_length=selected*1024
        rollout._forced_vision_windows=selected+1
        rollout._forced_vision_hw=selected*1024
        rollout.set_vision_padding_target(None)
        return original(rollout,prompt_texts,images,rollout_config,
                        len(prompt_texts)//selected,step,host_config,
                        **({'progress_callback': progress_callback}
                           if progress_callback is not None else {}))
    runtime.generate_in_chunks=wrapped

"""One bounded, non-promoting microbatch-2 probe on restored production inputs.

Runs before the first optimizer update. The original actor/optimizer schedule
continues with microbatch1. Timing covers matched pairs of completions, not a
whole logical update. Memory counters are explicitly cumulative, not reset.
"""
from __future__ import annotations
import gc,hashlib,inspect,json,os,time,threading
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx

RUNNER_SHA='6af59d12f13cfdd153d13f74bc65907b4bf812e9246a45eeea0b473b4b39aabc'

def state_digest(model):
    digest=hashlib.sha256()
    for path,leaf in jax.tree.leaves_with_path(nnx.state(model)):
        value=np.asarray(jax.device_get(leaf))
        digest.update(str(path).encode()); digest.update(str(value.shape).encode())
        digest.update(str(value.dtype).encode()); digest.update(value.tobytes())
    return digest.hexdigest()

def differences(left,right):
    if len(left)!=len(right): raise ValueError('Gradient structure differs')
    numerator=denominator=0.; maximum=0.; exact=True
    for a,b in zip(left,right):
        if a.shape!=b.shape or a.dtype!=b.dtype: raise ValueError('Gradient leaf differs')
        if not np.isfinite(a).all() or not np.isfinite(b).all(): raise ValueError('Nonfinite probe gradient')
        exact &= a.tobytes()==b.tobytes()
        aa=a.astype(np.float64); delta=aa-b.astype(np.float64)
        numerator+=float(np.vdot(delta.ravel(),delta.ravel()))
        denominator+=float(np.vdot(aa.ravel(),aa.ravel()))
        maximum=max(maximum,float(np.max(np.abs(delta),initial=0)))
    return dict(relative_l2=(numerator/max(denominator,1e-60))**.5,max_abs=maximum,bitwise_equal=bool(exact))

def memory_counters():
    result=[]
    for device in jax.local_devices():
        stats=device.memory_stats() or {}
        result.append(dict(device_id=int(device.id),**{k:int(stats[k]) for k in
            ('bytes_in_use','peak_bytes_in_use','bytes_limit','largest_free_block_bytes') if stats.get(k) is not None}))
    return result

def arm(original,model,micros,make_inputs,static,merge_aux,grad_norm,capture_gradient):
    # Steady-state accumulation: both sizes start with an independent, nonempty
    # zero gradient. Only this scratch accumulator is donated by production code.
    accumulator=jax.tree.map(lambda x:jnp.zeros_like(x,dtype=jnp.float32),nnx.state(model,nnx.Param))
    jax.block_until_ready(accumulator)
    loss=jnp.float32(0); aux=None
    before=memory_counters(); started=time.perf_counter()
    with jax.profiler.TraceAnnotation('geo3k_completion_microbatch_probe',microbatch=len(micros[0]['advantages'])):
        for micro in micros:
            scale=micro['loss_scale']
            item_loss,item_aux,accumulator=original(model,accumulator,loss_scale=scale,
                **make_inputs(micro),old_per_token_logps=micro.get('old_logps'),
                ref_per_token_logps=micro.get('ref_logps'),**static)
            loss=loss+item_loss*scale
            aux=merge_aux(aux,item_aux,scale)
        norm=grad_norm(accumulator)
        jax.block_until_ready((loss,aux,norm,accumulator))
    elapsed=time.perf_counter()-started
    after=memory_counters()
    loss_value=float(loss); norm_value=float(norm)
    if not np.isfinite([loss_value,norm_value]).all(): raise ValueError('Nonfinite probe objective/norm')
    gradient=[np.asarray(jax.device_get(x)).copy() for x in jax.tree.leaves(accumulator)] if capture_gradient else None
    return dict(seconds=elapsed,loss=loss_value,grad_norm=norm_value,memory_before=before,memory_after=after),gradient

def make_pair(context,pair_index):
    from qwen3vl.grpo import data as data_lib, runtime as runtime_lib
    c=context['c']; start=2*pair_index
    baseline=c['micro_chunks'][start:start+2]
    if len(baseline)!=2 or any(len(m['advantages'])!=1 for m in baseline):
        raise ValueError('Probe requires exactly two original single-completion microbatches')
    lo=context['chunk_idx']*context['mini_bs']+start; hi=lo+2
    config=context['CONFIG']; vcfg=context['config'].vision_config
    encoded=data_lib.build_exact_trajectory(context['processor'],context['prompt_strs'][lo:hi],
        context['images'][lo:hi],context['rollout_prompt_tokens_np'][lo:hi],
        context['rollout_out'].tokens[lo:hi],vcfg=vcfg,max_seq_len=3072)
    for name,axis in (('input_tokens',0),('positions',1),('input_mask',0),('completion_mask',0)):
        expected=np.concatenate([np.asarray(getattr(m['encoded'],name)) for m in baseline],axis=axis)
        if not np.array_equal(np.asarray(getattr(encoded,name)),expected):
            raise ValueError('Rebatched trajectory changed '+name)
    target=runtime_lib.resolve_process_actor_vision_targets([encoded],config=config,
        phase=f'micro2_probe_shapes_{context["step"]}_{pair_index}',max_patches=config.forced_vision_length,
        max_windows=config.forced_vision_windows,max_hw=config.forced_vision_hw,
        spatial_merge_size=vcfg.spatial_merge_size)[0]
    candidate=dict(encoded=encoded,advantages=np.concatenate([m['advantages'] for m in baseline]),
        loss_scale=jnp.float32(sum(float(m['loss_scale']) for m in baseline)),vision_padding_target=target)
    for key in ('old_logps','ref_logps'):
        values=[m.get(key) for m in baseline]
        if all(v is None for v in values): candidate[key]=None
        elif any(v is None for v in values): raise ValueError('Partial behavior/reference logps')
        else: candidate[key]=jnp.concatenate(values,axis=0)
    return baseline,[candidate],dict(pair_index=pair_index,completion_indices=[lo,lo+1],
        prompt_indices=[lo//context['NUM_GENERATIONS'],(lo+1)//context['NUM_GENERATIONS']],
        baseline_vision_targets=[m.get('vision_padding_target') for m in baseline],candidate_vision_target=target)

def run_probe(original,context,globals_):
    from qwen3vl.grpo import training,tracking
    if (jax.process_count(),jax.local_device_count(),jax.device_count())!=(1,8,8):
        raise RuntimeError('Microbatch probe requires one v6e-8')
    if context['total_updates']!=28 or context['step']!=8 or context['completion_micro_batch_size']!=1:
        raise RuntimeError('Probe did not start at baseline checkpoint28/rollout8')
    if len(context['c']['micro_chunks'])!=640: raise RuntimeError('Logical completion batch changed')
    model=context['model']; optimizer=context['optimizer']; started=time.monotonic()
    token=os.environ['GEO3K_DEPLOYMENT_TOKEN']
    if len(token)!=32 or any(c not in '0123456789abcdef' for c in token): raise ValueError('Invalid claim')
    output=Path(os.environ['GEO3K_SHARED'])/('completion-microbatch2-'+token+'.json')
    if output.exists(): raise RuntimeError('Probe result already exists; no duplicate benchmark')
    parameter_before=state_digest(model); optimizer_before=state_digest(optimizer)
    static={key:context[name] for key,name in (('clip_eps_low','CLIP_EPS_LOW'),('clip_eps_high','CLIP_EPS_HIGH'),
        ('clip_ratio_c','CLIP_RATIO_C'),('kl_coeff','KL_COEFF'),('loss_agg_mode','LOSS_AGG_MODE'))}
    static['log_metrics']=bool(context['WANDB_ENABLED'] or context['ROLLOUT_ENGINE']=='vanilla')
    def make_inputs(micro):
        return {**globals_['_global_actor_model_inputs'](context['mesh'],micro['encoded'],micro.get('vision_padding_target')),
                **globals_['_global_actor_loss_inputs'](context['mesh'],micro['encoded'],micro['advantages'])}
    all_micros=context['c']['micro_chunks']
    largest=max(range(len(all_micros)//2),key=lambda p:sum(np.shape(m['encoded'].pixel_values)[0] for m in all_micros[2*p:2*p+2]))
    # Pair2 crosses a prompt/image boundary with five generations per prompt.
    selected=sorted({0,2,largest})
    report=dict(schema=1,claim_token=token,restored_step=28,restored_rollout_step=7,optimizer_step_to_follow=29,
        logical_completions=640,scope='Matched real completion pairs; not a full logical-update speed benchmark',
        peak_memory_scope='Per-device in-use snapshots and cumulative process peaks; per-arm peak counters are not reset',
        candidate_promoted=False,baseline_completion_microbatch=1,candidate_completion_microbatch=2,pairs=[])
    print('GEO3K_MICRO2_PROBE_START '+json.dumps(dict(pairs=selected,step=28)),flush=True)
    for pair_index in selected:
        if time.monotonic()-started>1800: raise TimeoutError('Microbatch probe exceeded soft deadline')
        baseline,candidate,identity=make_pair(context,pair_index)
        warm={}
        for name,micros in (('baseline',baseline),('candidate',candidate)):
            result,_=arm(original,model,micros,make_inputs,static,tracking.merge_objective_aux,training.gradient_norm,False)
            warm[name]=result['seconds']; gc.collect()
        phases={}; gradients={}
        for name,micros in (('baseline_before',baseline),('candidate',candidate),('baseline_after',baseline)):
            results=[]
            for repetition in range(3):
                if time.monotonic()-started>1800: raise TimeoutError('Microbatch probe exceeded soft deadline')
                result,gradient=arm(original,model,micros,make_inputs,static,tracking.merge_objective_aux,training.gradient_norm,repetition==0)
                results.append(result)
                if gradient is not None: gradients[name]=gradient
                gc.collect()
            phases[name]=dict(median_seconds=float(np.median([r['seconds'] for r in results])),repeats=results)
        comparison=differences(gradients['baseline_before'],gradients['candidate'])
        repeat=differences(gradients['baseline_before'],gradients['baseline_after'])
        if not repeat['bitwise_equal']: raise RuntimeError('Baseline gradient repeat changed; stop for investigation')
        before=phases['baseline_before']['median_seconds']; after=phases['baseline_after']['median_seconds']
        item=dict(**identity,warmup_seconds=warm,phases=phases,gradient_comparison=comparison,
            baseline_repeat=repeat,matched_pair_speedup=min(before,after)/phases['candidate']['median_seconds'])
        report['pairs'].append(item)
        print('GEO3K_MICRO2_PAIR_RESULT '+json.dumps({k:v for k,v in item.items() if k!='phases'},sort_keys=True),flush=True)
        del gradients,baseline,candidate; gc.collect()
    if state_digest(model)!=parameter_before or state_digest(optimizer)!=optimizer_before:
        raise RuntimeError('Probe changed live actor/optimizer state')
    report.update(status='MEASURED_NOT_PROMOTED',actor_unchanged=True,optimizer_unchanged=True,elapsed_seconds=time.monotonic()-started)
    with output.open('x') as stream:
        json.dump(report,stream,sort_keys=True); stream.flush(); os.fsync(stream.fileno())
    print('GEO3K_MICRO2_PROBE_COMPLETE '+json.dumps(dict(path=str(output),candidate_promoted=False)),flush=True)

def install():
    from qwen3vl.grpo import training
    if os.environ.get('GEO3K_BENCHMARK_COMPLETION_MICRO2')!='1': return
    if os.environ.get('GEO3K_RECOVERY_STEP')!='28' or os.environ.get('GEO3K_RECOVERY_ROLLOUT_STEP')!='7':
        raise RuntimeError('Microbatch probe only authorized on checkpoint28/7')
    original=training.completion_grad_accumulate_step
    def wrapped(*args,**kwargs):
        training.completion_grad_accumulate_step=original
        frame=inspect.currentframe().f_back
        try:
            path=Path(frame.f_code.co_filename)
            if hashlib.sha256(path.read_bytes()).hexdigest()!=RUNNER_SHA or frame.f_code.co_name!='main':
                raise RuntimeError('Probe caller is not pinned production runner')
            finished=threading.Event()
            def deadline():
                if not finished.wait(1800):
                    os.write(2,b'GEO3K_MICRO2_PROBE_TIMEOUT: no candidate update applied\n')
                    os._exit(124)
            watchdog=threading.Thread(target=deadline,daemon=True,name='micro2-probe-deadline')
            watchdog.start()
            try:
                run_probe(original,frame.f_locals,frame.f_globals)
            finally:
                finished.set()
        finally:
            del frame
        return original(*args,**kwargs)
    training.completion_grad_accumulate_step=wrapped

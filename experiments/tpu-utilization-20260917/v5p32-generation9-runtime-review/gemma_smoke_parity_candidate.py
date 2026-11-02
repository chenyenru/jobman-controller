"""Smoke-only raw log-probability check, isolated from GRPO behavior logps."""
import dataclasses
import functools
import json
import numpy as np

BATCH=16
TOKENS=1024
COMPLETION_LENGTH=1024  # Keep the validated 256+1024 attention shape.
LIMITS={'mean_abs_error':0.05,'p99_abs_error':0.25,'max_abs_error':1.0}


def comparison(actor,rollout,mask):
    actor=np.asarray(actor);rollout=np.asarray(rollout);mask=np.asarray(mask,dtype=bool)
    if actor.shape!=rollout.shape or mask.shape!=actor.shape:raise ValueError('Parity shape mismatch')
    if not np.any(mask):raise ValueError('No generated tokens to compare')
    a=actor[mask];b=rollout[mask]
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):raise ValueError('Nonfinite parity log probabilities')
    error=np.abs(a-b)
    result={'tokens':int(mask.sum()),'mean_abs_error':float(error.mean()),'p99_abs_error':float(np.quantile(error,.99)),'max_abs_error':float(error.max()),'limits':LIMITS}
    result['passed']=all(result[k]<=limit for k,limit in LIMITS.items())
    return result


def inputs(output,pad_id,eos_id):
    if len(output.tokens)<BATCH or output.logprobs is None:raise ValueError('Parity needs 16 completions with raw logprobs')
    tokens=np.full((BATCH,COMPLETION_LENGTH),pad_id,np.int32);logps=np.zeros((BATCH,COMPLETION_LENGTH),np.float32);mask=np.zeros((BATCH,COMPLETION_LENGTH),bool)
    for i,(seq,lps) in enumerate(zip(output.tokens[:BATCH],output.logprobs[:BATCH],strict=True)):
        if lps is None or len(seq)!=len(lps):raise ValueError('Completion/logprob alignment mismatch')
        n=min(len(seq),TOKENS)
        for j in range(n):
            if seq[j]==pad_id:break
            tokens[i,j]=seq[j];logps[i,j]=lps[j];mask[i,j]=True
            if seq[j] in {eos_id,1,106}:break
        if not mask[i].any():raise ValueError('Empty parity completion')
    return tokens,logps,mask


def install(rl_cluster,audit):
    import jax
    from maxtext.integration.vllm import maxtext_vllm_rollout
    # Configure raw, pre-temperature/filter logps at engine construction. They
    # are diagnostic only and are removed before control returns to the learner.
    cls=maxtext_vllm_rollout.MaxTextVllmRollout
    init=cls.__init__
    @functools.wraps(init)
    def rollout_init(self,rollout_actor,tokenizer,mesh,rollout_config,maxtext_config,cache_config_or_size=None):
        if rollout_config.return_logprobs:raise ValueError('Smoke parity expects baseline return_logprobs=False')
        rollout_config=dataclasses.replace(rollout_config,rollout_vllm_logprobs_mode='raw_logprobs')
        return init(self,rollout_actor,tokenizer,mesh,rollout_config,maxtext_config,cache_config_or_size=cache_config_or_size)
    cls.__init__=rollout_init
    generate=rl_cluster.RLEngine.generate
    captured={}
    @functools.wraps(generate)
    def checked(self,prompts,*args,**kwargs):
        sampler=self.rollout._sampler
        if sampler.config._processed_engine_kwargs.get('logprobs_mode')!='raw_logprobs':raise ValueError('Parity backend must return raw logps')
        old=sampler.config.return_logprobs;sampler.config.return_logprobs=True
        try:output=generate(self,prompts,*args,**kwargs)
        finally:sampler.config.return_logprobs=old
        try:
            tokens,rollout_logps,mask=inputs(output,self.rollout.pad_id(),self.rollout.eos_id())
            from global_parity_inputs import shared_global_input
            with self._get_mesh_and_logical_axis_rules_cm(rl_cluster.Role.ACTOR) as (mesh, _):
                axes=self.cluster_config.training_config.data_sharding_axis
                global_prompts=shared_global_input(np.asarray(output.left_padded_prompt_tokens)[:BATCH],mesh,axes)
                global_completions=shared_global_input(tokens,mesh,axes)
            actor=self.get_actor_per_token_logps(
                prompt_tokens=global_prompts,completion_tokens=global_completions,
                pad_id=self.rollout.pad_id(),eos_id=self.rollout.eos_id(),micro_batch_size=BATCH,temperature=1.0)
            # Gather only the 16x1024 diagnostic scalars, never model parameters.
            if not actor.is_fully_addressable:
                from jax.experimental import multihost_utils
                actor=multihost_utils.process_allgather(actor,tiled=True)
            with jax.transfer_guard('allow'):actor=np.asarray(actor)
            stage=captured.get('stage','before_update')
            np.savez_compressed(audit/('logprob-parity-'+stage+'.npz'),
                prompt_tokens=np.asarray(output.left_padded_prompt_tokens)[:BATCH],
                completion_tokens=tokens[:,:TOKENS],mask=mask[:,:TOKENS],
                actor_logps=actor[:,:TOKENS],rollout_logps=rollout_logps[:,:TOKENS])
            result=comparison(actor,rollout_logps,mask)
            result['first64']=comparison(actor[:,:64],rollout_logps[:,:64],mask[:,:64])
            result['passed']=result['passed'] and result['first64']['passed']
            prompt_lengths=(np.asarray(output.left_padded_prompt_tokens)[:BATCH]!=self.rollout.pad_id()).sum(axis=1)
            result['tokens_beyond_local_window']=int((mask & (prompt_lengths[:,None]+np.arange(COMPLETION_LENGTH)[None,:]>=1024)).sum())
            result.update(stage=captured.get('stage','before_update'),distribution='raw logits; actor temperature=1; no top-k/top-p transformation',batch=BATCH,max_completion_prefix=TOKENS)
            with (audit/'logprob-parity.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
            print('GEMMA_SMOKE_LOGPROB_PARITY '+json.dumps(result),flush=True)
            if not result['passed']:raise ValueError('Actor/rollout parity failed; inspect logprob-parity.jsonl')
            captured.update(engine=self,prompts=list(prompts[:BATCH]),args=args,kwargs=dict(kwargs),last_result=result)
        finally:
            output.logprobs=None
            if getattr(self.rollout,'output',None) is not None:self.rollout.output.logprobs=None
        return output
    rl_cluster.RLEngine.generate=checked
    synced={}
    sync=rl_cluster.RLEngine.sync_weights
    @functools.wraps(sync)
    def observed_sync(self,*args,**kwargs):
        result=sync(self,*args,**kwargs)
        if captured.get('engine') is self:
            with jax.transfer_guard('allow'):
                step=int(np.asarray(self.actor_trainer.optimizer.step[...]))
            synced.update(engine=self,optimizer_step=step,global_steps=self.global_steps)
        return result
    rl_cluster.RLEngine.sync_weights=observed_sync
    def after_update():
        if not captured:raise RuntimeError('No generation or pre-update parity evidence')
        engine=captured['engine']
        with jax.transfer_guard('allow'):step=int(np.asarray(engine.actor_trainer.optimizer.step[...]))
        if step!=1:raise RuntimeError('Expected exactly one measured optimizer update, got '+str(step))
        if (synced.get('engine') is not engine or synced.get('optimizer_step') != step
                or synced.get('global_steps') != engine.global_steps):
            raise RuntimeError('No successful learner weight sync for the measured optimizer step')
        captured['stage']='after_update'
        kwargs=dict(captured['kwargs']);kwargs['micro_batch_size']=BATCH
        engine.generate(captured['prompts'],*captured['args'],**kwargs)
        result={'phase':'E2E_COMPLETE_REVIEW_REQUIRED','optimizer_step':step,'parity_before_and_after':True,'production_authorized':False,'text_and_rewards_review':'required'}
        (audit/'smoke-result.json').write_text(json.dumps(result,indent=2)+'\n')
        print('GEMMA_SMOKE_E2E_COMPLETE '+json.dumps(result),flush=True)
    close=rl_cluster.RLEngine.close
    @functools.wraps(close)
    def checked_close(self):
        try:
            if not captured.get('after_update_complete'):
                after_update()
                captured['after_update_complete']=True
        finally:
            close(self)
    rl_cluster.RLEngine.close=checked_close
    return after_update

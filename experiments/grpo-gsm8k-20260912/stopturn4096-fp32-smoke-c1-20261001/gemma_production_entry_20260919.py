"""233-update Gemma RLVR on eight hosts (v5p-64 or v6e-32, see layouts.py): base recipe with rollouts stopped at the end of the model turn, 4096 context."""
import functools
import hashlib
import sys
import json
import os
from pathlib import Path


STOP_TOKEN_IDS=(1,105,106)  # <eos>, <|turn>, <turn|>


def encode(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    return str(value)


def validate_config(config, training_devices, sampling_devices, region="us-east5", devices=32, layout=None):
    import layouts
    layout=layout or layouts.current()
    if devices!=32:raise ValueError("Unsupported topology")
    micro=layout['micro']
    fsdp=layout['fsdp']
    expected = dict(model_name='gemma4-26b', batch_size=32,
        train_micro_batch_size=micro, rollout_micro_batch_size=16,
        max_prefill_predict_length=256, max_target_length=4096,
        num_batches=233, num_test_batches=0, learning_rate_schedule_steps=233,
        ici_fsdp_parallelism=fsdp, ici_tensor_parallelism=2, ici_expert_parallelism=1,
        rollout_data_parallelism=1, rollout_tensor_parallelism=2, rollout_expert_parallelism=devices//2,
        async_scheduling=False, use_pathways=False, use_weight_converter=False,
        enable_dp_attention=True, enable_expert_parallel=True,
        scan_layers=False, max_num_seqs=layout['max_num_seqs'], rl_offload_to_cpu=layout['offload'],
        vllm_num_gpu_blocks_override=layout['kv_blocks'], enable_wandb=True,
        reward_exact_answer=1., reward_white_space_format_match=1.,
        reward_exact_format_match=.1, reward_partial_format_match=0.,
        decode_sampling_temperature=.9, decode_sampling_top_k=50,
        decode_sampling_nucleus_p=.95,
        # 2026-10-01 fp32 restart: master weights, Adam moments and gradient accumulation in fp32;
        # compute dtype stays bfloat16. With bf16 weights, 5e-7 Adam steps rounded away on every
        # weight above ~1e-4 (stopturn4096: ~0.5% of weights changed in 35 steps, KL ~1e-3).
        weight_dtype='float32', mu_dtype='float32', grad_dtype='float32', dtype='bfloat16')
    if layout['context_parallel']>1:
        expected.update(ici_context_parallelism=layout['context_parallel'],context_parallel_strategy='all_gather',context_parallel_load_balance=False)
    for name, value in expected.items():
        if config.get(name) != value:
            raise ValueError(f'Resolved smoke mismatch: {name}={config.get(name)!r}, expected {value!r}')
    if training_devices != devices or sampling_devices != devices:
        raise ValueError(f"Exactly {devices} colocated TPU devices required")
    if config['rl']['num_generations'] != 8:
        raise ValueError('Eight generations per prompt required')
    if config['rl']['num_iterations'] != 1:
        raise ValueError('Exactly one GRPO iteration required')
    for phase, micro, shards in [('actor',micro,fsdp),('reference',micro,fsdp),('rollout',16,1)]:
        if 32 % micro or (micro*8) % shards:
            raise ValueError(f'{phase} batch indivisibility')
    if config.get('global_num_kv_heads', 2) % config['ici_tensor_parallelism']:
        raise ValueError('Global KV heads must divide tensor parallelism')
    if fsdp * config['ici_tensor_parallelism'] * config.get('ici_context_parallelism', 1) != devices:
        raise ValueError('Training mesh does not cover all devices')
    if not layouts.kv_capacity_ok(layout, config['vllm_num_gpu_blocks_override']):
        raise ValueError('Insufficient fixed KV capacity')
    buckets={'us-central1':'rebecca_central1','us-east5':'rebecca_east5','europe-west4':'rebecca_europe_west4'}
    if region not in buckets:raise ValueError('Unauthorized region')
    prefix='gs://'+buckets[region]+'/'
    if not config['load_parameters_path'].startswith(prefix):
        raise ValueError('Checkpoint must stay in '+region)
    if not config['base_output_directory'].startswith(prefix):
        raise ValueError('Output must stay in '+region)
    for prefix in ('sa_','local_sa_'):
        for suffix in ('block_q','block_kv','block_kv_compute','block_q_dkv',
                       'block_kv_dkv','block_kv_dkv_compute','block_q_dq','block_kv_dq'):
            name=prefix+suffix
            if config.get(name)!=256:
                raise ValueError('Forward/backward attention tiles must divide 4096: '+name)
        if config.get(prefix+'use_fused_bwd_kernel') is not False:
            raise ValueError('Unvalidated fused attention backward kernel: '+prefix)
    if config.get('use_tokamax_splash') is not False:
        raise ValueError('Unvalidated attention kernel family')


def main(devices=32):
    import layouts
    layout = layouts.current()
    if devices != 32 or os.environ.get('GEMMA_GRPO_HOST_OPTIMIZER','0')!='0':
        raise RuntimeError('Unsupported production placement')
    import gemma_production_kernel_contract as gemma_kernel_contract
    gemma_kernel_contract.validate_environment()
    import jax
    jax.distributed.initialize(initialization_timeout=300)
    assert jax.process_count()==8 and jax.device_count()==32 and jax.local_device_count()==4
    import gemma_bounded_init
    gemma_bounded_init.install()
    from absl import app
    from maxtext.trainers.post_train.rl import train_rl
    from tunix.rl import rl_cluster, rl_learner
    import gemma_direct_sync_guard

    if layout['long_context_cache']:
        # Long-context mapping: 128-token KV blocks so the fixed block count covers 4096-token sequences.
        from tunix.generate import vllm_sampler
        original_vllm_config = vllm_sampler.VllmSampler._vllm_config
        @functools.wraps(original_vllm_config)
        def long_context_cache(self, config):
            args = original_vllm_config(self, config)
            args['block_size'] = 128
            return args
        vllm_sampler.VllmSampler._vllm_config = long_context_cache

    root = Path(__file__).resolve().parent
    audit = root / (os.environ['JOB_ID']+'.worker-'+os.environ['GRPO_WORKER']+'.audit')
    os.environ['GRPO_AUDIT_DIR']=str(audit)   # gemma_split_train_step writes resolved-precision.json here
    audit.mkdir(exist_ok=True)
    import gemma_rollout_audit
    uploader = (gemma_rollout_audit.install_uploader(gemma_rollout_audit.output_directory(sys.argv),
                os.environ['GRPO_RUN_ID'], os.environ['TPU_ZONE'], 233) if os.environ['GRPO_WORKER']=='0' else None)
    gemma_kernel_contract.install(audit)
    placement={}
    original_setup = train_rl.model_creation_utils.setup_configs_and_devices

    @functools.wraps(original_setup)
    def setup(*args, **kwargs):
        result = original_setup(*args, **kwargs)
        trainer, sampler, training, sampling = result
        if set(training)!=set(sampling) or len(set(training))!=devices:
            raise ValueError("Actor and rollout must use the same unique physical devices")
        placement["devices"]=set(training)
        config = trainer.model_dump()
        (audit/'resolved-trainer.json').write_text(json.dumps(config,default=encode,indent=2)+'\n')
        (audit/'resolved-sampler.json').write_text(json.dumps(sampler.model_dump(),default=encode,indent=2)+'\n')
        validate_config(config,len(training),len(sampling),os.environ['TPU_ZONE'].rsplit('-',1)[0],devices)
        print(f'GEMMA_V6E{devices}_RESOLVED_CONFIG_PASSED',flush=True)
        return result
    train_rl.model_creation_utils.setup_configs_and_devices = setup
    # Match the actual MaxText destination, with full transformer-layer coverage.
    # Structural coverage is not numerical/logit parity; inspect saved text too.
    gemma_direct_sync_guard.install()
    import gemma_production_safe_transfer as gemma_safe_transfer
    gemma_safe_transfer.install()
    import gemma_shard_input_fix
    gemma_shard_input_fix.install()   # host-replicated batches must not be re-stacked per process

    # Preserve the established raw-logprob backend without diagnostic inference.
    import dataclasses
    from maxtext.integration.vllm import maxtext_vllm_rollout
    rollout_cls = maxtext_vllm_rollout.MaxTextVllmRollout
    rollout_init = rollout_cls.__init__
    @functools.wraps(rollout_init)
    def raw_backend(self, rollout_actor, tokenizer, mesh, rollout_config, maxtext_config, cache_config_or_size=None):
        # Gemma's only EOS is <eos>; the turn markers are special tokens, so string stops never
        # match. Stop on token IDs so a rollout is exactly one model turn.
        sampling=dict(rollout_config.rollout_vllm_sampling_kwargs or {},stop_token_ids=list(STOP_TOKEN_IDS))
        # train_rl.py copies weight_dtype into the vLLM engine kwargs ("dtype"); with fp32 master
        # weights that would make the engine and KV cache fp32. The rollout always runs bf16.
        engine=dict(rollout_config.rollout_vllm_kwargs or {},dtype='bfloat16')
        rollout_config = dataclasses.replace(rollout_config, rollout_vllm_logprobs_mode="raw_logprobs", rollout_vllm_sampling_kwargs=sampling, rollout_vllm_kwargs=engine)
        return rollout_init(self, rollout_actor, tokenizer, mesh, rollout_config, maxtext_config, cache_config_or_size=cache_config_or_size)
    rollout_cls.__init__ = raw_backend

    import gemma_rollout_ownership
    gemma_rollout_ownership.install(rl_cluster.RLEngine, audit)

    generate = rl_cluster.RLEngine.generate
    @functools.wraps(generate)
    def generation(self, prompts, *args, **kwargs):
        if not getattr(self, '_production_provenance_written', False):
            from maxtext.integration.vllm.maxtext_vllm_rollout import MaxTextVllmRollout, MaxTextVllmSampler
            if not isinstance(self.rollout,MaxTextVllmRollout) or not isinstance(self.rollout._sampler,MaxTextVllmSampler):
                raise ValueError('Guarded smoke requires the actual MaxText vLLM rollout and sampler')
            runner=self.rollout._sampler._model_runner
            if set(runner.mesh.devices.flat)!=placement["devices"]:
                raise ValueError("vLLM physical device membership differs from actor placement")
            effective=dict(runner.model.maxtext_config.get_keys())
            for key,value in {'model_name':'gemma4-26b','enable_dp_attention':True,
                              'prefuse_moe_weights':True,'fuse_expert_scales':False}.items():
                if effective.get(key)!=value:raise ValueError('Unvalidated inference kernel config: '+key)
            if runner.mesh.shape.get('expert',1)*runner.mesh.shape.get('model',1)*runner.mesh.shape.get('attn_dp_expert',1)<=1:
                raise ValueError('Expected the expert-parallel inference kernel')
            hf_config=runner.model.cfg.hf_text_config.to_dict()
            backend=gemma_kernel_contract.validate_backend(
                len(runner.kv_cache_config.kv_cache_groups),runner.kv_cache_dtype,
                runner.model_config.logprobs_mode,engine_dtype=runner.model_config.dtype)
            contract=gemma_kernel_contract.validate_effective(
                json.loads((audit/'resolved-trainer.json').read_text()),
                json.loads(json.dumps(effective,default=encode)),hf_config,dict(runner.mesh.shape))
            if layout['long_context_cache']:
                block_size=runner.kv_cache_config.kv_cache_groups[0].kv_cache_spec.block_size
                if block_size!=128 or not layouts.kv_capacity_ok(layout,runner.kv_cache_config.num_blocks,block_size):
                    raise ValueError(f'Insufficient actual KV capacity: {runner.kv_cache_config.num_blocks} blocks of {block_size}')
                backend.update(kv_block_size=block_size,kv_capacity_tokens=runner.kv_cache_config.num_blocks*block_size)
            contract.update(backend)
            (audit/'resolved-kernel-contract.json').write_text(json.dumps(contract,indent=2)+'\n')
            (audit/'resolved-vllm-adapter.json').write_text(json.dumps(
                {'config':effective,'mesh':dict(runner.mesh.shape),
                 'device_order':[{'id':d.id,'process_index':d.process_index} for d in runner.mesh.devices.flat],
                 'axis_order':list(runner.mesh.axis_names),'moe_layout':'global gate/up halves; global MLP padding'},
                default=encode,indent=2)+'\n')
            prefixes=('jax._src.dispatch','tunix.generate','tunix.rl','maxtext.integration.vllm','maxtext.layers','tpu_inference','gemma_','memory_kind_transfer')
            sources={}
            for name,module in sorted(sys.modules.copy().items()):
                path=getattr(module,'__file__',None)
                if name.startswith(prefixes) and path and Path(path).is_file():
                    sources[name]={'path':path,'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest()}
            proof={'schema_version':1,'sources':sources,
                   'trainer_sha256':hashlib.sha256((audit/'resolved-trainer.json').read_bytes()).hexdigest(),
                   'sampler_sha256':hashlib.sha256((audit/'resolved-sampler.json').read_bytes()).hexdigest(),
                   'prompt_sha256':hashlib.sha256(json.dumps(prompts,default=encode).encode()).hexdigest(),
                   'vllm_weights':'actor, reference, and rollout weights remain device resident',
                   'layout':layout['accelerator'],'diagnostic':'raw sampled-token logps at actor T=1; 256+3840 padded scoring shape; rollouts stop at end of turn'}
            proof['kernel_artifacts']={name:hashlib.sha256((audit/name).read_bytes()).hexdigest() for name in ('kernel-contract.json','resolved-kernel-contract.json','resolved-vllm-adapter.json','effective-fused-kernel.py','effective-moe-binding.py')}
            proof['manifest_hash']=hashlib.sha256(json.dumps(proof,sort_keys=True).encode()).hexdigest()
            (audit/'runtime-provenance.json').write_text(json.dumps(proof,indent=2)+'\n')
            # JAX process0 need not be cloud worker0 (r3 used worker6).
            import wandb
            if wandb.run is not None:
                metadata={'runtime_provenance_hash':proof['manifest_hash']}
                if os.environ.get('GEMMA_STAGED_SMOKE')=='1':
                    metadata['staged_protocol_sha256']=hashlib.sha256((root/'gemma-staged-protocol.json').read_bytes()).hexdigest()
                # Runtime evidence can change after recovery; keep attempt history.
                attempt_key = os.environ.get('GRPO_RUN_ID', 'unknown')
                metadata['runtime_provenance_by_attempt'] = dict(
                    wandb.run.config.get('runtime_provenance_by_attempt', {}),
                    **{attempt_key: proof['manifest_hash']})
                # Full resolved hyperparameters on the run's Config tab (user request 2026-10-02).
                resolved=json.loads((audit/'resolved-trainer.json').read_text())
                keys=['learning_rate','lr_schedule_type','warmup_steps_fraction','learning_rate_final_fraction','learning_rate_schedule_steps','adam_b1','adam_b2','adam_weight_decay','gradient_clipping_threshold',
                      'batch_size','train_micro_batch_size','rollout_micro_batch_size','num_batches','max_prefill_predict_length','max_target_length','weight_dtype','mu_dtype','grad_dtype','dtype',
                      'decode_sampling_temperature','decode_sampling_top_k','decode_sampling_nucleus_p','reward_exact_answer','reward_white_space_format_match','reward_exact_format_match','reward_partial_format_match','penalty_incorrect_format','penalty_incorrect_answer',
                      'reasoning_start_token','reasoning_end_token','solution_start_token','solution_end_token','checkpoint_period','max_num_checkpoints_to_keep','ici_fsdp_parallelism','ici_tensor_parallelism','rollout_expert_parallelism','rollout_tensor_parallelism','hbm_utilization_vllm','vllm_num_gpu_blocks_override','max_num_seqs','rl_offload_to_cpu','attention','model_name','load_parameters_path','dataset_name','train_split','data_shuffle_seed']
                hp={k:resolved.get(k) for k in keys};hp.update({'rl.'+k:v for k,v in (resolved.get('rl') or {}).items()});hp['stop_token_ids']=list(STOP_TOKEN_IDS);hp['total_steps']=233
                metadata['hyperparameters']=hp
                metadata['resolved_trainer']={k:v for k,v in resolved.items() if not isinstance(v,(dict,list)) or k=='rl'}
                wandb.run.config.update(metadata, allow_val_change=True)
        self._production_provenance_written = True
        print('GRPO_PRODUCTION_GENERATING expanded_prompts='+str(len(prompts)),flush=True)
        import gemma_intermediate_cache
        output = gemma_intermediate_cache.run(self, generate, prompts, args, kwargs, audit, root)
        if os.environ['GRPO_WORKER']=='0':
            with (audit/'completions.jsonl').open('a') as handle:
                for prompt,text,tokens in zip(prompts,output.text,output.tokens,strict=True):
                    handle.write(json.dumps(dict(prompt=prompt,completion=text,tokens=tokens),default=encode)+'\n')
        print('GRPO_PRODUCTION_GENERATION_COMPLETE completions='+str(len(output.text)),flush=True)
        return output
    rl_cluster.RLEngine.generate = generation

    rewards = rl_learner.RLLearner._compute_rewards
    @functools.wraps(rewards)
    def reward(self,prompts,completions,mode,step=None,**kwargs):
        values = rewards(self,prompts,completions,mode,step=step,**kwargs)
        if os.environ['GRPO_WORKER']=='0':
            answers=kwargs.get('answer',[None]*len(completions))
            with (audit/'rewards.jsonl').open('a') as handle:
                for prompt,text,answer,value in zip(prompts,completions,answers,values,strict=True):
                    handle.write(json.dumps(dict(prompt=prompt,completion=text,answer=answer,reward=value),default=encode)+'\n')
            if uploader:
                uploader.add(gemma_rollout_audit.rows_for(prompts,completions,answers,values,step))
        print('GRPO_PRODUCTION_REWARDS_COMPLETE count='+str(len(values)),flush=True)
        return values
    rl_learner.RLLearner._compute_rewards = reward
    import gemma_split_train_step
    gemma_split_train_step.install()
    import gemma_serial_residency
    gemma_serial_residency.install(rl_cluster, rl_learner, audit)
    update=rl_cluster.RLEngine.update_actor
    @functools.wraps(update)
    def measured(self,*args,**kwargs):
        self._serial_prepared.wait()
        import gemma_intermediate_cache
        gemma_intermediate_cache.snapshot_batches(self, args[0] if args else kwargs['train_ds'], root)
        result=update(self,*args,**kwargs)
        import jax,time
        with jax.transfer_guard('allow'):
            step=int(self.actor_trainer.optimizer.step[...])
        record=dict(phase='TRAINING',optimizer_step=step,microbatch=self.actor_trainer.iter_steps,total_optimizer_steps=233,observed_at=time.time())
        p=audit/'production-progress.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(record));t.replace(p)
        print('GRPO_PRODUCTION_PROGRESS '+json.dumps(record),flush=True)
        if uploader:
            uploader.after_update(step)
        return result
    rl_cluster.RLEngine.update_actor=measured

    # SMOKE-ONLY (2026-10-01): the reference logprobs for the second 64-row chunk of each rollout batch came
    # back as garbage inside the RL process but are clean in isolation. Score the same inputs three ways in
    # place and report per-pass garbage rows: chunked (production), chunked again after a device barrier,
    # and one single-call pass. Returns the production (first) result so the run behaves as before.
    ref_logps=rl_cluster.RLEngine.get_ref_per_token_logps
    @functools.wraps(ref_logps)
    def checked_ref(self,prompt_tokens,completion_tokens,pad_id,eos_id,micro_batch_size=None,**kw):
        import jax,numpy as np
        import jax.numpy as jnp
        from jax.experimental import multihost_utils
        def gather(o):return np.asarray(multihost_utils.process_allgather(o,tiled=True)).astype(np.float32)
        ct=np.asarray(completion_tokens);valid=ct!=pad_id
        def bad_rows(a):return np.where(((a<-20)&valid).any(axis=1))[0].tolist()
        out1=ref_logps(self,prompt_tokens,completion_tokens,pad_id,eos_id,micro_batch_size=micro_batch_size,**kw);jax.block_until_ready(out1);jax.effects_barrier()
        a1=gather(out1)
        out2=ref_logps(self,prompt_tokens,completion_tokens,pad_id,eos_id,micro_batch_size=micro_batch_size,**kw);jax.block_until_ready(out2);jax.effects_barrier()
        a2=gather(out2)
        out3=ref_logps(self,prompt_tokens,completion_tokens,pad_id,eos_id,micro_batch_size=int(prompt_tokens.shape[0]),**kw);jax.block_until_ready(out3)
        a3=gather(out3)
        print('GRPO_REF_CHECK '+json.dumps(dict(rows=int(a1.shape[0]),chunk_rows=micro_batch_size,pass1_bad=bad_rows(a1),pass2_bad=bad_rows(a2),single_call_bad=bad_rows(a3))),flush=True)
        return out1
    rl_cluster.RLEngine.get_ref_per_token_logps=checked_ref
    app.run(train_rl.main)


if __name__ == '__main__':
    main(devices=32)

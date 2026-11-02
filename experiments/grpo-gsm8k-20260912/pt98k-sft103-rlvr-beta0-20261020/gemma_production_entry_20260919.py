"""Gemma 4 26B-A4B PostTraining9.8k -> RLVR GRPO with KL off (beta=0): runs A/B from SFT updates 309/103 and run C from the
base (2026-10-22), on the plan's layouts (layouts.py: us-east5-a v5p-64, guarded us-east5-b v6e-32).

The GSM8K SFT->RLVR recipe (fp32 master weights, 32 prompts x 8 generations, rollout log-probs as the old policy, rollouts
stopped at the end of the model turn, budget instrumentation) with the PostTraining9.8k prompts in the SFT's exact order
(one RL step = one SFT update's 32 rows), the eval-grader reward (pt98k_reward.py) and 8192 total tokens
(2048-token prompt slot + 6144 generated). plan.json sets the run (start checkpoint, steps, data).
"""
import functools
import hashlib
import sys
import json
import os
import time
from pathlib import Path


STOP_TOKEN_IDS=(1,105,106)  # <eos>, <|turn>, <turn|>
PLAN=json.loads((Path(__file__).resolve().parent/'plan.json').read_text())
TOTAL_STEPS=int(PLAN['total_steps'])
PROMPT_TOKENS,TOTAL_TOKENS=2048,8192


def encode(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    return str(value)


def validate_config(config, training_devices, sampling_devices, region="us-east5", devices=None, layout=None):
    import layouts
    layout=layout or layouts.current()
    if devices is None:devices=layouts.devices(layout)
    if devices!=layouts.devices(layout):raise ValueError("Unsupported topology")
    micro=layout['micro']
    fsdp=layout['fsdp']
    expected = dict(model_name='gemma4-26b', batch_size=32,
        train_micro_batch_size=micro, rollout_micro_batch_size=16,
        max_prefill_predict_length=PROMPT_TOKENS, max_target_length=TOTAL_TOKENS, kv_cache_buffer=256,
        # One RL step per SFT update: exactly TOTAL_STEPS*32 rows in step order (no prompt exceeds 2048 tokens).
        num_batches=TOTAL_STEPS, num_test_batches=0, learning_rate_schedule_steps=TOTAL_STEPS, num_epoch=1,
        hf_train_files=PLAN['data']['file'], dataset_processor_path=PLAN['data']['processor'],
        reward_functions_path=PLAN['reward']['file'], reward_functions=','.join(PLAN['reward']['functions']),
        stop_strings=None, enable_prefix_caching=False,
        ici_fsdp_parallelism=fsdp, ici_tensor_parallelism=2, ici_expert_parallelism=1,
        rollout_data_parallelism=1, rollout_tensor_parallelism=2, rollout_expert_parallelism=devices//2,
        async_scheduling=False, use_pathways=False, use_weight_converter=False,
        enable_dp_attention=True, enable_expert_parallel=True,
        scan_layers=False, max_num_seqs=layout['max_num_seqs'], rl_offload_to_cpu=layout['offload'],
        vllm_num_gpu_blocks_override=layout['kv_blocks'], enable_wandb=True,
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
    if config['rl'].get('grpo_beta') != 0.0:
        raise ValueError('This run requires KL beta = 0')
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
                raise ValueError('Forward/backward attention tiles must divide 2048 and 6144: '+name)
        if config.get(prefix+'use_fused_bwd_kernel') is not False:
            raise ValueError('Unvalidated fused attention backward kernel: '+prefix)
    if config.get('use_tokamax_splash') is not False:
        raise ValueError('Unvalidated attention kernel family')
    if config.get('load_parameters_path')!=PLAN['init_checkpoint']['model_params']:
        raise ValueError('Start checkpoint differs from the plan')
    for key in ('learning_rate','adam_b1','adam_b2','adam_weight_decay','gradient_clipping_threshold','warmup_steps_fraction','learning_rate_final_fraction'):
        if config.get(key)!=PLAN['optimizer'][key]:raise ValueError('Optimizer differs from the GSM8K RLVR recipe: '+key)


def main():
    import layouts
    layout = layouts.current()
    devices = layouts.devices(layout)
    if os.environ.get('GEMMA_GRPO_HOST_OPTIMIZER','0')!='0':
        raise RuntimeError('Unsupported production placement')
    import gemma_production_kernel_contract as gemma_kernel_contract
    gemma_kernel_contract.validate_environment()
    import jax
    jax.distributed.initialize(initialization_timeout=300)
    assert jax.process_count()==layout['workers'] and jax.device_count()==devices and jax.local_device_count()==4
    import gemma_bounded_init
    gemma_bounded_init.install()
    from absl import app
    from maxtext.trainers.post_train.rl import train_rl
    gemma_bounded_init.install_no_reference()   # beta 0: no reference model (unused by GRPO when beta == 0)
    # The parquet already holds the SFT's rows in RL step order: prepare_datasets' grain shuffle(seed) must not reorder it.
    import grain
    prepare_datasets=train_rl.prepare_datasets
    @functools.wraps(prepare_datasets)
    def ordered_datasets(trainer_config,*args,**kwargs):
        shuffle=grain.MapDataset.shuffle
        def keep_order(self,*a,**k):return self
        grain.MapDataset.shuffle=keep_order
        try:return prepare_datasets(trainer_config,*args,**kwargs)
        finally:grain.MapDataset.shuffle=shuffle
    train_rl.prepare_datasets=ordered_datasets
    from tunix.rl import rl_cluster, rl_learner
    import gemma_direct_sync_guard

    if layout['long_context_cache']:
        # Long-context mapping (v6e layouts only): 128-token KV blocks.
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
                os.environ['GRPO_RUN_ID'], os.environ['TPU_ZONE'], TOTAL_STEPS) if os.environ['GRPO_WORKER']=='0' else None)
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
    gemma_bounded_init.install_rollout()   # dummy-loaded rollout layer Params: zeros, replaced by the guarded first sync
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
            # 8192-token sizing (layouts.py): 4 attention groups x 16 sequences x 8448 tokens. A shortfall only makes vLLM
            # preempt and recompute (slower, same samples' distribution), so it is recorded and reported, not fatal.
            block_size=runner.kv_cache_config.kv_cache_groups[0].kv_cache_spec.block_size
            kv_ok=block_size==layout['block_tokens'] and layouts.kv_capacity_ok(layout,runner.kv_cache_config.num_blocks,block_size)
            backend.update(kv_block_size=block_size,kv_blocks=runner.kv_cache_config.num_blocks,
                           kv_capacity_tokens=runner.kv_cache_config.num_blocks*block_size,kv_capacity_ok=kv_ok,
                           max_model_len=runner.model_config.max_model_len)
            print(('GRPO_KV_CAPACITY ok ' if kv_ok else 'WARNING GRPO_KV_CAPACITY short ')+json.dumps(backend),flush=True)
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
                   'vllm_weights':'actor and rollout weights remain device resident (no reference model at beta 0: gemma_bounded_init.install_no_reference)',
                   'layout':layout['accelerator'],'diagnostic':'raw sampled-token logps at actor T=1; 2048+6144 padded scoring shape; rollouts stop at end of turn'}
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
                # Runs A and B may train on different hardware (2026-10-22): each attempt's TPU, from its restored step on.
                metadata['hardware_by_attempt'] = dict(
                    wandb.run.config.get('hardware_by_attempt', {}),
                    **{attempt_key: dict(accelerator=os.environ['TPU_ACCELERATOR'], zone=os.environ['TPU_ZONE'], devices=devices,
                                         layout={k: layout[k] for k in ('micro','fsdp','context_parallel','max_num_seqs','kv_blocks','block_tokens')},
                                         first_step=int(self.global_steps)+1)})
                # Full resolved hyperparameters on the run's Config tab (user request 2026-10-02).
                resolved=json.loads((audit/'resolved-trainer.json').read_text())
                keys=['learning_rate','lr_schedule_type','warmup_steps_fraction','learning_rate_final_fraction','learning_rate_schedule_steps','adam_b1','adam_b2','adam_weight_decay','gradient_clipping_threshold',
                      'batch_size','train_micro_batch_size','rollout_micro_batch_size','num_batches','max_prefill_predict_length','max_target_length','weight_dtype','mu_dtype','grad_dtype','dtype',
                      'decode_sampling_temperature','decode_sampling_top_k','decode_sampling_nucleus_p','reward_exact_answer','reward_white_space_format_match','reward_exact_format_match','reward_partial_format_match','penalty_incorrect_format','penalty_incorrect_answer',
                      'checkpoint_period','max_num_checkpoints_to_keep','ici_fsdp_parallelism','ici_tensor_parallelism','rollout_expert_parallelism','rollout_tensor_parallelism','hbm_utilization_vllm','vllm_num_gpu_blocks_override','max_num_seqs','rl_offload_to_cpu','attention','model_name','load_parameters_path','dataset_name','hf_train_files','dataset_processor_path','reward_functions_path','reward_functions','kv_cache_buffer']
                hp={k:resolved.get(k) for k in keys};hp.update({'rl.'+k:v for k,v in (resolved.get('rl') or {}).items()});hp['stop_token_ids']=list(STOP_TOKEN_IDS);hp['total_steps']=TOTAL_STEPS
                hp['reward']=PLAN['reward']['description'];hp['data_order']=PLAN['data']['order'];hp['start_sft_update']=PLAN['init_checkpoint']['sft_update'];hp['init_kind']=PLAN['init_checkpoint'].get('kind')
                hp['data_parquet_sha256']=PLAN['data']['sha256'];hp['experiment_id']=PLAN['experiment_id']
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
    blocks = json.loads((root/'data'/'step-blocks.json').read_text())   # RL step k -> sorted row indices of SFT update start+k
    if len(blocks)!=TOTAL_STEPS or hashlib.sha256(json.dumps(blocks).encode()).hexdigest()!=PLAN['data']['step_blocks_sha256']:
        raise RuntimeError('step-blocks.json differs from the plan')
    import pt98k_runtime
    def guard_failure(message):   # every worker records it (attempt-tagged), so the controller blocks without parsing logs
        q=audit/'guard-failure.json';tmp=q.with_suffix('.tmp');tmp.write_text(json.dumps(dict(message=message,run_id=os.environ['GRPO_RUN_ID'],at=time.time())));tmp.replace(q)
    guard=pt98k_runtime.DataOrderGuard(blocks,generations=8,on_fail=guard_failure)
    @functools.wraps(rewards)
    def reward(self,prompts,completions,mode,step=None,**kwargs):
        # Data-order guard: every RL step trains exactly the 32 rows the SFT trained on at the matching update, each with
        # exactly 8 samples (review 2026-10-21: exact multiset, not membership).
        expected=int(self.rl_engine.global_steps)+1
        if guard.observe(expected,kwargs['rl_step'],kwargs['row_index']):
            rows=sorted(guard.blocks[expected-1])
            print(f'GRPO_DATA_ORDER_VERIFIED rl_step={expected} rows={len(rows)} samples_per_row=8',flush=True)
            if os.environ['GRPO_WORKER']=='0':
                with (audit/'data-order.jsonl').open('a') as handle:handle.write(json.dumps(dict(rl_step=expected,rows=rows,samples_per_row=8,at=time.time()))+'\n')
        values = rewards(self,prompts,completions,mode,step=step,**kwargs)
        if os.environ['GRPO_WORKER']=='0':
            answers=kwargs.get('reference_answer',[None]*len(completions))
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
    # Restored runs: copy the restored actor into vLLM before the first rollout (pt98k_runtime.sync_restored_policy). Here
    # tunix's actor offload after the restore already does it (offload + shared backbone); this protects other layouts.
    from flax import nnx
    learner_init=rl_learner.RLLearner.__init__
    @functools.wraps(learner_init)
    def restored_policy(self,*a,**kw):
        learner_init(self,*a,**kw)
        import jax,jax.numpy as jnp
        engine=self.rl_engine
        with jax.transfer_guard('allow'):
            step=int(engine.actor_trainer.optimizer.step[...])
        def actor_state():return nnx.state(engine.actor_trainer.model,nnx.Param)
        def fingerprint():
            # Host-side numpy over this host's first local shard of 4 leaves: no XLA program. The actor is offloaded to pinned
            # host memory here, and a jitted reduction over it compiled a host-offloaded collective that aborted run B's first
            # attempt (2026-10-22, a4683ff816be: 'MegaScaleCollectiveOutputStart only works in multi slice environment').
            import numpy as np
            out=[]
            with jax.transfer_guard('allow'):
                for x in jax.tree.leaves(actor_state())[:4]:
                    shard=min(x.addressable_shards,key=lambda s:s.device.id)
                    out.append(float(np.asarray(shard.data).astype(np.float32).sum(dtype=np.float64)))
            return out
        def write(record):
            q=audit/'restore.json';tmp=q.with_suffix('.tmp');tmp.write_text(json.dumps(record));tmp.replace(q)
        sharing=[getattr(r,'name',str(r)) for r in engine._backbone_sharing_map.get(rl_cluster.Role.ACTOR,[])]
        offload=bool(engine.cluster_config.offload_to_cpu)
        pt98k_runtime.sync_restored_policy(engine,actor_state,lambda s:engine.rollout.update_params(s,(nnx.Param,)),step,
                                           os.environ['GRPO_RUN_ID'],write,fingerprint,
                                           extra=dict(offload_to_cpu=offload,actor_backbone_shared_with=sharing),
                                           total_steps=TOTAL_STEPS,on_fail=guard_failure)
        # Progress as restored: a restore of the final checkpoint trains nothing more, and the controller must still see
        # its step to complete the run (Codex re-review #2).
        record=dict(phase='RESTORED',optimizer_step=step,microbatch=engine.actor_trainer.iter_steps,total_optimizer_steps=TOTAL_STEPS,observed_at=time.time(),
                    accelerator=os.environ['TPU_ACCELERATOR'])
        q=audit/'production-progress.json';tmp=q.with_suffix('.tmp');tmp.write_text(json.dumps(record));tmp.replace(q)
    rl_learner.RLLearner.__init__=restored_policy
    update=rl_cluster.RLEngine.update_actor
    @functools.wraps(update)
    def measured(self,*args,**kwargs):
        self._serial_prepared.wait()
        import gemma_intermediate_cache
        gemma_intermediate_cache.snapshot_batches(self, args[0] if args else kwargs['train_ds'], root)
        import jax,time
        with jax.transfer_guard('allow'):
            before=int(self.actor_trainer.optimizer.step[...])
        result=update(self,*args,**kwargs)
        # tunix calls update_actor once per microbatch: the optimizer stays in pinned host memory between those calls
        # (only scalar host reads of optimizer.step happen there) and is back on device after the update step.
        with jax.transfer_guard('allow'):
            step=int(self.actor_trainer.optimizer.step[...])
        guard.assert_advanced(before,step)   # every step this update completed trained exactly its 32 x 8 batch
        record=dict(phase='TRAINING',optimizer_step=step,microbatch=self.actor_trainer.iter_steps,total_optimizer_steps=TOTAL_STEPS,observed_at=time.time(),
                    accelerator=os.environ['TPU_ACCELERATOR'])
        # HBM peak since process start (training and rollout share the chips), per update: the guarded layout's record.
        stats=[d.memory_stats() or {} for d in jax.local_devices()]
        hbm=dict(accelerator=os.environ['TPU_ACCELERATOR'],optimizer_step=step,run_id=os.environ['GRPO_RUN_ID'],at=time.time(),
                 peak_gib=round(max(s.get('peak_bytes_in_use',0) for s in stats)/2**30,2),limit_gib=round(min(s.get('bytes_limit',0) for s in stats)/2**30,2))
        q=audit/'hbm.json';tmp=q.with_suffix('.tmp');tmp.write_text(json.dumps(hbm));tmp.replace(q)
        p=audit/'production-progress.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(record));t.replace(p)
        print('GRPO_PRODUCTION_PROGRESS '+json.dumps(record),flush=True)
        if uploader:
            uploader.after_update(step)
        return result
    rl_cluster.RLEngine.update_actor=measured
    sync_weights=rl_cluster.RLEngine.sync_weights
    @functools.wraps(sync_weights)
    def optimizer_on_device_at_step_end(self,*args,**kwargs):
        # End of every global step (before the residency swap, the weight sync and the next rollout): the optimizer must
        # be on device; a no-op after a normal update step. Checkpoint saves happen earlier, inside train() on the update
        # microbatch, after gemma_split_train_step has already moved it back (Fable #3; Codex follow-up 2 #2).
        gemma_split_train_step.ensure_optimizer_on_device(self.actor_trainer)
        return sync_weights(self,*args,**kwargs)
    rl_cluster.RLEngine.sync_weights=optimizer_on_device_at_step_end
    # Compute-budget instrumentation (gsm8k-budget-metrics-20261012). Observation only; installed last so
    # it times the patched loop. Cumulative totals persist beside the job (they count lost work too).
    import budget_metrics, gemma_grpo_budget
    budget_config = json.loads(Path('/home/rebecca/gemma4-26b-gsm8k-20260911/model-assets/config.json').read_text())
    budget = budget_metrics.StepBudget(run_id=os.environ['GRPO_RUN_ID'], arm='rl', accelerator=os.environ['TPU_ACCELERATOR'],
        chips=devices, n_active=budget_metrics.active_params_from_hf_config(budget_config)['n_active_flops'],
        output_dir=audit, total_steps=TOTAL_STEPS,
        state_path=root/(os.environ['JOB_ID']+'.worker-'+os.environ['GRPO_WORKER']+'.budget-cumulative.json'))
    budget.cumulative['run_id'] = os.environ['GRPO_RUN_ID']
    budget.start_attempt()
    gemma_grpo_budget.install(rl_cluster, budget, num_iterations=1)
    app.run(train_rl.main)


if __name__ == '__main__':
    main()

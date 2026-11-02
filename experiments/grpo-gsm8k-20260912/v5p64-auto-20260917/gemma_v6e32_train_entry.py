"""One-update central v6e-32 smoke: resolved guards and worker-local audits."""
import functools
import hashlib
import sys
import json
import os
from pathlib import Path


def encode(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    return str(value)


def validate_config(config, training_devices, sampling_devices, region="us-central1"):
    expected = dict(model_name='gemma4-26b', batch_size=32,
        train_micro_batch_size=2, rollout_micro_batch_size=16,
        max_prefill_predict_length=256, max_target_length=1280,
        num_batches=1, num_test_batches=0, learning_rate_schedule_steps=1,
        ici_fsdp_parallelism=16, ici_tensor_parallelism=2, ici_expert_parallelism=1,
        rollout_data_parallelism=1, rollout_tensor_parallelism=2, rollout_expert_parallelism=16,
        async_scheduling=False, use_pathways=False, use_weight_converter=False,
        scan_layers=False, max_num_seqs=4, rl_offload_to_cpu=True,
        vllm_num_gpu_blocks_override=64, enable_wandb=True,
        reward_exact_answer=1., reward_white_space_format_match=1.,
        reward_exact_format_match=.1, reward_partial_format_match=0.,
        decode_sampling_temperature=.9, decode_sampling_top_k=50,
        decode_sampling_nucleus_p=.95, weight_dtype='bfloat16',
        mu_dtype='bfloat16', grad_dtype='bfloat16')
    for name, value in expected.items():
        if config.get(name) != value:
            raise ValueError(f'Resolved smoke mismatch: {name}={config.get(name)!r}, expected {value!r}')
    if training_devices != 32 or sampling_devices != 32:
        raise ValueError('Exactly 32 colocated TPU devices required')
    if config['rl']['num_generations'] != 8:
        raise ValueError('Eight generations per prompt required')
    for phase, micro, shards in [('actor',2,16),('reference',2,16),('rollout',16,4)]:
        if 32 % micro or (micro*8) % shards:
            raise ValueError(f'{phase} batch indivisibility')
    if 64*128 < 4*(1280+256):
        raise ValueError('Insufficient fixed KV capacity')
    buckets={'us-central1':'rebecca_central1','us-east5':'rebecca_east5'}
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
                raise ValueError('Forward/backward attention tiles must divide 1280: '+name)
        if config.get(prefix+'use_fused_bwd_kernel') is not False:
            raise ValueError('Unvalidated fused attention backward kernel: '+prefix)
    if config.get('use_tokamax_splash') is not False:
        raise ValueError('Unvalidated attention kernel family')


def main():
    if (os.environ.get('GEMMA_V5P64_AUTO_SMOKE') != '1' or
            os.environ.get('GRPO_SMOKE_ONLY') != '1' or
            os.environ.get('TPU_ZONE','').rsplit('-',1)[0] not in {'us-central1','us-east5'} or
            os.environ.get('GEMMA_GRPO_HOST_OPTIMIZER','0') != '0'):
        raise RuntimeError('Only the authorized regional v6e-32 smoke is supported')
    import gemma_kernel_contract
    gemma_kernel_contract.validate_environment()
    from absl import app
    from maxtext.trainers.post_train.rl import train_rl
    from tunix.rl import rl_cluster, rl_learner
    import gemma_direct_sync_guard

    root = Path(__file__).resolve().parent
    audit = root / (os.environ['JOB_ID']+'.worker-'+os.environ['GRPO_WORKER']+'.audit')
    audit.mkdir(exist_ok=True)
    gemma_kernel_contract.install(audit)
    original_setup = train_rl.model_creation_utils.setup_configs_and_devices

    @functools.wraps(original_setup)
    def setup(*args, **kwargs):
        result = original_setup(*args, **kwargs)
        trainer, sampler, training, sampling = result
        config = trainer.model_dump()
        (audit/'resolved-trainer.json').write_text(json.dumps(config,default=encode,indent=2)+'\n')
        (audit/'resolved-sampler.json').write_text(json.dumps(sampler.model_dump(),default=encode,indent=2)+'\n')
        validate_config(config,len(training),len(sampling),os.environ['TPU_ZONE'].rsplit('-',1)[0])
        print('GEMMA_V6E32_RESOLVED_CONFIG_PASSED',flush=True)
        return result
    train_rl.model_creation_utils.setup_configs_and_devices = setup
    # Match the actual MaxText destination, with full transformer-layer coverage.
    # Structural coverage is not numerical/logit parity; inspect saved text too.
    gemma_direct_sync_guard.install()
    import gemma_safe_transfer
    gemma_safe_transfer.install()

    import gemma_rollout_ownership
    gemma_rollout_ownership.install(rl_cluster.RLEngine, audit)

    generate = rl_cluster.RLEngine.generate
    @functools.wraps(generate)
    def generation(self, prompts, *args, **kwargs):
        if not (audit/'runtime-provenance.json').exists():
            runner=self.rollout._sampler._model_runner
            effective=dict(runner.model.maxtext_config.get_keys())
            for key,value in {'model_name':'gemma4-26b','enable_dp_attention':True,
                              'prefuse_moe_weights':True,'fuse_expert_scales':False}.items():
                if effective.get(key)!=value:raise ValueError('Unvalidated inference kernel config: '+key)
            if runner.mesh.shape.get('expert',1)*runner.mesh.shape.get('model',1)<=1:
                raise ValueError('Expected the expert-parallel inference kernel')
            hf_config=runner.model.cfg.hf_text_config.to_dict()
            backend=gemma_kernel_contract.validate_backend(
                len(runner.kv_cache_config.kv_cache_groups),runner.kv_cache_dtype,
                runner.model_config.logprobs_mode)
            contract=gemma_kernel_contract.validate_effective(
                json.loads((audit/'resolved-trainer.json').read_text()),
                json.loads(json.dumps(effective,default=encode)),hf_config,dict(runner.mesh.shape))
            contract.update(backend)
            (audit/'resolved-kernel-contract.json').write_text(json.dumps(contract,indent=2)+'\n')
            (audit/'resolved-vllm-adapter.json').write_text(json.dumps(
                {'config':effective,'mesh':dict(runner.mesh.shape),'moe_layout':'global gate/up halves; global MLP padding'},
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
                   'vllm_weights':'device resident; NNX actor/reference offload remains enabled',
                   'diagnostic':'raw sampled-token logps at actor T=1; first16 completions all valid tokens up to1024; 256+1024 padded scoring shape'}
            proof['kernel_artifacts']={name:hashlib.sha256((audit/name).read_bytes()).hexdigest() for name in ('kernel-contract.json','resolved-kernel-contract.json','resolved-vllm-adapter.json','effective-fused-kernel.py','effective-moe-binding.py')}
            proof['manifest_hash']=hashlib.sha256(json.dumps(proof,sort_keys=True).encode()).hexdigest()
            (audit/'runtime-provenance.json').write_text(json.dumps(proof,indent=2)+'\n')
            # JAX process0 need not be cloud worker0 (r3 used worker6).
            import wandb
            if wandb.run is not None:wandb.run.config.update({'runtime_provenance_hash':proof['manifest_hash']})
        print('GEMMA_SMOKE_GENERATING expanded_prompts='+str(len(prompts)),flush=True)
        output = generate(self,prompts,*args,**kwargs)
        if os.environ['GRPO_WORKER']=='0':
            with (audit/'completions.jsonl').open('a') as handle:
                for prompt,text,tokens in zip(prompts,output.text,output.tokens,strict=True):
                    handle.write(json.dumps(dict(prompt=prompt,completion=text,tokens=tokens),default=encode)+'\n')
        print('GEMMA_SMOKE_GENERATION_COMPLETE completions='+str(len(output.text)),flush=True)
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
        print('GEMMA_SMOKE_REWARDS_COMPLETE count='+str(len(values)),flush=True)
        return values
    rl_learner.RLLearner._compute_rewards = reward
    import gemma_smoke_parity
    gemma_smoke_parity.install(rl_cluster, audit)
    app.run(train_rl.main)


if __name__ == '__main__':
    main()

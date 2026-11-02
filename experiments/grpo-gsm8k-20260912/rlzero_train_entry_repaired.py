"""Run the pinned GRPO trainer with explicit protocol guards and audit output."""
import functools
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PROFILE = os.environ.get('RLZERO_PROFILE', 'west4-smoke')
if PROFILE not in {'west4-smoke', 'central-smoke'}:
    raise ValueError('Unknown explicit RLZERO_PROFILE')
CENTRAL = PROFILE == 'central-smoke'
FIXED_KV_BLOCKS = os.environ.get('RLZERO_FIXED_KV_BLOCKS')
if FIXED_KV_BLOCKS is not None:
    if not CENTRAL or FIXED_KV_BLOCKS != '256':
        raise ValueError('Only the reviewed central fixed 256-block profile is allowed')
ROLLOUT_OVERRIDES = dict(kv_cache_dtype='bfloat16', generation_config='vllm', seed=42)
if FIXED_KV_BLOCKS is not None:
    ROLLOUT_OVERRIDES['num_gpu_blocks_override'] = 256
AUDIT = ROOT / (os.environ['JOB_ID'] + '.worker-' + os.environ['GRPO_WORKER'] + '.audit')
AUDIT.mkdir(exist_ok=True)

from maxtext.trainers.post_train.rl import train_rl
from absl import app
from rlzero_correctness import configure_plain_tokenizer

train_rl.configure_tokenizer_chat_template = configure_plain_tokenizer

# This repair is specific to the direct-MaxText Gemma backend.
from gemma_direct_sync_guard import install as install_direct_sync_guard
install_direct_sync_guard()


def encode(value):
    if hasattr(value, 'value'):
        return value.value
    if hasattr(value, 'tolist'):
        return value.tolist()
    return str(value)


original_setup = train_rl.model_creation_utils.setup_configs_and_devices


@functools.wraps(original_setup)
def guarded_setup(*args, **kwargs):
    result = original_setup(*args, **kwargs)
    trainer, sampler, training_devices, sampling_devices = result
    config = trainer.model_dump()
    checks = dict(model_name='gemma4-26b', batch_size=32, train_micro_batch_size=2 if CENTRAL else 1,
        rollout_micro_batch_size=16, max_prefill_predict_length=512, max_target_length=2560,
        num_batches=1, train_steps=1, learning_rate_schedule_steps=225,
        num_test_batches=0, eval_interval=0, use_pathways=False, async_scheduling=False,
        use_weight_converter=True, reward_functions='correctness_reward', chat_template_path='',
        ici_fsdp_parallelism=16 if CENTRAL else 8, ici_tensor_parallelism=2, ici_expert_parallelism=1,
        rollout_data_parallelism=1, rollout_tensor_parallelism=2, rollout_expert_parallelism=16 if CENTRAL else 8)
    for key, value in checks.items():
        actual = getattr(trainer, key)
        if actual != value:
            raise ValueError(f'Resolved configuration mismatch: {key}={actual!r}, expected {value!r}')
    device_count = 32 if CENTRAL else 16
    if len(training_devices) != device_count or len(sampling_devices) != device_count:
        raise ValueError(f'Exact {device_count}-device colocated topology required')
    for name in ('reward_white_space_format_match','reward_exact_format_match','reward_partial_format_match',
                 'penalty_incorrect_format','penalty_incorrect_answer'):
        assert getattr(trainer, name) == 0, name
    assert config['rl']['num_generations'] == 8
    assert config['rl']['grpo_beta'] == 0.05
    assert config['rl']['grpo_epsilon'] == 0.2
    assert config['rl']['num_iterations'] == 1
    assert config['rl']['use_agentic_rollout'] is False
    config['effective_rollout_overrides'] = ROLLOUT_OVERRIDES
    text = json.dumps(config, default=encode, sort_keys=True, indent=2)
    (AUDIT / 'resolved-trainer.json').write_text(text+'\n')
    (AUDIT / 'resolved-sampler.json').write_text(json.dumps(sampler.model_dump(),default=encode,sort_keys=True,indent=2)+'\n')
    print('RLZERO_RESOLVED_CONFIG_SHA256='+hashlib.sha256(text.encode()).hexdigest(),flush=True)
    return result


train_rl.model_creation_utils.setup_configs_and_devices = guarded_setup
original_rollout_config = train_rl.base_rollout.RolloutConfig


def explicit_rollout_config(*args, **kwargs):
    kwargs['rollout_vllm_kwargs'] = dict(kwargs.get('rollout_vllm_kwargs') or {}, **ROLLOUT_OVERRIDES)
    assert kwargs['temperature'] == 0.9 and kwargs['top_p'] == 0.95 and kwargs['top_k'] == 50
    assert kwargs['max_tokens_to_generate'] == 2048 and kwargs['max_prompt_length'] == 512
    (AUDIT / 'rollout-config.json').write_text(json.dumps(kwargs, default=encode, sort_keys=True,indent=2)+'\n')
    return original_rollout_config(*args, **kwargs)


train_rl.base_rollout.RolloutConfig = explicit_rollout_config
original_dataset = train_rl.get_dataset


@functools.wraps(original_dataset)
def checked_dataset(config, split='train', data_files=None, dataset_name=None):
    expected = ROOT / 'protocol/gemma4-base-rlzero-west4-v1/train.parquet'
    assert split == 'train' and data_files == str(expected)
    assert hashlib.sha256(expected.read_bytes()).hexdigest() == '2110247adaaa4b3fc64b6c08e60b20e5207d5b884db183c7667116130c6847bd'
    data = original_dataset(config, split=split, data_files=data_files, dataset_name=dataset_name)
    assert len(data) == 7217
    return data


train_rl.get_dataset = checked_dataset

# Observational input-shape audit at the pinned phase boundaries. These records
# distinguish Python dispatch/JIT tracing from completed device execution; they
# are not a substitute for optimizer metrics or a successful smoke.
from tunix.rl import rl_cluster
from tunix.rl.inference import inference_worker
from tunix.sft import peft_trainer
import inspect
import jax
from tpu_inference.runner import kv_cache

original_kv_allocator = kv_cache._get_kv_cache_allocator
seen_kv_allocations = set()


@functools.wraps(original_kv_allocator)
def audited_kv_allocator(cache_shape, cache_dtype, sharding):
    record = dict(shape=list(cache_shape), dtype=str(cache_dtype),
                  mesh=dict(sharding.mesh.shape), spec=str(sharding.spec),
                  device_ids=[int(d.id) for d in sharding.mesh.devices.flat])
    key = json.dumps(record, sort_keys=True)
    if key not in seen_kv_allocations:
        seen_kv_allocations.add(key)
        with (AUDIT / 'kv-allocations.jsonl').open('a') as handle:
            handle.write(key+'\n')
        print('RLZERO_KV_ALLOCATION '+key, flush=True)
    return original_kv_allocator(cache_shape, cache_dtype, sharding)


kv_cache._get_kv_cache_allocator = audited_kv_allocator


def audit_phase(phase, values, event='dispatch'):
    arrays = []
    for path, value in jax.tree_util.tree_flatten_with_path(values)[0]:
        if hasattr(value, 'shape'):
            arrays.append(dict(path=str(path), shape=list(value.shape),
                               dtype=str(getattr(value, 'dtype', None)),
                               sharding=str(getattr(value, 'sharding', None))))
    record = dict(phase=phase, event=event, arrays=arrays,
                  device_execution_verified=False)
    with (AUDIT / 'phase-inputs.jsonl').open('a') as handle:
        handle.write(json.dumps(record, default=encode, sort_keys=True)+'\n')
    print('RLZERO_PHASE_INPUTS '+json.dumps(record,default=encode),flush=True)


def install_phase_audit(cls, method, phase, names, event='dispatch'):
    original = getattr(cls, method)
    signature = inspect.signature(original)

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        audit_phase(phase, {key:bound.arguments.get(key) for key in names}, event)
        return original(*args, **kwargs)

    setattr(cls, method, wrapper)


install_phase_audit(inference_worker.InferenceWorker, 'get_ref_per_token_logps',
                    'reference_scoring_microbatch', ('prompt_tokens','completion_tokens'))
install_phase_audit(peft_trainer.PeftTrainer, '_train_step',
                    'actor_forward_backward', ('inputs','is_update_step'), event='jit-trace')
original_generate = rl_cluster.RLEngine.generate


@functools.wraps(original_generate)
def audited_generate(self, prompts, *args, **kwargs):
    print('RLZERO_ROLLOUT_DISPATCH '+json.dumps(dict(expanded_prompts=len(prompts),
          micro_batch_size=kwargs.get('micro_batch_size'),
          apply_chat_template=kwargs.get('apply_chat_template',False))),flush=True)
    output = original_generate(self, prompts, *args, **kwargs)
    audit_phase('rollout_output', output, event='returned')
    return output


rl_cluster.RLEngine.generate = audited_generate

from gemma_rollout_cache_lifecycle import install as install_cache_lifecycle
install_cache_lifecycle()

if __name__ == '__main__':
    app.run(train_rl.main)

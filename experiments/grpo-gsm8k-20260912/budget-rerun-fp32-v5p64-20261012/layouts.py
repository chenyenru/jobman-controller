"""Per-TPU layouts for the one end-of-turn 4096 Gemma GRPO run.

The recipe (batch 32 x 8 generations, rewards, sampling, lr, KL, 233 steps,
4096 total tokens, stop tokens) is identical on every layout; only how it is
mapped onto the hardware differs. Both TPUs have 8 hosts x 4 chips.
"""
import os

TOTAL_TOKENS = 4096
PROMPT_TOKENS = 256
LAYOUTS = {
    # Proven at 1280 (peak 15.7 of 95.7 GiB/chip); 4096 fits with the same mapping.
    # offload=True: every run that has trained a step used rl_offload_to_cpu=true. The resident-vLLM
    # path (offload=False) was first exercised by the 2026-10-01 fp32 smoke and corrupted reference
    # logprobs on half the rows of later microbatches (forward verified clean in isolation).
    'v5p-64': dict(zones=('us-east5-a', 'us-central1-a'), micro=8, fsdp=16, context_parallel=1, max_num_seqs=16,
                   offload=True, kv_blocks=640, long_context_cache=False),
    # v6e-32 (31 GiB/chip) deliberately absent: the fp32 master-weight restart only runs on v5p-64.
}
LAYOUT_KEYS = ('train_micro_batch_size', 'ici_fsdp_parallelism', 'ici_context_parallelism', 'context_parallel_strategy',
               'context_parallel_load_balance', 'max_num_seqs', 'rl_offload_to_cpu', 'vllm_num_gpu_blocks_override')


def current():
    """The layout for this process's TPU; refuses any other placement."""
    accelerator, zone = os.environ.get('TPU_ACCELERATOR'), os.environ.get('TPU_ZONE')
    layout = LAYOUTS.get(accelerator)
    if (layout is None or zone not in layout['zones'] or os.environ.get('GEMMA_GRPO_PRODUCTION') != '1'
            or os.environ.get('TPU_WORKER_COUNT') != '8'):
        raise RuntimeError('Unsupported production placement: %s in %s' % (accelerator, zone))
    return dict(layout, accelerator=accelerator)


def grad_accumulation(layout):
    return 32 // layout['micro']


def command_args(layout):
    args = ['train_micro_batch_size=%d' % layout['micro'], 'ici_fsdp_parallelism=%d' % layout['fsdp'],
            'max_num_seqs=%d' % layout['max_num_seqs'], 'rl_offload_to_cpu=%s' % str(layout['offload']).lower(),
            'vllm_num_gpu_blocks_override=%d' % layout['kv_blocks']]
    if layout['context_parallel'] > 1:
        args += ['ici_context_parallelism=%d' % layout['context_parallel'], 'context_parallel_strategy=all_gather',
                 'context_parallel_load_balance=false']
    return args


def apply(plan, accelerator):
    """Rewrite a resolved plan's hardware mapping for the TPU it will run on."""
    layout = LAYOUTS[accelerator]
    command = [a for a in plan['command'] if a.split('=', 1)[0] not in LAYOUT_KEYS]
    plan = dict(plan, command=command + command_args(layout), env=dict(plan['env'], TPU_ACCELERATOR=accelerator))
    plan['layout'] = accelerator
    return plan


def kv_capacity_ok(layout, blocks, block_tokens=128, buffer=PROMPT_TOKENS):
    # vLLM holds max_num_seqs sequences per data-parallel attention group; the
    # long-context mapping has four such groups.
    groups = 4 if layout['long_context_cache'] else 1
    return blocks * block_tokens >= groups * layout['max_num_seqs'] * (TOTAL_TOKENS + buffer)

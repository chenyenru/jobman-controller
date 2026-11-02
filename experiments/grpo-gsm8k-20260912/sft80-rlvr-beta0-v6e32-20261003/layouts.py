"""Per-TPU layouts for the SFT-start beta=0 Gemma GRPO runs (one exact TPU per run, see plan.json).

The recipe (batch 32 x 8 generations, rewards, sampling, lr, 4096 total tokens, stop tokens, fp32 master
weights) is identical on every layout; only how it is mapped onto the hardware differs.
"""
import json
import os
from pathlib import Path

TOTAL_TOKENS = 4096
PROMPT_TOKENS = 256
ALL_LAYOUTS = {
    # Proven by the fp32 stop-turn run (5.7 min/step, FSDP16xTP2, offload=True).
    'v5p-64': dict(zones=('us-east5-a',), workers=8, micro=8, fsdp=16, context_parallel=1, max_num_seqs=16,
                   offload=True, kv_blocks=640, long_context_cache=False),
    # Same mapping on half the chips: FSDP8xTP2, rollout EP8xTP2. micro 8 -> 4 (accumulation 4 -> 8, effective batch
    # unchanged) after the first attempt bb651bb58c3d OOMed loading jit_accumulate (69.32G needed, 66.27G free) on 2026-10-03.
    'v5p-32': dict(zones=('us-east5-a',), workers=4, micro=4, fsdp=8, context_parallel=1, max_num_seqs=16,
                   offload=True, kv_blocks=640, long_context_cache=False),
    # The bf16 stop-turn run's v6e-32 mapping (micro 1, FSDP8 x CP2 x TP2, 128-token KV blocks), now with fp32
    # master weights (~13 GiB/chip of 31.25); memory fit unverified. User 2026-10-03: SFT-80 run on the east5 v6e-32.
    'v6e-32': dict(zones=('us-east5-b',), workers=8, micro=1, fsdp=8, context_parallel=2, max_num_seqs=4,
                   offload=True, kv_blocks=1024, long_context_cache=True),
}
_PLAN = json.loads((Path(__file__).parent / 'plan.json').read_text())
LAYOUTS = {a: ALL_LAYOUTS[a] for a in (_PLAN['capacity_policy'].get('accelerators') or [_PLAN['capacity_policy']['accelerator']])}
LAYOUT_KEYS = ('train_micro_batch_size', 'ici_fsdp_parallelism', 'ici_context_parallelism', 'context_parallel_strategy',
               'context_parallel_load_balance', 'max_num_seqs', 'rl_offload_to_cpu', 'vllm_num_gpu_blocks_override',
               'rollout_expert_parallelism')


def devices(layout):
    return layout['workers'] * 4


def current():
    """The layout for this process's TPU; refuses any other placement."""
    accelerator, zone = os.environ.get('TPU_ACCELERATOR'), os.environ.get('TPU_ZONE')
    layout = LAYOUTS.get(accelerator)
    if (layout is None or zone not in layout['zones'] or os.environ.get('GEMMA_GRPO_PRODUCTION') != '1'
            or os.environ.get('TPU_WORKER_COUNT') != str(layout['workers'])):
        raise RuntimeError('Unsupported production placement: %s in %s' % (accelerator, zone))
    return dict(layout, accelerator=accelerator)


def grad_accumulation(layout):
    return 32 // layout['micro']


def command_args(layout):
    args = ['train_micro_batch_size=%d' % layout['micro'], 'ici_fsdp_parallelism=%d' % layout['fsdp'],
            'max_num_seqs=%d' % layout['max_num_seqs'], 'rl_offload_to_cpu=%s' % str(layout['offload']).lower(),
            'vllm_num_gpu_blocks_override=%d' % layout['kv_blocks'], 'rollout_expert_parallelism=%d' % (devices(layout) // 2)]
    if layout['context_parallel'] > 1:
        args += ['ici_context_parallelism=%d' % layout['context_parallel'], 'context_parallel_strategy=all_gather',
                 'context_parallel_load_balance=false']
    return args


def apply(plan, accelerator):
    """Rewrite a resolved plan's hardware mapping for the TPU it will run on."""
    layout = LAYOUTS[accelerator]
    command = [a for a in plan['command'] if a.split('=', 1)[0] not in LAYOUT_KEYS]
    plan = dict(plan, command=command + command_args(layout),
                env=dict(plan['env'], TPU_ACCELERATOR=accelerator, TPU_WORKER_COUNT=str(layout['workers'])))
    plan['layout'] = accelerator
    # Workers build LAYOUTS from their staged plan.json. regional_plan.resolve starts from the last attempt's resolved
    # plan, whose capacity_policy can predate a newly allowed accelerator (2026-10-04: v5p-32 attempts died in current()).
    plan['capacity_policy'] = _PLAN['capacity_policy']
    # Likewise the checkpoint cadence (user 2026-10-04: every 5 optimizer steps); resolve() only overlays tuning keys.
    cadence = [a for a in _PLAN['command'] if a.split('=', 1)[0] in ('checkpoint_period', 'max_num_checkpoints_to_keep')]
    keys = {a.split('=', 1)[0] for a in cadence}
    plan['command'] = [a for a in plan['command'] if a.split('=', 1)[0] not in keys] + cadence
    plan['checkpoint_period'] = _PLAN['checkpoint_period']
    return plan


def kv_capacity_ok(layout, blocks, block_tokens=128, buffer=PROMPT_TOKENS):
    groups = 4 if layout['long_context_cache'] else 1
    return blocks * block_tokens >= groups * layout['max_num_seqs'] * (TOTAL_TOKENS + buffer)

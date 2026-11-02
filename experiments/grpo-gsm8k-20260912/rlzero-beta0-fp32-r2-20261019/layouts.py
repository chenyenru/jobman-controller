"""Per-TPU layouts for the beta=0 RL-Zero GRPO run (v5p-64 preferred, then v5p-32, then v6e-32; all us-east5).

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
    # master weights (~13 GiB/chip of 31.25). The SFT80 beta=0 run trained 113 steps with this mapping (2026-10-03/04).
    'v6e-32': dict(zones=('us-east5-b',), workers=8, micro=1, fsdp=8, context_parallel=2, max_num_seqs=4,
                   offload=True, kv_blocks=1024, long_context_cache=True),
    # User 2026-10-18: v6e-64 (16 hosts x 4 chips). The v6e-32 mapping on twice the chips: FSDP16 x CP2 x TP2, micro 2 (accumulation
    # 16; effective batch 32 x 8 unchanged). Each FSDP shard still holds one sequence per microstep (micro*8/fsdp = 1, as on the
    # v6e-32), while weights/optimizer state per chip halve; rollout EP32 x TP2 (kernel expert shards = EP*2 = 64: 128 experts -> 2 per shard). UNVALIDATED: a failure
    # before its first optimizer step disables it (controller.py, unvalidated_layouts).
    # 2026-10-20 (Fable review): 1536 KV blocks. EP32 rollouts have 8 attention groups (EP/4), so 4 sequences x 4352 tokens per group
    # need >= 1088 blocks; the 10-20 v6e-64 log shows vLLM can hold 1827 at hbm_utilization 0.6 (an override of 2048 would exceed it)
    # and that 1024 gives only 30 concurrent sequences of the 32 needed.
    'v6e-64': dict(zones=('us-east5-b',), workers=16, micro=2, fsdp=16, context_parallel=2, max_num_seqs=4,
                   offload=True, kv_blocks=1536, long_context_cache=True),
}
_PLAN = json.loads((Path(__file__).parent / 'plan.json').read_text())
LAYOUTS = {a: ALL_LAYOUTS[a] for a in _PLAN['capacity_policy']['accelerators']}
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
    return plan


def kv_capacity_ok(layout, blocks, block_tokens=128, buffer=PROMPT_TOKENS):
    groups = devices(layout) // 8 if layout['long_context_cache'] else 1   # attention groups = rollout EP / 4 (v6e-32: 4, v6e-64: 8)
    return blocks * block_tokens >= groups * layout['max_num_seqs'] * (TOTAL_TOKENS + buffer)

"""TPU layouts of the PostTraining9.8k SFT -> RLVR (beta=0) runs: the us-east5-a v5p-64 (user 2026-10-20) and, since
2026-10-22, us-east5-b v6e-32s (user: both runs in parallel; run A prefers the v5p-64, run B trains on v6e-32).

The GSM8K RL's validated v5p-64 mapping (FSDP16 x TP2 trainer, rollout EP16 x TP2, offload, 16 sequences per attention
group), resized for 8192-token sequences (2048 prompt slot + 6144 generated) instead of 4096:
- train micro batch 8 -> 4 prompts (gradient accumulation 4 -> 8; effective batch 32 x 8 unchanged). Each FSDP shard then
  holds 2 sequences x 8192 = 16K tokens per microstep, the same activation/logit volume as the validated 4 x 4096
  (GSM8K smoke peak 29.9 GB of 95.7 GB per chip with fp32 master weights).
- KV cache: 36,864 blocks of 16 tokens = 589,824 tokens. Rollouts use EP16 / 4 = 4 attention groups of up to 16
  sequences, each needing max_target_length + kv_cache_buffer = 8448 tokens: 4 x 16 x 8448 = 540,672 tokens. At
  max_model_len 8448 vLLM picks 16-token blocks on this slice (the GSM8K runs at 4352 got 256-token blocks), so the
  first attempt's 2,304 blocks held only 36,864 tokens (4.4 full sequences; 2026-10-21 attempt 380113789447, logged by
  the entry's GRPO_KV_CAPACITY check). vLLM fits 49,937 such blocks at hbm_utilization 0.6, so 36,864 (~36 GB/chip) fits.

v6e-32 (8 hosts x 4 chips, 31.25 GiB HBM per chip; GUARDED: plan capacity_policy.unvalidated_layouts):
- The RL-Zero runs' validated v6e-32 mapping (r1/r2 and the GSM8K SFT80 run: FSDP8 x CP2 x TP2, train micro 1 prompt, offload,
  rollout EP16 x TP2, 4 sequences per attention group, 128-token KV blocks), at 8192 tokens. Micro 1 is the smallest
  possible (8 generations over 8 FSDP shards), so gradient accumulation is 32 (effective batch 32 x 8 unchanged). Each
  chip then holds 1 sequence x 8192 / CP2 = 4,096 tokens per microstep, twice the validated 2,048: that is the memory risk.
  fp32 params + Adam + accumulator are ~12.6 GB/chip (offloaded to host during rollouts).
- KV cache: 4 attention groups x 4 sequences x 8448 tokens = 135,168 tokens = 1,056 blocks of 128; 1,152 blocks
  (147,456 tokens) leaves 9% headroom. The fit rests on evidence, not a per-token estimate: vLLM held 1,827 blocks of 128
  on the v6e-64 at hbm_utilization 0.6 (same per-chip budget), and r1's v6e-32 ran with a 1,024-block override.
- Unvalidated at 8192: a failure before the attempt's first new optimizer step disables the layout (controller), which is
  reported as a blocker; the first update's HBM peak is recorded (audit/hbm.json).
- 2026-10-22 run A b273233167df: restore 45 and the first rollout fit; the first accumulation microstep did not
  ('jit_accumulate' needed 19.56G, 16.51G free; resident: actor 3.2G + grad accumulator 3.2G + Adam 6.33G + ~2G).
  offload_optimizer_for_accumulate keeps the fp32 Adam moments in pinned host memory during the microsteps
  (gemma_split_train_step.move_optimizer): ~22.8G free for the 19.56G program, same values and programs. Also set on
  the v6e-64 (same 4,096 tokens per chip; margin for a layout that never completed a step).

v5p-32 (4 hosts x 4 chips, 95.7 GB; GUARDED; user 2026-10-22 pool "Add v5p-32 and v6e-64"):
- The RL-Zero v5p-32 mapping (FSDP8 x TP2, offload, rollout EP8 x TP2, 16 sequences per attention group), with train micro
  4 -> 2 (accumulation 16): each FSDP shard then holds 2 x 8192 = 16K tokens per microstep, as on the validated
  v5p-64 (micro 4) and r1's v5p-32 at 4096 (micro 4); fp32 state is ~25 GB/chip here (twice the v5p-64's).
- KV: EP8 / 4 = 2 attention groups x 16 x 8448 = 270,336 tokens = 16,896 blocks of 16 (vLLM picks 16-token blocks at
  max_model_len 8448 on v5p); 18,432 blocks (294,912 tokens, 9% headroom). The v5p-64 held 49,937 such blocks at 0.6.
v6e-64 (16 hosts x 4 chips, 31.25 GiB; GUARDED, fully unvalidated: the RL-Zero v6e-64 layout never completed a step):
- The RL-Zero v6e-64 mapping (FSDP16 x CP2 x TP2, micro 2 / accumulation 16, offload, rollout EP32 x TP2, 128-token
  blocks): 16 sequences / 16 FSDP = 1 x 8192 / CP2 = 4,096 tokens per chip per microstep, as on our v6e-32 layout.
- KV: EP32 / 4 = 8 attention groups. 4 sequences per group would need 8 x 4 x 8448 = 270,336 tokens = 2,112 blocks of
  128, above the 1,827 vLLM fit on this slice at 0.6 (r2's v6e-64 log). So 3 sequences per group: 8 x 3 x 8448 = 202,752
  tokens = 1,584 blocks; 1,664 blocks (212,992 tokens, 5% headroom, 9% under the measured 1,827).
"""
import json
import os
from pathlib import Path

TOTAL_TOKENS = 8192
PROMPT_TOKENS = 2048
KV_BUFFER = 256
ALL_LAYOUTS = {
    'v5p-64': dict(zones=('us-east5-a',), workers=8, micro=4, fsdp=16, context_parallel=1, max_num_seqs=16,
                   offload=True, kv_blocks=36864, long_context_cache=False, block_tokens=16),
    'v6e-32': dict(zones=('us-east5-b',), workers=8, micro=1, fsdp=8, context_parallel=2, max_num_seqs=4,
                   offload=True, kv_blocks=1152, long_context_cache=True, block_tokens=128, offload_optimizer_for_accumulate=True),
    'v5p-32': dict(zones=('us-east5-a',), workers=4, micro=2, fsdp=8, context_parallel=1, max_num_seqs=16,
                   offload=True, kv_blocks=18432, long_context_cache=False, block_tokens=16),
    'v6e-64': dict(zones=('us-east5-b',), workers=16, micro=2, fsdp=16, context_parallel=2, max_num_seqs=3,
                   offload=True, kv_blocks=1664, long_context_cache=True, block_tokens=128, offload_optimizer_for_accumulate=True),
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


def attention_groups(layout):
    return devices(layout) // 2 // 4   # rollout EP / 4 (kernel contract attn_dp_expert)


def kv_capacity_ok(layout, blocks, block_tokens=None):
    block_tokens = block_tokens or layout['block_tokens']
    return blocks * block_tokens >= attention_groups(layout) * layout['max_num_seqs'] * (TOTAL_TOKENS + KV_BUFFER)

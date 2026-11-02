# Raw outputs of the decode-gap scripts (run on worker 1 against xprof-fsdp4-b64/plugins/profile/2026_10_09_17_47_08)

Profile context: profile_rollout.py, fsdp4 rollout layout (4 chips/host), rollout batch 64, cache 5120, max_new_tokens 1024 for the traced call,
QWEN3VL_VISION_WINDOW_MAX unset (old quadratic vision attention -> 35.5 s prefill). Production since then: per-image vision windows, 4096 new tokens.
Production decode timing: sampler stage logs, decode_done - prefill_done = ~82 s for 4096 steps at batch 64 (~20 ms/step).

## decode_gap.py (chrome trace.json.gz, TPU:0)
modules: jit__prefill_model_fn 35528.2 ms; jit__decode_fn 6195.4 ms
DECODE: ops 85743 recorded, busy(sum) 243.2 ms, busy(union) 178.7 ms
op counts in decode window: fusion 46720, while 614, all-reduce 1260, copy 17081, all-gather 306, bitcast_reduce_fusion 306, dynamic-slice_bitcast_fusion 307

## decode_timeline.py
prefill end t=36.670 s, decode start t=36.704 s, decode module end t=42.900 s on all 8 TPU pids (6195-6200 ms each), trace end 57.06 s
host: sampler.py:79 _block_until_ready from t=36.71 to 57.03 s (20320 ms); PjitFunction(_decode_fn) 20.4 ms dispatch

## decode_tail.py
device events (any TPU pid, any line) starting after decode end: none
host events in [decode end, +14 s] other than the long waits: none

## decode_hlo_stats.py (xprof hlo_stats tool on the raw xplane.pb, program id 2247600576558876181 = jit__decode_fn)
decode rows 4113 of 9184; decode total self time 49553.9 ms
convolution fusion 17549.1 ms (35.4%) occ 810532
loop fusion        17103.7 ms (34.5%) occ 12858774
all-reduce          9402.2 ms (19.0%) occ 369104
slice               3330.4 ms (6.7%)  occ 5746029
all-gather           976.2 ms (2.0%)  occ 89780
data formatting      632.7 ms         occ 560416
copy-done            419.9 ms         occ 2148548
while                 52.8 ms         occ 179562
bound by: HBM 46715.6 ms, Compute 2361.7, VMEM Write 474.0
top op: all-reduce.731 bf16[64,151936] 836.2 ms x2488; attention fusions bf16[16,5120,8,128] -> bf16[16,8,128,4] ~190-204 ms x~2496 each at ~1.0-1.09 TB/s

## decode_cats.py (same data, per step = divide by 2496 occurrences of per-step ops; grouped by output/input shapes)
loop fusion 6.85 ms/step, 5152 ops/step:
  2.666 ms 1151/step out bf16[16,5120,8,128] in bf16[16,5120,8,128] s32[] s32[]
  1.576 ms 1151/step out pred[] in s32[4] s32[3] s32[1]
  0.994 ms 1151/step out s32[4] in s32[16,4] s32[]
  0.981 ms 1151/step out s32[1,4] in s32[16,4] s32[]
  0.249 ms 36/step out f32[4,16,8] in f32[16,8,1,4,5120] f32[4,16,8]
slice 1.33 ms/step, 2302 ops/step: 0.681 s32[1] from s32[4]; 0.654 s32[3] from s32[4]
all-reduce 3.77 ms/step, 148/step: 2.173 bf16[64,12288] x36; 0.770 bf16[64,8,128] x36; 0.476 f32[64] x72.9; 0.335 bf16[64,151936] x1
convolution fusion 7.03 ms/step, 325/step: 2.769 out bf16[16,8,128,4] in bf16[16,5120,8,128] f32[16,8,1,4,5120] x36; 2.641 out f32[4,16,8] in f32[16,8,1,4,5120] bf16[16,5120,8,128] x36;
  0.760 bf16[64,12288] from bf16[1024,12288] x71.9; 0.281; 0.158; 0.154; 0.135 (lm head bf16[64,151936] from bf16[1024,151936]); 0.132
(while category: 179562 occurrences / 2496 = ~72 per step)

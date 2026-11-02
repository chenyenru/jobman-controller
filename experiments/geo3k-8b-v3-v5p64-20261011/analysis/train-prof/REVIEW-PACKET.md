# Review packet: v3 training-update profile and speed-up recommendations (2026-10-12)

Context: Qwen3-VL-8B GRPO on Geo3K, TPU v5p-64 (8 hosts x 4 chips; actor mesh fsdp=8 x tp=4), JAX 0.9.2, Flax nnx.
Experiment dir /home/rebecca/geo3k-8b-v3-v5p64-20261011 (config-train.yaml, source/). Per rollout batch: 48 prompts x 8
answers = 384 answers per host; 4 optimizer updates; each update = 96 micro-steps; completion_micro_batch_size=1
(each micro-step is ONE global SPMD program with one row per host, 8 rows over the 32-chip mesh); remat BLOCK;
sequence buckets 2048/3072/4096/5120; fp32 master weights cast to bf16 inside the jitted grad step
(training.compute_view); QWEN3VL_DEBUG_NONFINITE=1 in production (per-micro host sync + float() probes).
Training loop: source/qwen3vl/grpo/runner.py ~lines 1030-1290; grad step source/qwen3vl/grpo/training.py
_completion_grad_accumulate_step_impl (~384-490); aux merge source/qwen3vl/grpo/tracking.py merge_objective_aux (276).

## How it was measured
- analysis/train-prof/prof_entry.py runs train_entry.py's setup unchanged, no W&B/checkpoints/eval; a logging hook
  traces rank 0. launch.sh = production env (QWEN3VL_KV_WRITE=shared_cond, QWEN3VL_CAUSAL_MASK=index, ...).
- Run A (00:36-01:13 UTC): traced update 2 WITH the Python tracer on (mistake): trace filled with 972k python events in
  1.5 s, xplane.pb written empty -> discarded. Its wall-clock timings (from the event log; that log was overwritten by
  run B, values recorded in the session): update1 736.8 s, update2 491.6 s (traced), trace stop 281 s, update3 118.6 s
  (untraced, debug on), update4 110.6 s (QWEN3VL_DEBUG_NONFINITE=0), weight sync 17 s + drain 4.5 s; rollout 389.5 s
  (6 chunks x ~57 s decode + host work; old v3 attempt 517 s).
- Run B (01:16-01:46 UTC): python tracer off, host_tracer_level=2, 30 s window at the start of warm update 3.
  Event log: prof-train-events-1.log (update1 735 s, update2 460 s UNTRACED, update3 120.5 s incl. trace).
  Trace: update3/*.trace.json.gz (trace-viewer JSON; capped near 1M events -> only ~8.8 s of TPU:0) and
  update3/*.xplane.pb (full 30 s, 850 MB).
- Outputs: analysis-update3.txt (analyze_train.py: TPU:0 module busy/idle + per-program time, from the JSON),
  hlo_part.clean.txt (hlo_part.py: xprof hlo_stats per program, from the xplane), host_thread_update3.txt
  (main-thread host events + TPU:0 module timeline). hlo_stats_update3.json = raw table.

## Claims made to the user (please verify or refute each)
C1. Warm update ~111-120 s for 96 micro-steps => ~1.2 s/micro; the grad program itself is ~0.78 s device time
    (program 9570545280227034864 total 135.3 s over x176 occurrences in hlo_stats; TPU:0 module durations ~785 ms).
C2. Between micro-steps ~0.4 s is lost: after each grad step, runner.py does `logical_loss + micro_loss * loss_scale`
    and tracking.merge_objective_aux (~20 aux keys) eagerly; each +/x is a separate multi-host SPMD program
    (jit_multiply / jit_add); the host main thread spent 7.4 of 8.1 s blocked inside PjitFunction(multiply/add) ->
    PjRtCApiLoadedExecutable::Execute; on TPU:0 some jit_multiply modules last ~1.3 s with no XLA ops inside, which
    we interpret as waiting for all hosts to launch (cross-host launch synchronization), i.e. the TPU idles.
    Proposed fix: one jitted function that does the loss accumulation + aux merge (or fold it into the grad-step
    program), so 1-2 launches per micro instead of ~40. Claimed saving ~0.4 s/micro (~30% of training time,
    ~2.5 min per batch: batch ~14.5 -> ~12 min). Same arithmetic.
C3. Within the grad program: convolution fusion (matmuls) 36%, all-reduce 32%, loop fusion 10%, all-gather 6%,
    custom fusion 5%, custom-call 4%, all-reduce-scatter fusion 4%. The all-reduces are tuples of bf16
    weight-gradient-shaped tensors (e.g. bf16[4096,3072], [4096,8,128]) with replica_groups [4,8]<=[8,4]T(1,0),
    plus embedding-grad bf16[151936,1024] and lm_head bf16[4096,37984]; claimed: full weight gradients are
    ALL-REDUCED over the 8-way fsdp groups every micro-step (~250 ms/micro) where a reduce-scatter (and/or once per
    update) would suffice; fixes: 2 answers per micro-step (halves the number of reductions; memory must be checked;
    static use 32.9/95.7 GiB) or make XLA emit reduce-scatter. Estimated further 15-20%.
C4. Compilation costs ~16 min at every process start (update1 ~735 s, update2 ~460 s vs ~115 s warm); the
    persistent compilation cache is unusable on JAX 0.9.2 multi-process.
C5. DEBUG_NONFINITE per-micro sync costs ~7% (update3 118.6 s vs update4 110.6 s; different data, so approximate).
C6. Time budget at 03:13 UTC with TPU until 06:59: restart as-is ~14 batches/~56 updates; fix first (~30 min)
    then ~12 min/batch -> about the same tonight, faster afterwards.

## Earlier analyses from the same session (secondary; quick sanity check welcome)
- KV-cache write: shared_cond 12.96 vs per_row 19.95 ms/decode step (batch 64 x 4096), greedy identical 128/128
  (analysis/kv-bench/). Run A/B rollout chunk 56.9 s vs 85.5 s before confirms it in the trainer.
- Causal mask index vs legacy temporal-position mask: vs HF fp32 KL 0.12 -> ~0 (fp32 vision) (analysis/mask-test/).
- Merger GELU exact vs tanh: merger fwd 3.58 vs 3.37 ms at 16384 tokens (analysis/gelu-bench/); claimed negligible.
- MaxText m3 qwen3_vl vs ours: math identical after the mask fix; MaxText's merger uses tanh GELU where HF uses
  exact (our merger: exact).

## What we want from you
For each of C1-C6: holds / wrong (with evidence: file:line, numbers) / unverifiable. Especially: (a) is the C2
mechanism right, and is there a more likely cause of the ~1.3 s jit_multiply modules (e.g. it is the first op that
consumes the grad-step output and simply waits for the still-running grad program on other cores/hosts, async
dispatch artefacts, DEBUG_NONFINITE np.asarray syncs)? Does the proposed fix actually remove the stall?
(b) is the C3 all-reduce interpretation right given compute_view (fp32 params -> bf16 cast) and the explicit
weight_sharding constraints in model.py projections (Einsum/CanonicalLinear .project with weight_sharding)?
(c) any bigger or cheaper speed-up we missed; (d) errors in the time-budget arithmetic. Read-only: do not modify
files or run anything on the TPU.

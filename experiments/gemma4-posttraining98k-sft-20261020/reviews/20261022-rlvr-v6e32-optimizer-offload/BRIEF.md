# Quick read-only review: Adam moments on host during accumulation (v6e layouts, pt98k RLVR, 2026-10-22)

READ-ONLY. No file changes, no services, no cloud/TPU access, no credential files. You may run the CPU tests below.

## Evidence (oom-evidence-worker0.txt; full log .../pt98k-sft309-rlvr-beta0-20261020/failures/b273233167df/worker-0.log)
Run A on a v6e-32 at 8192 tokens restored step 45 and finished its first rollout, then the first accumulation microstep
failed: "Error loading program 'jit_accumulate': Attempting to reserve 19.56G ... There are 16.51G free". Resident at
the update: actor fp32 3.2G + grad accumulator 3.2G + Adam moments 6.33G (after_adam_init - before_adam_init) + ~2G.
Recipe already: remat full, decoder_layer_input offload, micro 1 (minimum), TP2.

## Change (diffs here vs live; dev copy /tmp/claude-1006/-home-rebecca/3f362a17-3794-41e9-bcc1-f12f58ee829e/scratchpad/dev/A)
- gemma_split_train_step.py: when the layout sets offload_optimizer_for_accumulate, move_optimizer() moves the whole
  optimizer state (memory_kind_transfer.move_memory_kind, transfers only) to pinned_host before the first microstep of
  each update and back right before apply_updates (which already pins shardings with preserve_shardings).
- layouts.py: flag on v6e-32 and v6e-64 (changes their fingerprints).
- controller.py layouts_disabled: a run's own disable whose fingerprint no longer matches the layout is dropped (the
  changed layout is unvalidated and guarded again); fingerprint-less records are kept.
- tunix c4ec573d peft_trainer (on the workers): the optimizer is read only on update steps (_log_metrics learning rate,
  checkpoint_manager.save), after apply_updates; _buffer_metrics per microstep does not touch it. Optimizer is not
  offloaded by tunix's rl_offload_to_cpu (model only).

## Tests
- Real JAX/Flax/optax CPU: XLA_FLAGS=--xla_force_host_platform_device_count=4 FAST_INIT_RUN_DIR=<dev A>
  /tmp/claude-1006/-home-rebecca/3f362a17-3794-41e9-bcc1-f12f58ee829e/scratchpad/jaxcpu/bin/python -m pytest -q -p no:cacheprovider test_optimizer_offload.py
  (bit-identical training with/without offload; state really pinned_host between moves)
- Dev A (jobman venv): /home/rebecca/.venvs/jobman-v4/bin/python -m pytest -q test_controller_recovery.py

## Questions
1. Semantics: identical values/updates? Anything that reads or computes on the optimizer while it is on host (that
   would abort the process: XLA host-offloaded collectives on a single slice)?
2. Memory: does this free the 6.33G during jit_accumulate (no lingering references to the device copies)? Is
   apply_updates likely to fit afterwards on the v6e-32 (optimizer back + model + accumulator + temporaries)?
3. Restore/checkpoint interplay: restored optimizer at init, checkpoint save after update, preemption mid-update.
4. Controller rule for stale-fingerprint disables: any way it re-enables a layout that failed unchanged?
5. Anything blocking.

Answer: "Blocking issues: yes/no", numbered findings with file:line, severity, concrete failure scenario. Short.

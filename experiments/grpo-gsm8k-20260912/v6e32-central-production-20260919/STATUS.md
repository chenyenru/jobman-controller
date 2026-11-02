# Gemma base-start RLVR — us-central1 v6e-32

User authorized one central v6e-32 attempt on 2026-09-19. The previous six unsuccessful attempts and zero measured optimizer updates are retained. The registered controller automatically selects an existing READY, healthy v6e-32 in us-central1-b and verifies all eight hosts have idle devices before staging and launch. It does not provision capacity or interrupt active work. Current cloud inspection found only a PREEMPTED central v6e-32; work remains pending.

Effective batch remains 32 prompts ×8 responses; BF16 precision, sampling, rewards, token budgets and 233-update schedule are unchanged. Actor FSDP16/TP2, rollout EP16/TP2, microbatch2 and accumulation16 use the 32-chip topology. Split backward/optimizer JIT and complete intermediate disk caching are enabled. No full-size TPU memory-fit success has yet been observed.

The committed base checkpoint is already in `rebecca_central1` (bucket location US-CENTRAL1), metadata generation1789456000589790. Inputs and outputs remain in this region; no cross-region checkpoint copy is needed. Recovery bucket saves remain every update plus final. Public full-state HF publication retains the existing authorized repository and cadence through the central publisher.

Services: `gemma-rlvr-v6e32-central-20260919.service` and `gemma-rlvr-central-publication-20260919.service`. Previous Europe training/publication controllers were stopped. Jobman portable_task points to this controller; assignment is deferred until actual idle placement. Local disk caches do not survive TPU replacement. Resolved-configuration checks and Python compilation passed; production launch awaits capacity.

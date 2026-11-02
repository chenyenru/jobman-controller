"""Budget instrumentation hooks for the tunix GRPO loop (pinned tunix c4ec573d).

Install AFTER every production patch so these wrappers are outermost and time the
patched behaviour. Pure observation: arguments and return values pass through
unchanged; no array is transferred to the host (token counts come from the host-side
rollout output, padded shapes from array metadata).

Per optimizer step (detected from the actor optimizer's step counter after each
update_actor call) the step record contains:
  tokens: rollout_prompt (real prompt tokens, per generated sequence),
          rollout_prompt_unique (per distinct prompt string),
          rollout_completion (generated tokens), train_real, train_padded,
          scoring_real, scoring_padded, eval_* for evaluation-mode rollouts
  flops:  rollout_useful/padded  2N(prompt+completion)      (vLLM runs real tokens: padded == useful)
          scoring_useful/padded  2N per forward-only logprob pass (reference / old actor)
          train_useful/padded    6N per trained token x num_iterations
  phase_s: rollout, scoring, train (exclusive of checkpoint), weight_sync, checkpoint, other
"""

from __future__ import annotations

import functools

import numpy as np

from budget_metrics import StepBudget, forward_flops, safe, train_flops


def _mode_name(args, kwargs) -> str:
    mode = kwargs.get("mode", args[1] if len(args) > 2 else None)
    return str(getattr(mode, "value", mode) or "train").lower()


def _shape_tokens(*arrays) -> int:
    return int(sum(int(np.prod(a.shape)) for a in arrays if a is not None))


def install(rl_cluster, budget: StepBudget, *, num_iterations: int = 1, read_step=None,
            checkpoint_manager_cls=None):
    engine = rl_cluster.RLEngine
    n = budget.n_active
    last = {}

    def optimizer_step(self) -> int:
        # Host-side counter of applied optimizer updates (tunix PeftTrainer._train_steps): no device
        # read, so it is safe before the first update and while the optimizer is offloaded.
        if read_step is not None:
            return int(read_step(self))
        return int(self.actor_trainer.train_steps)

    def device_step(self):
        # Cross-check only, read after the update exactly as the production progress wrapper does.
        try:
            import jax  # noqa: PLC0415
            with jax.transfer_guard("allow"):
                return int(self.actor_trainer.optimizer.step[...])
        except Exception:
            return None

    generate = engine.generate

    @functools.wraps(generate)
    def generate_measured(self, *args, **kwargs):
        prompts = kwargs.get("prompts", args[0] if args else None)
        mode = _mode_name((self,) + args, kwargs)
        with budget.phase("rollout"):
            output = generate(self, *args, **kwargs)
        safe(record_rollout, self, prompts, mode, output)
        return output

    def record_rollout(self, prompts, mode, output):
        pad = self.rollout.pad_id()
        prompt_tokens = np.asarray(output.left_padded_prompt_tokens)
        per_prompt = (prompt_tokens != pad).sum(axis=-1)
        prompt_real = int(per_prompt.sum())
        completion = int(sum(len(t) for t in output.tokens))
        unique = {}
        for text, count in zip(prompts or [], per_prompt.tolist()):
            unique.setdefault(text if isinstance(text, str) else repr(text), count)
        prefix = "eval_" if mode == "eval" else ""
        budget.add_tokens(**{f"{prefix}rollout_prompt": prompt_real,
                             f"{prefix}rollout_prompt_unique": int(sum(unique.values())),
                             f"{prefix}rollout_completion": completion})
        budget.count(**{f"{prefix}rollout_sequences": len(output.tokens), f"{prefix}rollout_calls": 1})
        useful = forward_flops(n, prompt_real + completion)
        budget.add_flops(**{f"{prefix}rollout_useful": useful, f"{prefix}rollout_padded": useful})
        if mode != "eval":
            # Trained by the next update_actor call(s); scoring passes follow this rollout.
            last["real"] = prompt_real + completion
            last["pending_real"] = last.get("pending_real", 0) + prompt_real + completion
            last["pending_sequences"] = last.get("pending_sequences", 0) + len(output.tokens)

    engine.generate = generate_measured

    def scoring(name):
        original = getattr(engine, name, None)
        if original is None:
            return

        @functools.wraps(original)
        def scored(self, *args, **kwargs):
            prompt = kwargs.get("prompt_tokens", args[0] if args else None)
            completion = kwargs.get("completion_tokens", args[1] if len(args) > 1 else None)
            with budget.phase("scoring"):
                result = original(self, *args, **kwargs)
            safe(record_scoring, prompt, completion)
            return result

        def record_scoring(prompt, completion):
            padded = _shape_tokens(prompt, completion)
            real = last.get("real", padded)
            budget.add_tokens(scoring_real=real, scoring_padded=padded)
            budget.add_flops(scoring_useful=forward_flops(n, real), scoring_padded=forward_flops(n, padded))
            budget.count(**{f"scoring_passes_{name.removeprefix('get_').removesuffix('_per_token_logps')}": 1})
            last["padded_len"] = padded // max(1, int(prompt.shape[0])) if prompt is not None else None

        setattr(engine, name, scored)

    # get_old_per_token_logps delegates to the actor pass in some versions; time only the outer call.
    for name in ("get_ref_per_token_logps", "get_actor_per_token_logps"):
        scoring(name)

    update = engine.update_actor

    @functools.wraps(update)
    def update_measured(self, *args, **kwargs):
        before = safe(optimizer_step, self)
        with budget.phase("train"):
            result = update(self, *args, **kwargs)
        safe(record_update, self, before)
        return result

    def record_update(self, before):
        sequences = last.pop("pending_sequences", 0)
        real = last.pop("pending_real", 0)
        padded = sequences * (last.get("padded_len") or 0)
        budget.add_tokens(train_real=real * num_iterations, train_padded=padded * num_iterations)
        budget.add_flops(train_useful=train_flops(n, real * num_iterations),
                         train_padded=train_flops(n, padded * num_iterations))
        budget.count(train_calls=1)
        after = optimizer_step(self)
        if before is not None and after > before:
            budget.end_step(after, extra={"device_optimizer_step": None if read_step else device_step(self)})

    engine.update_actor = update_measured

    sync = engine.sync_weights

    @functools.wraps(sync)
    def sync_measured(self, *args, **kwargs):
        with budget.phase("weight_sync"):
            return sync(self, *args, **kwargs)

    engine.sync_weights = sync_measured

    if checkpoint_manager_cls is None:
        from tunix.sft import checkpoint_manager  # noqa: PLC0415
        checkpoint_manager_cls = checkpoint_manager.CheckpointManager
    save = checkpoint_manager_cls.save

    @functools.wraps(save)
    def save_measured(self, *args, **kwargs):
        with budget.phase("checkpoint"):
            return save(self, *args, **kwargs)

    checkpoint_manager_cls.save = save_measured
    return budget

"""Run-specific runtime guards of the PostTraining9.8k RLVR entry (pure Python; CPU tests in tests/test_runtime.py).

DataOrderGuard (review 2026-10-21, Codex should-fix #1): every RL step must train exactly the 32 rows of its SFT update,
each with exactly `generations` samples: no foreign row, no duplicated or missing prompt group.

sync_restored_policy: copies the restored actor into the rollout once, before the first rollout, without counting a
step. In this configuration it is redundant protection: with rl_offload_to_cpu, tunix c4ec573d's RLCluster init offloads
the actor after the trainer restore and _update_models_sharing_weights pushes the restored weights to the rollout, which
shares the actor's backbone (traced by Fable and Codex, 2026-10-21; r1's first rollouts after its restores at steps 100,
175 and 195 were trained-policy rollouts: reward 0.87-0.93, format ~1.0 vs 0.61 / 0.086 at base step 1). It protects a
layout that runs without that offload/sharing path (train_rl's own startup sync is gated on num_test_batches > 0, and
generate's sync is skipped for vLLM). The restore record notes whether the tunix path was active.

Guard failures are persisted through `on_fail` before raising, so the controller blocks on an attempt-tagged sidecar even
when log collection fails (Codex re-review #5).
"""
import collections
import json
import time


class DataOrderError(RuntimeError):
  """Raised as 'DATA_ORDER_GUARD: ...'; the controller treats it as a blocker, never as a retryable failure."""


class DataOrderGuard:
  def __init__(self, blocks, generations, on_fail=None):
    self.blocks = [sorted(b) for b in blocks]
    self.generations = int(generations)
    self.counts = {}
    self.verified = set()
    self.on_fail = on_fail   # persists the failure (audit file) so the controller sees it without parsing logs

  def _fail(self, message):
    message = 'DATA_ORDER_GUARD: ' + message
    if self.on_fail is not None:
      self.on_fail(message)
    raise DataOrderError(message)

  def observe(self, expected_step, rl_steps, row_indices):
    """One reward call. expected_step = completed optimizer steps + 1. Returns True once the step is complete."""
    steps = {int(x) for x in rl_steps}
    if steps != {expected_step}:
      self._fail(f'batch holds RL steps {sorted(steps)}, optimizer is at step {expected_step}')
    if not 1 <= expected_step <= len(self.blocks):
      self._fail(f'RL step {expected_step} outside the {len(self.blocks)}-step sequence')
    # A new step may begin only after the previous one completed (the restored step's predecessor is not seen).
    previous = expected_step - 1
    if previous in self.counts and previous not in self.verified:
      self._fail(f'step {previous} ended incomplete: {self._summary(previous)}')
    block = set(self.blocks[expected_step - 1])
    counts = self.counts.setdefault(expected_step, collections.Counter())
    for r in row_indices:
      r = int(r)
      if r not in block:
        self._fail(f'step {expected_step} holds row {r}, outside its SFT update')
      counts[r] += 1
      if counts[r] > self.generations:
        self._fail(f'step {expected_step} row {r} appears more than {self.generations} times (duplicated prompt group)')
    if sum(counts.values()) == self.generations * len(block):
      if set(counts) != block or any(v != self.generations for v in counts.values()):
        self._fail(f'step {expected_step} complete in size but not {self.generations} x each row: {self._summary(expected_step)}')
      self.verified.add(expected_step)
      for k in [k for k in self.counts if k < expected_step]:
        del self.counts[k]
      return True
    return False

  def assert_advanced(self, before, after):
    """Around one update: every step the optimizer completed (before < s <= after) must have an exactly verified batch,
    including a step whose batch was never observed at all (Codex re-review #6). Accumulation-only calls (after == before)
    check nothing."""
    for step in range(int(before) + 1, int(after) + 1):
      if step not in self.verified:
        self._fail(f'optimizer completed step {step} without its exact batch: {self._summary(step)}')

  def _summary(self, step):
    c = self.counts.get(step, collections.Counter())
    return dict(samples=sum(c.values()), rows=len(c), expected_rows=len(self.blocks[step - 1]),
                bad_counts={r: v for r, v in c.items() if v != self.generations})


def sync_restored_policy(engine, actor_state, update_params, optimizer_step, run_id, write, fingerprint=None, extra=None,
                         total_steps=None, on_fail=None):
  """Copy the restored actor into the rollout once, before the first rollout, without counting a step.

  engine: the tunix RLEngine; actor_state(): the actor's nnx.Param state; update_params(state): the rollout's
  update_params (the same call tunix's sync_weights makes); optimizer_step: the restored optimizer step; write(record):
  persists the restore record. Returns the record. A fresh start (step 0) needs no sync: the rollout already holds the
  start weights the actor was loaded from.
  """
  restored_global = int(engine.actor_trainer.restored_global_step())
  terminal = total_steps is not None and int(optimizer_step) >= int(total_steps)
  if restored_global != int(optimizer_step) and not terminal:
    # tunix sets global_steps from the checkpoint metadata and the data fast-forward from the optimizer step; periodic saves
    # make them equal (metadata global_step = train steps). A mismatch would misplace the data (Fable re-review S3). The
    # forced final save carries no metadata (restored_global_step 0), but nothing trains after it (Codex re-review #1).
    message = f'RESTORE_GUARD: restored global_step {restored_global} != optimizer step {optimizer_step}'
    if on_fail is not None:
      on_fail(message)
    raise RuntimeError(message)
  record = dict(run_id=run_id, optimizer_step=int(optimizer_step), restored_global_step=restored_global, terminal=terminal,
                restored_microbatches=int(engine.actor_trainer.iter_steps), global_steps_before=int(engine.global_steps),
                rollout_synced=False, at=time.time(), **(extra or {}))
  if optimizer_step > 0:
    before = engine.global_steps
    started = time.time()
    update_params(actor_state())
    if engine.global_steps != before:
      raise RuntimeError('restored-policy sync changed global_steps')
    record.update(rollout_synced=True, sync_seconds=round(time.time() - started, 1))
  if fingerprint is not None:
    try:
      record['actor_fingerprint'] = fingerprint()
    except Exception as exc:  # pylint: disable=broad-except  # evidence only: never fail the restore over it
      record.update(actor_fingerprint=None, fingerprint_error=str(exc)[:300])
  record['global_steps_after'] = int(engine.global_steps)
  write(record)
  print('GRPO_RESTORE ' + json.dumps(record), flush=True)
  return record

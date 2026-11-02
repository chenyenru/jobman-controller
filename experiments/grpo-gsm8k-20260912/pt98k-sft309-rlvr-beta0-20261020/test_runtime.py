"""CPU tests of the run's runtime guards and reward handling (pytest from the run directory; review fixes 2026-10-21)."""
import json
from pathlib import Path

import pytest

import pt98k_runtime as RT
import pt98k_reward as R

P = Path(__file__).parent
BLOCKS = json.loads((P / 'data/step-blocks.json').read_text())


def call(step, rows, generations=8):
  rows = [r for r in rows for _ in range(generations)]   # tunix repeats each prompt's fields per generation
  return [str(step)] * len(rows), [str(r) for r in rows]


def test_guard_accepts_exact_step_in_two_rollout_microbatches():
  g = RT.DataOrderGuard(BLOCKS, generations=8)
  first, second = BLOCKS[0][:16], BLOCKS[0][16:]
  assert g.observe(1, *call(1, first)) is False
  assert g.observe(1, *call(1, second)) is True
  g.assert_advanced(0, 1)
  assert g.observe(2, *call(2, BLOCKS[1][:16])) is False   # the next step may begin once the previous one completed


def test_guard_rejects_duplicated_prompt_group():
  g = RT.DataOrderGuard(BLOCKS, generations=8)
  half = BLOCKS[0][:16]
  g.observe(1, *call(1, half))
  with pytest.raises(RT.DataOrderError, match='DATA_ORDER_GUARD.*more than 8'):
    g.observe(1, *call(1, half))   # the same 16 prompts twice would pass a set-membership check


def test_guard_rejects_foreign_row_and_wrong_step():
  g = RT.DataOrderGuard(BLOCKS, generations=8)
  foreign = next(r for r in BLOCKS[1] if r not in BLOCKS[0])
  with pytest.raises(RT.DataOrderError, match='outside its SFT update'):
    g.observe(1, *call(1, [foreign]))
  with pytest.raises(RT.DataOrderError, match='optimizer is at step 1'):
    RT.DataOrderGuard(BLOCKS, 8).observe(1, *call(2, BLOCKS[1][:16]))


def test_guard_rejects_incomplete_step():
  g = RT.DataOrderGuard(BLOCKS, generations=8)
  g.observe(1, *call(1, BLOCKS[0][:16]))
  g.assert_advanced(0, 0)   # an accumulation-only update checks nothing
  with pytest.raises(RT.DataOrderError, match='without its exact batch'):
    g.assert_advanced(0, 1)
  with pytest.raises(RT.DataOrderError, match='ended incomplete'):
    g.observe(2, *call(2, BLOCKS[1][:16]))
  short = RT.DataOrderGuard(BLOCKS, generations=8)
  rl, rows = call(1, BLOCKS[0])
  with pytest.raises(RT.DataOrderError, match='more than 8'):
    short.observe(1, rl + ['1'], rows + [rows[0]])   # one extra sample of a row


def test_guard_after_restore_starts_mid_sequence():
  g = RT.DataOrderGuard(BLOCKS, generations=8)
  assert g.observe(46, *call(46, BLOCKS[45])) is True   # a restore from checkpoint 45 first sees step 46


class FakeTrainer:
  def __init__(self, restored, iters):
    self._restored, self.iter_steps = restored, iters

  def restored_global_step(self):
    return self._restored


class FakeEngine:
  def __init__(self, restored=45, iters=360):
    self.actor_trainer = FakeTrainer(restored, iters)
    self.global_steps = restored


def test_restore_sync_copies_restored_actor_without_counting_a_step():
  engine, calls, written = FakeEngine(), [], []
  rec = RT.sync_restored_policy(engine, lambda: 'restored-actor-state', calls.append, 45, 'r' * 32, written.append,
                                fingerprint=lambda: [1.0])
  assert calls == ['restored-actor-state'] and engine.global_steps == 45
  assert rec['rollout_synced'] and rec['optimizer_step'] == 45 and rec['restored_microbatches'] == 360
  assert written == [rec] and rec['actor_fingerprint'] == [1.0]


def test_restore_sync_skips_fresh_start_and_rejects_step_counting():
  engine, calls = FakeEngine(restored=0, iters=0), []
  rec = RT.sync_restored_policy(engine, lambda: 's', calls.append, 0, 'r', lambda r: None)
  assert calls == [] and rec['rollout_synced'] is False
  engine = FakeEngine()

  def counting(state):
    engine.global_steps += 1   # tunix's sync_weights would count a step
  with pytest.raises(RuntimeError, match='global_steps'):
    RT.sync_restored_policy(engine, lambda: 's', counting, 45, 'r', lambda r: None)


def kwargs(n, gold='5'):
  return dict(reference_answer=[gold] * n, canonical_answer=[gold] * n, question=['What is 2+3?'] * n)


def test_reward_values_and_stats(capsys):
  comps = ['<think>\nx\n</think>\n\\boxed{5}<turn|>', '<think>\nx\n</think>\n\\boxed{6}<|turn>', '<turn|>']
  assert R.pt98k_correctness(['p'] * 3, comps, None, **kwargs(3)) == [1.0, 0.0, 0.0]
  assert R.pt98k_format(['p'] * 3, comps, None, **kwargs(3)) == [0.1, 0.1, 0.0]
  stats = json.loads(capsys.readouterr().out.split('GRPO_REWARD_STATS ', 1)[1].splitlines()[0])
  assert stats == dict(n=3, correct=1, parse_failures=1, grader_errors=0, ended_at_turn_open=1, format_ok=2, has_think_close=2)


def test_reward_grader_integrity_failure_is_loud(monkeypatch):
  monkeypatch.setattr(R, '_ANSWERS', None)
  monkeypatch.setattr(R, 'ANSWERS_SHA256', '0' * 64)
  with pytest.raises(RuntimeError, match='differs from the eval primary grader'):
    R.pt98k_correctness(['p'], ['<think>x</think>\\boxed{5}'], None, **kwargs(1))


def test_reward_counts_per_answer_grader_errors(monkeypatch, capsys):
  def broken(*a, **k):
    raise ValueError('pathological expression')
  monkeypatch.setattr(R, 'grade', broken)
  assert R.pt98k_correctness(['p'] * 2, ['a', 'b'], None, **kwargs(2)) == [0.0, 0.0]
  assert '"grader_errors": 2' in capsys.readouterr().out


def test_guard_failure_is_persisted_before_raising():
  seen = []
  g = RT.DataOrderGuard(BLOCKS, generations=8, on_fail=seen.append)
  with pytest.raises(RT.DataOrderError):
    g.observe(1, *call(2, BLOCKS[1][:1]))
  assert seen and seen[0].startswith('DATA_ORDER_GUARD: ')


def test_restore_guard_on_global_step_mismatch():
  engine = FakeEngine(restored=0)   # checkpoint metadata missing: global_steps would restart at 0
  with pytest.raises(RuntimeError, match='RESTORE_GUARD'):
    RT.sync_restored_policy(engine, lambda: 's', lambda s: None, 45, 'r', lambda r: None)


def test_fingerprint_failure_does_not_fail_the_restore():
  rec = RT.sync_restored_policy(FakeEngine(), lambda: 's', lambda s: None, 45, 'r', lambda r: None,
                                fingerprint=lambda: 1 / 0)
  assert rec['rollout_synced'] and rec['actor_fingerprint'] is None and 'division' in rec['fingerprint_error']


def test_unseen_step_cannot_be_completed():
  g = RT.DataOrderGuard(BLOCKS, generations=8)
  with pytest.raises(RT.DataOrderError, match='step 46 without its exact batch'):
    g.assert_advanced(45, 46)   # a restore from 45 whose first update never passed the reward hook


def test_terminal_restore_tolerates_missing_final_metadata():
  rec = RT.sync_restored_policy(FakeEngine(restored=0), lambda: 's', lambda s: None, 309, 'r', lambda r: None, total_steps=309)
  assert rec['terminal'] and rec['restored_global_step'] == 0
  seen = []
  with pytest.raises(RuntimeError, match='RESTORE_GUARD'):
    RT.sync_restored_policy(FakeEngine(restored=0), lambda: 's', lambda s: None, 45, 'r', lambda r: None, total_steps=309,
                            on_fail=seen.append)
  assert seen and seen[0].startswith('RESTORE_GUARD')


def test_base_style_completions_grade_like_the_eval(capsys):
  """Run C starts from the base: no <think>, prose answers, often a fake next turn that stop 105 cuts. Without </think>
  the whole completion is scored (eval scored-text rule); correctness can still be earned, the format reward cannot."""
  comps = ['The equation simplifies to x = 5. The answer is 5.<|turn>', 'Let me think.\n\\boxed{5}<|turn>',
           '$A+B = -3$<|turn>', 'The answer is 4.<turn|>']
  assert R.pt98k_correctness(['p'] * 4, comps, None, **kwargs(4)) == [1.0, 1.0, 0.0, 0.0]
  assert R.pt98k_format(['p'] * 4, comps, None, **kwargs(4)) == [0.0] * 4
  stats = json.loads(capsys.readouterr().out.split('GRPO_REWARD_STATS ', 1)[1].splitlines()[0])
  assert stats['ended_at_turn_open'] == 3 and stats['format_ok'] == 0 and stats['has_think_close'] == 0

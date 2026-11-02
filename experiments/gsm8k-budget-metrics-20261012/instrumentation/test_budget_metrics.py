import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import budget_metrics  # noqa: E402
import gemma_grpo_budget  # noqa: E402

CONFIG = Path("/home/rebecca/gemma4-26b-gsm8k-distilled-sft-20260912/model-assets/config.json")


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_gemma4_active_params_match_published_sizes():
    p = budget_metrics.active_params_from_hf_config(json.loads(CONFIG.read_text()))
    assert 3.7e9 < p["n_active_flops"] < 3.9e9          # "4B active" (3.8B incl. LM head)
    assert 25.0e9 < p["total_text_params"] < 25.5e9     # 25.2B text params


def test_nested_phase_is_exclusive_and_other_is_remainder(tmp_path):
    clock = Clock()
    b = budget_metrics.StepBudget(run_id="r", arm="rl", accelerator="v5p-64", chips=32, n_active=1.0,
                                  output_dir=tmp_path, total_steps=2, clock=clock, wandb_module=types.SimpleNamespace(run=None))
    with b.phase("train"):
        clock.t += 10
        with b.phase("checkpoint"):
            clock.t += 4
        clock.t += 1
    clock.t += 5
    r = b.end_step(1)
    assert r["phase_s"]["train"] == 11 and r["phase_s"]["checkpoint"] == 4 and r["phase_s"]["other"] == 5
    assert r["wall_s"] == 20 and r["chip_s"] == 640
    assert json.loads((tmp_path / "budget-metrics.jsonl").read_text())["optimizer_step"] == 1


def test_cumulative_survives_restart(tmp_path):
    clock = Clock()
    kw = dict(run_id="r", arm="sft", accelerator="v6e-8", chips=8, n_active=2.0, output_dir=tmp_path,
              total_steps=3, clock=clock, wandb_module=types.SimpleNamespace(run=None))
    b = budget_metrics.StepBudget(**kw)
    b.add_tokens(output=5)
    clock.t += 1
    b.end_step(1)
    b2 = budget_metrics.StepBudget(**kw)
    b2.start_attempt()
    b2.add_tokens(output=7)
    clock.t += 2
    r = b2.end_step(2)
    assert r["cumulative"]["tokens"]["output"] == 12 and r["cumulative"]["steps"] == 2
    assert r["cumulative"]["attempts"] == 1 and r["cumulative"]["chip_s"] == 24


class FakeWandb:
    def __init__(self):
        self.run = types.SimpleNamespace(summary={})
        self.logged, self.defined = [], []

    def define_metric(self, name, step_metric=None):
        self.defined.append((name, step_metric))

    def log(self, data, commit=None):
        self.logged.append((data, commit))


def test_wandb_uses_own_axis_and_never_commits(tmp_path):
    w = FakeWandb()
    b = budget_metrics.StepBudget(run_id="r", arm="rl", accelerator="v5p-64", chips=32, n_active=1.0,
                                  output_dir=tmp_path, total_steps=1, clock=Clock(), wandb_module=w)
    b.end_step(1)
    assert ("budget/*", "budget/optimizer_step") in w.defined
    assert all(commit is False for _, commit in w.logged)
    assert w.run.summary["budget/cum/chip_hours"] == 0.0


def test_fold_into_status_keeps_latest_record(tmp_path):
    b = budget_metrics.StepBudget(run_id="r", arm="rl", accelerator="v5p-64", chips=32, n_active=1.0,
                                  output_dir=tmp_path, total_steps=1, clock=Clock(), wandb_module=types.SimpleNamespace(run=None))
    record = b.end_step(7)
    state = {}
    assert budget_metrics.fold_into_status(state, "noise BUDGET_METRICS " + json.dumps(record))
    assert state["budget"]["optimizer_step"] == 7 and state["budget"]["chips"] == 32
    assert not budget_metrics.fold_into_status(state, "Train step 3")


# ---- tunix GRPO hooks against a fake engine --------------------------------------------
class Out:
    def __init__(self, prompts, lens, pad=0, prompt_len=6):
        rows = []
        for i, _ in enumerate(prompts):
            real = 3 + (i % 2)
            rows.append([pad] * (prompt_len - real) + [9] * real)
        self.left_padded_prompt_tokens = np.array(rows)
        self.tokens = [[5] * L for L in lens]
        self.text = ["x"] * len(lens)


def make_cluster(clock):
    class Opt:
        step = 0

    class CM:
        def save(self, step):
            clock.t += 2
            return "saved"

    class Engine:
        def __init__(self):
            self.rollout = types.SimpleNamespace(pad_id=lambda: 0)
            self.actor_trainer = types.SimpleNamespace(optimizer=Opt(), checkpoint_manager=CM())
            self.calls = 0

        def generate(self, prompts, mode="train", micro_batch_size=None):
            clock.t += 30
            return Out(prompts, [10 + i for i in range(len(prompts))])

        def get_ref_per_token_logps(self, prompt_tokens, completion_tokens, pad_id, eos_id, micro_batch_size=None):
            clock.t += 3
            return "ref"

        def get_actor_per_token_logps(self, prompt_tokens, completion_tokens, pad_id, eos_id, micro_batch_size=None):
            clock.t += 3
            return "old"

        def update_actor(self, train_ds, eval_ds, skip_jit=False):
            clock.t += 7
            self.calls += 1
            if self.calls % 2 == 0:  # two microbatches per optimizer step
                self.actor_trainer.optimizer.step += 1
                self.actor_trainer.checkpoint_manager.save(self.actor_trainer.optimizer.step)
            return "updated"

        def sync_weights(self):
            clock.t += 1

    return types.SimpleNamespace(RLEngine=Engine), CM


def test_grpo_hooks_account_one_step(tmp_path):
    clock = Clock()
    cluster, cm = make_cluster(clock)
    b = budget_metrics.StepBudget(run_id="r", arm="rl", accelerator="v5p-64", chips=32, n_active=10.0,
                                  output_dir=tmp_path, total_steps=5, clock=clock, wandb_module=types.SimpleNamespace(run=None))
    gemma_grpo_budget.install(cluster, b, read_step=lambda e: e.actor_trainer.optimizer.step, checkpoint_manager_cls=cm)
    e = cluster.RLEngine()
    for _ in range(2):  # two microbatches of 2 prompts x 2 generations
        prompts = ["a", "a", "b", "b"]
        out = e.generate(prompts, mode="train")
        assert isinstance(out, Out)
        pt = np.zeros((4, 6)); ct = np.zeros((4, 20))
        assert e.get_ref_per_token_logps(pt, ct, 0, 1) == "ref"
        e.get_actor_per_token_logps(prompt_tokens=pt, completion_tokens=ct, pad_id=0, eos_id=1)
        assert e.update_actor(None, None) == "updated"
    e.sync_weights()
    rows = [json.loads(l) for l in (tmp_path / "budget-metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 1
    r = rows[0]
    assert r["optimizer_step"] == 1
    # per microbatch: prompts real 3,4,3,4 = 14; completions 10..13 = 46
    t = r["tokens"]
    assert t["rollout_prompt"] == 28 and t["rollout_completion"] == 92
    assert t["rollout_prompt_unique"] == 2 * (3 + 3)  # 'a' -> 3 (first), 'b' -> 3 (first)
    assert t["train_real"] == 120 and t["train_padded"] == 2 * 4 * 26
    assert t["scoring_real"] == 2 * 2 * 60 and t["scoring_padded"] == 2 * 2 * 104
    f = r["flops"]
    assert f["train_useful"] == 6 * 10 * 120 and f["rollout_useful"] == 2 * 10 * 120
    assert f["scoring_padded"] == 2 * 10 * 416
    p = r["phase_s"]
    assert p["rollout"] == 60 and p["scoring"] == 12 and p["checkpoint"] == 2 and p["train"] == 14
    assert r["counts"]["scoring_passes_ref"] == 2 and r["counts"]["scoring_passes_actor"] == 2
    # sync after the step boundary belongs to the next step
    assert p["other"] == pytest.approx(r["wall_s"] - 88)


def test_eval_rollouts_are_kept_separate(tmp_path):
    clock = Clock()
    cluster, cm = make_cluster(clock)
    b = budget_metrics.StepBudget(run_id="r", arm="rl", accelerator="v5p-64", chips=32, n_active=1.0,
                                  output_dir=tmp_path, total_steps=5, clock=clock, wandb_module=types.SimpleNamespace(run=None))
    gemma_grpo_budget.install(cluster, b, read_step=lambda e: e.actor_trainer.optimizer.step, checkpoint_manager_cls=cm)
    e = cluster.RLEngine()
    e.generate(["q"], mode=types.SimpleNamespace(value="eval"))
    assert "eval_rollout_completion" in b.tokens and "rollout_completion" not in b.tokens


# ---- MaxText SFT hooks against a fake PeftTrainer -------------------------------------
import maxtext_sft_budget  # noqa: E402


def make_trainer(clock, accumulation=2, steps=2):
    class CM:
        def save(self, step):
            clock.t += 5

    class Trainer:
        def __init__(self):
            self._train_steps, self._iter_steps = 0, 0
            self.checkpoint_manager = CM()

        def _prepare_inputs(self, example):
            return example

        def jit_train_and_eval_step(self, skip_jit=False):
            def train_step(model, opt, example):
                clock.t += 4
                return "loss"
            return train_step, None

        def train(self, data):
            train_step, _ = self.jit_train_and_eval_step()
            for example in data:
                example = self._prepare_inputs(example)
                assert train_step(None, None, example) == "loss"
                self._iter_steps += 1
                if self._iter_steps % accumulation == 0:
                    self._train_steps += 1
                    self.checkpoint_manager.save(self._train_steps)
                clock.t += 1  # data loading

    return Trainer, CM


def sft_batch():
    # 2 rows x 8 positions; row0: 6 real (2 prompt, 4 target); row1: 4 real (1 prompt, 3 target)
    seg = np.array([[1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 0, 0, 0, 0]])
    tseg = np.array([[0, 0, 1, 1, 1, 1, 0, 0], [0, 1, 1, 1, 0, 0, 0, 0]])
    return {"inputs": np.ones((2, 8), int), "inputs_segmentation": seg, "targets_segmentation": tseg}


def test_sft_hooks_account_tokens_and_steps(tmp_path):
    clock = Clock()
    trainer_cls, cm = make_trainer(clock)
    b = budget_metrics.StepBudget(run_id="s", arm="sft", accelerator="v6e-8", chips=8, n_active=10.0,
                                  output_dir=tmp_path, total_steps=2, clock=clock, wandb_module=types.SimpleNamespace(run=None))
    maxtext_sft_budget.install(trainer_cls, b, checkpoint_manager_cls=cm)
    trainer_cls().train([sft_batch() for _ in range(4)])
    rows = [json.loads(l) for l in (tmp_path / "budget-metrics.jsonl").read_text().splitlines()]
    assert [r["optimizer_step"] for r in rows] == [1, 2]
    for r in rows:
        t = r["tokens"]
        assert t["input"] == 2 * 3 and t["output"] == 2 * 7 and t["train_real"] == 20 and t["train_padded"] == 32
        assert r["flops"]["train_useful"] == 6 * 10 * 20 and r["flops"]["train_padded"] == 6 * 10 * 32
        assert r["phase_s"]["train"] == 8 and r["phase_s"]["checkpoint"] == 5
        assert r["counts"]["microbatches"] == 2
    assert rows[1]["cumulative"]["tokens"]["output"] == 28
    assert sum(r["wall_s"] for r in rows) == clock.t - 1000.0


def test_accounting_errors_never_break_training(tmp_path, capsys):
    clock = Clock()
    cluster, cm = make_cluster(clock)
    b = budget_metrics.StepBudget(run_id="r", arm="rl", accelerator="v5p-64", chips=32, n_active=1.0,
                                  output_dir=tmp_path, total_steps=5, clock=clock, wandb_module=types.SimpleNamespace(run=None))
    gemma_grpo_budget.install(cluster, b, read_step=lambda e: 1 / 0, checkpoint_manager_cls=cm)
    e = cluster.RLEngine()
    e.rollout = types.SimpleNamespace(pad_id=lambda: 1 / 0)
    assert isinstance(e.generate(["a"]), Out)
    assert e.update_actor(None, None) == "updated"
    assert "BUDGET_METRICS_ERROR" in capsys.readouterr().out

    trainer_cls, cm2 = make_trainer(clock, accumulation=1)
    b2 = budget_metrics.StepBudget(run_id="s", arm="sft", accelerator="v6e-8", chips=8, n_active=1.0,
                                   output_dir=tmp_path / "sft", total_steps=2, clock=clock, wandb_module=types.SimpleNamespace(run=None))
    maxtext_sft_budget.install(trainer_cls, b2, checkpoint_manager_cls=cm2)
    trainer_cls().train([{"inputs": object()}, sft_batch()])  # first batch cannot be counted
    rows = [json.loads(l) for l in (tmp_path / "sft" / "budget-metrics.jsonl").read_text().splitlines()]
    assert [r["optimizer_step"] for r in rows] == [1, 2] and "input" not in rows[0]["tokens"]
    assert rows[1]["tokens"]["output"] == 7


def test_add_phase_counts_toward_wall_and_rejects_unknown(tmp_path):
    clock = Clock()
    b = budget_metrics.StepBudget(run_id="r", arm="rl", accelerator="v5p-64", chips=32, n_active=1.0,
                                  output_dir=tmp_path, total_steps=1, clock=clock, wandb_module=types.SimpleNamespace(run=None))
    b.add_phase("rollout", 30); b.add_phase("weight_sync", 5)
    clock.t += 40
    r = b.end_step(1)
    assert r["phase_s"]["rollout"] == 30 and r["phase_s"]["weight_sync"] == 5 and r["phase_s"]["other"] == 5
    with pytest.raises(ValueError):
        b.add_phase("bogus", 1)


def test_sft_hooks_close_one_record_per_optimizer_update(tmp_path):
    clock = Clock()
    trainer_cls, cm = make_trainer(clock, accumulation=1)  # trainer counts every microbatch as a step
    b = budget_metrics.StepBudget(run_id="s", arm="sft", accelerator="v5p-64", chips=32, n_active=1.0,
                                  output_dir=tmp_path, total_steps=2, clock=clock, wandb_module=types.SimpleNamespace(run=None))
    maxtext_sft_budget.install(trainer_cls, b, checkpoint_manager_cls=cm, microbatches_per_update=2)
    trainer_cls().train([sft_batch() for _ in range(4)])
    rows = [json.loads(l) for l in (tmp_path / "budget-metrics.jsonl").read_text().splitlines()]
    assert [r["optimizer_step"] for r in rows] == [1, 2] and all(r["counts"]["microbatches"] == 2 for r in rows)
    assert rows[1]["cumulative"]["tokens"]["output"] == 28

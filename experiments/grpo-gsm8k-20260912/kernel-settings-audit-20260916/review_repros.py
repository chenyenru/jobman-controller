"""Review counterexamples; assertions describe the required behavior.

Regression tests for the repaired review findings. No cloud calls or launches.
"""
import ast
import contextlib
import dataclasses
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
import types
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_new_payload_is_checked_after_previous_staging(tmp_path):
    import auto_gemma_v6e32_smoke as auto
    identity = dict(tpu_name="test-tpu", zone="us-central1-b", queue_name="test")
    node = dict(id="physical-id", createTime="created", networkEndpoints=[{}] * 8)
    state = dict(phase="STAGED", staged=True, run_id="test-run", resource_id="test:0",
                 identity=identity, cloud_node_id=node["id"], cloud_create_time=node["createTime"])
    state_path = tmp_path / "status.json"
    state_path.write_text(json.dumps(state))
    # A newly validated payload after a pre-dispatch transport failure.
    proof = {"files": [dict(source="new-code", destination="worker-code", sha256="new-digest")]}
    commands = []

    def remote(_node, _aliases, worker, script):
        commands.append(script)
        if script.startswith("set -eu"):
            return ""
        return json.dumps(dict(run_id="test-run", job_id=auto.JOB, worker=worker, state="RUNNING"))

    with contextlib.ExitStack() as stack:
        for name, value in (("STATE_DIR", tmp_path), ("STATE", state_path)):
            stack.enter_context(patch.object(auto, name, value))
        for name, value in (("payload", proof), ("owned", {"claim_token": "token"}),
                            ("describe", node), ("trust", ["alias"] * 8)):
            stack.enter_context(patch.object(auto, name, return_value=value))
        for name in ("Database", "configure", "ExternalRuns"):
            stack.enter_context(patch.object(auto, name))
        stack.enter_context(patch.object(auto.multi, "verify_central_idle", return_value={"observed_at": time.time()}))
        stack.enter_context(patch.object(auto, "remote", side_effect=remote))
        stack.enter_context(patch.object(auto.time, "sleep"))
        staging = stack.enter_context(patch.object(auto, "stage_worker"))
        auto.run_once()
        assert auto.read_state()["phase"] == "DISPATCHED"  # Actual affected path.
        assert staging.call_count == 8, "New payload was dispatched without worker hash verification"


@pytest.mark.parametrize("perform_sync", [True, False])
def test_post_update_probe_preserves_completed_global_step(monkeypatch, tmp_path, perform_sync):
    import jax
    import numpy as np
    from gemma_smoke_parity import BATCH, COMPLETION_LENGTH, install

    @dataclasses.dataclass
    class Config:
        return_logprobs: bool = False
        rollout_vllm_logprobs_mode: str = "processed_logprobs"

    class Rollout:
        def __init__(self, rollout_actor, tokenizer, mesh, rollout_config, maxtext_config,
                     cache_config_or_size=None):
            self._sampler = types.SimpleNamespace(config=types.SimpleNamespace(
                return_logprobs=False,
                _processed_engine_kwargs={"logprobs_mode": rollout_config.rollout_vllm_logprobs_mode}))
            self.updates = 0

        def update_params(self, *_args): self.updates += 1
        def pad_id(self): return 0
        def eos_id(self): return 1

    module = types.ModuleType("maxtext.integration.vllm")
    module.maxtext_vllm_rollout = types.SimpleNamespace(MaxTextVllmRollout=Rollout)
    monkeypatch.setitem(sys.modules, module.__name__, module)

    # Execute the actual r3 sync method, with only transfer/backend operations
    # stubbed. This retains its control flow and global-step side effect.
    src = ROOT / "east5-v6e32-validation/r3-failure/tunix_rl_cluster.py"
    method = next(n for n in ast.walk(ast.parse(src.read_text()))
                  if isinstance(n, ast.FunctionDef) and n.name == "sync_weights")
    ns = dict(contextlib=contextlib, gc=gc,
              jax=types.SimpleNamespace(devices=lambda: [object()], default_backend=lambda: "tpu"),
              nnx=types.SimpleNamespace(Param=object, state=lambda *_args: {}),
              sft_utils=types.SimpleNamespace(is_lora_enabled=lambda _model: False),
              rl_utils=types.SimpleNamespace(put_params_on_memory_kind=lambda state, _kind: state))
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(src), "exec"), ns)

    class Engine:
        sync_weights = ns["sync_weights"]

        def __init__(self):
            self.rollout = Rollout(None, None, None, Config(), None)
            self.actor_trainer = types.SimpleNamespace(model=object(),
                optimizer=types.SimpleNamespace(step=np.array(0)))
            self.global_steps = 0
            self.closed = False

        def generate(self, prompts, **kwargs):
            assert self.rollout._sampler.config.return_logprobs
            out = types.SimpleNamespace(tokens=[[7, 1]] * BATCH, logprobs=[[-1., -1.]] * BATCH,
                                        left_padded_prompt_tokens=np.zeros((BATCH, 256), np.int32))
            self.rollout.output = out
            return out

        def get_actor_per_token_logps(self, **kwargs):
            return jax.numpy.full((BATCH, COMPLETION_LENGTH), -1.)

        def close(self): self.closed = True

    install(types.SimpleNamespace(RLEngine=Engine), tmp_path)
    engine = Engine()
    engine.generate(["prompt"] * BATCH, micro_batch_size=BATCH)
    engine.actor_trainer.optimizer.step[...] = 1
    if not perform_sync:
        with pytest.raises(RuntimeError, match="No successful learner weight sync"):
            engine.close()
        assert engine.closed and not (tmp_path / "smoke-result.json").exists()
        return
    engine.sync_weights()  # RLLearner.train performs this before close().
    assert engine.global_steps == 1 and engine.rollout.updates == 1
    engine.close()
    assert engine.closed and (tmp_path / "smoke-result.json").is_file()
    assert engine.global_steps == 1 and engine.rollout.updates == 1, (
        engine.global_steps, engine.rollout.updates)


def test_tracked_wrapper_preserves_and_parses_final_fragment(tmp_path):
    payload = "optimizer_step=1 https://wandb.ai/test/project/runs/test-run"
    log = tmp_path / "worker.log"
    status = tmp_path / "status.json"
    cmd = [sys.executable, str(ROOT / "tracked_entry.py"), "--log", str(log), "--status", str(status),
           "--run-id", "test-run", "--job-id", "test-job", "--worker", "0", "--total-steps", "1",
           "--wandb-project", "project", "--wandb-run-name", "test", "--", sys.executable,
           "-c", "import sys; sys.stdout.write(" + repr(payload) + ")"]
    subprocess.run(cmd, check=True, timeout=30)
    observed = json.loads(status.read_text())
    assert observed["state"] == "SUCCEEDED"
    assert (log.read_text().count(payload), observed["optimizer_step"], observed["wandb"]["url"]) == (
        1, 1, "https://wandb.ai/test/project/runs/test-run")

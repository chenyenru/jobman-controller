import hashlib
import math
import functools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import optax


ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "recipe.json").read_text())
RECIPE_HASH = hashlib.sha256((ROOT / "recipe.json").read_bytes()).hexdigest()
DATA = json.loads((ROOT / "data/manifest.json").read_text())
assert DATA['rows_over_max_length'] == 0 and DATA['max_length'] == 6144
assert hashlib.sha256((ROOT/'data/train.jsonl').read_bytes()).hexdigest() == DATA['train_jsonl_sha256']
MODE = os.environ.get('COT_MODE', 'smoke')
if MODE != 'smoke':
  raise RuntimeError('Production is gated on exact-topology smoke and durable recovery validation')
EXPECTED_RESTORE = int(os.environ.get('COT_EXPECTED_RESTORE_STEP', '0'))
if EXPECTED_RESTORE != 2:
  raise RuntimeError('Smoke permits base start or the exact step-one restore test')
SMOKE_END_STEP = EXPECTED_RESTORE + 1

MAXTEXT_ROOT = Path(os.environ["MAXTEXT_ROOT"])
assert subprocess.check_output(
    ["git", "-C", str(MAXTEXT_ROOT), "rev-parse", "HEAD"], text=True
).strip() == CFG["maxtext_revision"]
sys.path.insert(0, str(MAXTEXT_ROOT / "src"))

from absl import app
import datasets
import jax
from maxtext.trainers.post_train.hooks import BaseTrainingHooks
from maxtext.trainers.post_train.sft import train_sft
from maxtext.trainers.post_train.hooks import BaseDataHooks
from tunix.sft.checkpoint_manager import CheckpointManager
from resume_guard import install_data_resume
from central_checkpoint import publish, validate_path, verify_restore
install_data_resume(BaseDataHooks, recipe_hash=json.loads((ROOT/'recovery-lineage.json').read_text())['source_recipe_sha256'], data_hash=DATA['train_jsonl_sha256'], accumulation=CFG['gradient_accumulation_steps'])
LINEAGE=json.loads((ROOT/'recovery-lineage.json').read_text())
assert LINEAGE['target_recipe_sha256']==RECIPE_HASH
SOURCE_RECIPE_HASH=LINEAGE['source_recipe_sha256']
from native_restore import install as install_native_restore
install_native_restore(CheckpointManager, EXPECTED_RESTORE)

def checkpoint_metadata(self):
  return dict(checkpoint_kind='full-model-and-optimizer', recipe_hash=RECIPE_HASH,
              data_hash=DATA['train_jsonl_sha256'], optimizer_steps=self.train_steps,
              consumed_microbatches=self.train_steps*CFG['gradient_accumulation_steps'])
train_sft.MaxTextPeftTrainer.custom_checkpoint_metadata = checkpoint_metadata



ACCUMULATION_STEPS = CFG["gradient_accumulation_steps"]
original_get_optimizer = train_sft.optimizers.get_optimizer


def accumulated_optimizer(mt_config, learning_rate_schedule, model=None):
  base = original_get_optimizer(mt_config, learning_rate_schedule, model)
  clipped = optax.chain(optax.clip_by_global_norm(CFG["gradient_clipping_threshold"]), base)
  # k=1 needs no gradient accumulator; preserve the identical optimizer update.
  if ACCUMULATION_STEPS == 1:
    return clipped
  return optax.MultiSteps(clipped, every_k_schedule=ACCUMULATION_STEPS, use_grad_mean=True)


train_sft.optimizers.get_optimizer = accumulated_optimizer
from tunix.sft import peft_trainer
from multisteps_accumulator import install as install_external_accumulator
install_external_accumulator(peft_trainer)

# Donate updated model buffers as well as optimizer state; NNX writes back new state.
def install_model_donation():
  import ast, inspect, textwrap
  original = peft_trainer.PeftTrainer.jit_train_and_eval_step
  tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
  if hashlib.sha256(textwrap.dedent(inspect.getsource(original)).strip().encode()).hexdigest() != '009283b13ef321b280eb92d685814b797b90cc9ad9ecb6bd2581f2b9061b03f1':
    raise RuntimeError('Unverified Tunix JIT method; refusing donation patch')
  matches = [kw for n in ast.walk(tree) if isinstance(n, ast.Call)
      for kw in n.keywords if kw.arg == 'donate_argnames']
  if len(matches) != 1 or ast.literal_eval(matches[0].value) != ('optimizer', 'grad_accumulator'):
    raise RuntimeError('Unexpected Tunix donation contract')
  matches[0].value = ast.Tuple(elts=[ast.Constant(v) for v in ('model','optimizer','grad_accumulator')],ctx=ast.Load())
  ast.fix_missing_locations(tree)
  namespace = dict(original.__globals__)
  exec(compile(tree, '<verified-sft-model-donation>', 'exec'), namespace)
  train_sft.MaxTextPeftTrainer.jit_train_and_eval_step = namespace[original.__name__]
install_model_donation()

original_create_train_step_fn = train_sft.MaxTextPeftTrainer.create_train_step_fn


def compatible_create_train_step_fn(self):
  original_accumulation = self.config.gradient_accumulation_steps
  # MaxText represents a single microbatch as None in Tunix TrainingConfig.
  assert self.config.get_with_default('gradient_accumulation_steps', 1) == ACCUMULATION_STEPS
  self.config.gradient_accumulation_steps = 1
  try:
    return original_create_train_step_fn(self)
  finally:
    self.config.gradient_accumulation_steps = original_accumulation


train_sft.MaxTextPeftTrainer.create_train_step_fn = compatible_create_train_step_fn
original_shuffle = datasets.IterableDataset.shuffle


def full_shuffle(self, seed=None, generator=None, buffer_size=1000):
  del buffer_size
  return original_shuffle(
      self, seed=seed, generator=generator, buffer_size=CFG["shuffle_buffer_rows"]
  )


datasets.IterableDataset.shuffle = full_shuffle
options = train_sft.metrics_logger.MetricsLoggerOptions
train_sft.metrics_logger.MetricsLoggerOptions = functools.partial(
    options, project_name=CFG["wandb_project"], run_name=os.environ["WANDB_RUN_ID"]
)
original_setup = train_sft.setup_trainer_state


def checked_setup(mt_config, *args, **kwargs):
  checks = {
      "enable_data_shuffling": True,
      "data_shuffle_seed": 42,
      "num_epoch": 1,
      "gradient_accumulation_steps": ACCUMULATION_STEPS,
      "gradient_clipping_threshold": 0.0,
      "max_target_length": CFG["max_length"],
      "enable_dropout": False,
      "dropout_rate": 0.0,
      "steps": CFG["optimizer_updates"],
      "packing": False,
      "sft_train_on_completion_only": True,
      "per_device_batch_size": CFG["per_device_batch_size"],
      "use_tunix_gradient_accumulation": True,
      "ici_fsdp_parallelism": 16,
      "ici_tensor_parallelism": 2,
      "expansion_factor_real_data": 0.5,
      "global_batch_size_to_load": 32,
      "global_batch_size_to_train_on": 32,
      "micro_batch_size_to_train_on": 16,
      "num_vocab_tiling": 16,
  }
  for key, expected in checks.items():
    assert getattr(mt_config, key) == expected, (key, getattr(mt_config, key), expected)
  assert getattr(mt_config, 'max_seq_token_per_tpu', None) is None, "Optax accumulation requires fixed microbatches"
  assert jax.default_backend() == "tpu"
  assert jax.process_count() == CFG["process_count"]
  assert jax.device_count() == CFG["device_count"]
  values = mt_config.model_dump() if hasattr(mt_config, 'model_dump') else dict(mt_config.get_keys())
  from hf_restore import checkpoint_dir
  mt_config.checkpoint_dir=checkpoint_dir(ROOT/'step2-recovery-receipt.json')
  validate_path(mt_config.checkpoint_dir)
  (ROOT/'resolved-config.json').write_text(json.dumps(values,default=str,indent=2)+'\n')
  if os.environ.get('WANDB_MODE') != 'online':
    raise RuntimeError('Authenticated online W&B is required')
  run_id = os.environ.get('COT_RUN_ID')
  worker_index = int(os.environ.get('COT_WORKER_INDEX', '-1'))
  if not run_id or worker_index not in range(jax.process_count()):
    raise RuntimeError('SFT smoke must run through the tracked exact-worker wrapper')
  # PJRT process ranks need not equal Cloud worker indices. Verify a bijection.
  import numpy as np
  from jax.experimental import multihost_utils
  rank_to_worker = np.asarray(multihost_utils.process_allgather(np.asarray(worker_index, dtype=np.int32))).reshape(-1).tolist()
  if sorted(rank_to_worker) != list(range(jax.process_count())):
    raise RuntimeError('Tracked Cloud workers do not uniquely cover the JAX processes')
  (ROOT / 'worker-rank-identity.json').write_text(json.dumps(dict(
      run_id=run_id, cloud_worker=worker_index, jax_process=jax.process_index(),
      rank_to_worker=rank_to_worker, verified_at=time.time()), indent=2) + '\n')
  if EXPECTED_RESTORE:
    receipt_path=os.environ.get('COT_RESTORE_RECEIPT')
    if not receipt_path:raise RuntimeError('Central restore requires committed receipt')
    verify_restore(receipt_path,mt_config.checkpoint_dir,EXPECTED_RESTORE,SOURCE_RECIPE_HASH,DATA['train_jsonl_sha256'],LINEAGE['source_claim_run_id'])
  trainer, mesh = original_setup(mt_config, *args, **kwargs)
  if trainer.train_steps != EXPECTED_RESTORE:
    raise RuntimeError('Unexpected restored step')
  trainer.config.max_steps = SMOKE_END_STEP
  (ROOT/'effective-smoke.json').write_text(json.dumps(dict(mode=MODE,restore=EXPECTED_RESTORE,
      stop_after_optimizer_step=SMOKE_END_STEP,lr_schedule_steps=233,recipe_hash=RECIPE_HASH),indent=2)+'\n')
  return trainer, mesh


train_sft.setup_trainer_state = checked_setup
original_end = BaseTrainingHooks.on_train_step_end


def progress(self, ctx, train_step, train_loss, step_time=0.0):
  result = original_end(self, ctx, train_step, train_loss, step_time)
  if jax.process_index() == 0:
    # Tunix increments its buffered zero-based metric index before invoking
    # this hook. The callback is one-based and may lag the live counter.
    completed = int(train_step)
    if not 1 <= completed <= int(ctx.train_steps) <= CFG["optimizer_updates"]:
      raise RuntimeError('SFT metric index disagrees with completed optimizer updates')
    previous = ROOT / 'progress.json'
    if previous.exists() and json.loads(previous.read_text()).get('optimizer_steps', 0) >= completed:
      return result  # Preserve the original progress timestamp on repeated callbacks.
    payload = {
        "phase": "TRAINING",
        "optimizer_steps": completed,
        "total_optimizer_steps": CFG["optimizer_updates"],
        "examples": min(CFG["examples_consumed"], completed * CFG["global_batch_size"]),
        "loss": float(train_loss),
        "observed_at": time.time(),
    }
    if not math.isfinite(payload['loss']):
      raise RuntimeError('Nonfinite SFT loss')
    print(f"optimizer_step={completed} loss={payload['loss']}", flush=True)
    tmp = ROOT / "progress.tmp"
    tmp.write_text(json.dumps(payload))
    tmp.replace(ROOT / "progress.json")
  return result


BaseTrainingHooks.on_train_step_end = progress
original_train = train_sft.train_model

def checked_train(mt_config, trainer, mesh):
  trainer = original_train(mt_config, trainer, mesh)
  if trainer.train_steps != SMOKE_END_STEP:
    raise RuntimeError('Smoke ended without the expected optimizer update')
  # Trainer.train() already saves and closes the full-state checkpoint.
  durable = publish(trainer.checkpoint_manager, mt_config.checkpoint_dir, trainer.train_steps,
      RECIPE_HASH, DATA['train_jsonl_sha256'], root=ROOT, run_id=os.environ['COT_RUN_ID'])
  (ROOT/'smoke-training-result.json').write_text(json.dumps(dict(
      phase='SFT_UPDATE_COMPLETE_REVIEW_PENDING', optimizer_steps=trainer.train_steps,
      recipe_hash=RECIPE_HASH, checkpoint_dir=str(mt_config.checkpoint_dir), durable_checkpoint=durable,
      requires=['fresh-process full-state restore validation','generated-text diagnostic','memory review','controller receipt indexing']),indent=2)+'\n')
  return trainer

train_sft.train_model = checked_train
if __name__ == "__main__":
  app.run(train_sft.main)

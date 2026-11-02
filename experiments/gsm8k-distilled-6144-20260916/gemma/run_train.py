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
if EXPECTED_RESTORE not in (0, 1):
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
from checkpoint_lifecycle import publish_closed_checkpoint, restore_for_smoke
install_data_resume(BaseDataHooks, recipe_hash=RECIPE_HASH, data_hash=DATA['train_jsonl_sha256'])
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
  return optax.MultiSteps(clipped, every_k_schedule=ACCUMULATION_STEPS, use_grad_mean=True)


train_sft.optimizers.get_optimizer = accumulated_optimizer
from tunix.sft import peft_trainer
from multisteps_accumulator import install as install_external_accumulator
install_external_accumulator(peft_trainer)
original_create_train_step_fn = train_sft.MaxTextPeftTrainer.create_train_step_fn


def compatible_create_train_step_fn(self):
  assert self.config.gradient_accumulation_steps == ACCUMULATION_STEPS
  self.config.gradient_accumulation_steps = 1
  try:
    return original_create_train_step_fn(self)
  finally:
    self.config.gradient_accumulation_steps = ACCUMULATION_STEPS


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
      "ici_fsdp_parallelism": 8,
      "ici_tensor_parallelism": 1,
      "num_vocab_tiling": 16,
  }
  for key, expected in checks.items():
    assert getattr(mt_config, key) == expected, (key, getattr(mt_config, key), expected)
  assert mt_config.max_seq_token_per_tpu is None, "Optax accumulation requires fixed microbatches"
  assert jax.default_backend() == "tpu"
  assert jax.process_count() == CFG["process_count"]
  assert jax.device_count() == CFG["device_count"]
  values = mt_config.model_dump() if hasattr(mt_config, 'model_dump') else dict(mt_config.get_keys())
  if str(mt_config.checkpoint_dir).startswith('gs://'):
    raise RuntimeError('Smoke checkpoint manager must use worker-local storage; publish through workload adapter')
  (ROOT/'resolved-config.json').write_text(json.dumps(values,default=str,indent=2)+'\n')
  if os.environ.get('WANDB_MODE') != 'online':
    raise RuntimeError('Authenticated online W&B is required')
  run_id = os.environ.get('COT_RUN_ID')
  if not run_id or os.environ.get('COT_WORKER_INDEX') != '0':
    raise RuntimeError('SFT smoke must run through the tracked single-worker wrapper')
  if EXPECTED_RESTORE:
    receipt_path = os.environ.get('COT_RESTORE_RECEIPT')
    if not receipt_path:
      raise RuntimeError('Step-one restore requires an exact durable recovery receipt')
    restore_for_smoke(mt_config.checkpoint_dir, receipt_path, EXPECTED_RESTORE,
        RECIPE_HASH, DATA['train_jsonl_sha256'], root=ROOT, run_id=run_id)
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
    # Tunix buffers metrics with the pre-update zero-based index, then
    # increments train_steps before this callback. Report completed updates.
    completed = int(ctx.train_steps)
    if completed != int(train_step) + 1 or not 1 <= completed <= CFG["optimizer_updates"]:
      raise RuntimeError('SFT metric index disagrees with completed optimizer updates')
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
  trainer.checkpoint_manager.save(trainer.train_steps, trainer.model, trainer.optimizer,
      force=True, custom_metadata=trainer.custom_checkpoint_metadata())
  trainer.checkpoint_manager.close()
  durable = publish_closed_checkpoint(mt_config.checkpoint_dir, trainer.train_steps,
      RECIPE_HASH, DATA['train_jsonl_sha256'], root=ROOT, run_id=os.environ['COT_RUN_ID'])
  (ROOT/'smoke-training-result.json').write_text(json.dumps(dict(
      phase='SFT_UPDATE_COMPLETE_REVIEW_PENDING', optimizer_steps=trainer.train_steps,
      recipe_hash=RECIPE_HASH, checkpoint_dir=str(mt_config.checkpoint_dir), durable_checkpoint=durable,
      requires=['fresh-process full-state restore validation','generated-text diagnostic','memory review','controller receipt indexing']),indent=2)+'\n')
  return trainer

train_sft.train_model = checked_train
if __name__ == "__main__":
  app.run(train_sft.main)

#!/usr/bin/env python3
"""Apply the pinned multi-host Tunix and W&B integration compatibility fixes."""

from __future__ import annotations

import argparse
import ast
import hashlib
import os
from pathlib import Path
import py_compile


OLD_MOVE = '''  new_shardings = jax.tree.map(_get_new_sharding, original_shardings)
  params_on_memory_kind = jax.device_put(
      params,
      new_shardings,
  )
'''

V1_MOVE = '''  new_shardings = jax.tree.map(_get_new_sharding, original_shardings)

  def _move_array(value, target_sharding):
    # jax.device_put rejects a process-spanning NamedSharding in multi-controller
    # JAX. Move the addressable shards independently, then reconstruct the global
    # array without cross-process data movement.
    if getattr(value, "is_fully_addressable", True):
      return jax.device_put(value, target_sharding)
    local = {shard.device: shard.data for shard in value.addressable_shards}
    arrays = [
        jax.device_put(
            local[device],
            jax.sharding.SingleDeviceSharding(device, memory_kind=memory_kind),
        )
        for device in target_sharding.addressable_devices
    ]
    return jax.make_array_from_single_device_arrays(
        value.shape, target_sharding, arrays, dtype=value.dtype
    )

  params_on_memory_kind = jax.tree.map(_move_array, params, new_shardings)
'''

NEW_MOVE = '''  new_shardings = jax.tree.map(_get_new_sharding, original_shardings)

  def _move_array(value, target_sharding):
    # jax.make_array_from_single_device_arrays requires buffers in the exact
    # order of addressable_devices_indices_map(), including for extended PRNG
    # dtypes. Move those process-local shards and rebuild the global array
    # without cross-process data movement.
    if getattr(value, "is_fully_addressable", True):
      return jax.device_put(value, target_sharding)
    local = {shard.device: shard.data for shard in value.addressable_shards}
    arrays = [
        jax.device_put(
            local[device],
            jax.sharding.SingleDeviceSharding(device, memory_kind=memory_kind),
        )
        for device in target_sharding.addressable_devices_indices_map(
            value.shape
        )
    ]
    return jax.make_array_from_single_device_arrays(
        value.shape, target_sharding, arrays, dtype=value.dtype
    )

  params_on_memory_kind = jax.tree.map(_move_array, params, new_shardings)
'''

OLD_METRICS = '''  metrics_logging_options = metrics_logger.MetricsLoggerOptions(
      log_dir=trainer_config.tensorboard_dir, flush_every_n_steps=trainer_config.log_period
  )
'''

NEW_METRICS = '''  metrics_logging_options = metrics_logger.MetricsLoggerOptions(
      log_dir=trainer_config.tensorboard_dir,
      project_name=trainer_config.wandb_project_name,
      run_name=trainer_config.wandb_run_name or trainer_config.run_name,
      flush_every_n_steps=trainer_config.log_period,
  )
'''

OLD_GET_SHARDING = '''  # Check for divisibility for all sharded axes.
  for i, axis_name in enumerate(pspec):
'''

NEW_GET_SHARDING = '''  # JAX 0.11 rejects a PartitionSpec that mentions one mesh axis on two
  # positional dimensions. Some Flax optimizer states inherit fsdp_transpose
  # twice even though that mesh axis has size one. Removing only repeated
  # size-one axes preserves placement while retaining fail-closed behavior for
  # every duplicate axis that has a physical sharding effect.
  seen_axes = set()
  normalized = []
  changed = False
  for axis_name in pspec:
    if axis_name is None:
      normalized.append(None)
      continue
    axis_names = axis_name if isinstance(axis_name, tuple) else (axis_name,)
    kept = []
    for name in axis_names:
      if name in seen_axes and mesh.shape[name] == 1:
        changed = True
        continue
      seen_axes.add(name)
      kept.append(name)
    normalized.append(
        None if not kept else kept[0] if len(kept) == 1 else tuple(kept)
    )
  if changed:
    pspec = shd.PartitionSpec(*normalized)

  # Check for divisibility for all sharded axes.
  for i, axis_name in enumerate(pspec):
'''

OLD_OPTIMIZER_MOVE = '''      if getattr(x, "is_fully_addressable", True):
        with jax.transfer_guard("allow"):
          return jax.device_put(x, sharding)
      return x
'''

NEW_OPTIMIZER_MOVE = '''      if getattr(x, "is_fully_addressable", True):
        with jax.transfer_guard("allow"):
          if getattr(sharding, "is_fully_addressable", True):
            return jax.device_put(x, sharding)
          # A global device_put performs a multihost assert_equal collective
          # for every optimizer leaf. Independent controllers can interleave
          # those launches with inference work and trip TPU launch-id checks.
          # Build the global value from each process's local value instead.
          return jax.make_array_from_process_local_data(sharding, x)
      return x
'''

OLD_MATH_POOL = '''    ctx = multiprocessing.get_context("spawn")
    _POOL = ctx.Pool(
        processes=num_procs,
        initializer=silent_worker_init,
        maxtasksperchild=_MAX_TASKS_PER_CHILD,
    )
'''

NEW_MATH_POOL = '''    ctx = multiprocessing.get_context("spawn")
    # ``spawn`` imports the trainer's __main__ module before it invokes the
    # pool initializer. Hide accelerators in the inherited environment before
    # creating each child so importing MaxText cannot open libtpu devices.
    # Restore the already-initialized trainer environment immediately after
    # Pool construction.
    child_env = {
        "JAX_PLATFORMS": "cpu",
        "TPU_VISIBLE_DEVICES": "",
        "CUDA_VISIBLE_DEVICES": "-1",
        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
    }
    previous_env = {name: os.environ.get(name) for name in child_env}
    os.environ.update(child_env)
    try:
      _POOL = ctx.Pool(
          processes=num_procs,
          initializer=silent_worker_init,
          maxtasksperchild=_MAX_TASKS_PER_CHILD,
      )
    finally:
      for name, value in previous_env.items():
        if value is None:
          os.environ.pop(name, None)
        else:
          os.environ[name] = value
'''

OLD_KV_IMPORT = '''import jax
import jax.numpy as jnp
'''

NEW_KV_IMPORT = '''import jax
import jax.numpy as jnp
from jax._src import distributed as jax_distributed
'''

OLD_KV_LOGGER = '''logger = init_logger(__name__)

# default layout (order) used by kv cache manager
'''

NEW_KV_LOGGER = '''logger = init_logger(__name__)


def _global_cache_allocation_barrier(stage: str) -> None:
    """Serialize global-mesh cache dispatches across ordinary JAX hosts."""
    if os.environ.get("MAXTEXT_VLLM_GLOBAL_MESH", "").lower() not in (
            "1", "true", "yes", "on") or jax.process_count() == 1:
        return
    jax.effects_barrier()
    client = jax_distributed.global_state.client
    if client is None:
        raise RuntimeError(
            "Global-mesh cache allocation has no JAX coordination client.")
    run_id = os.environ.get("JOB_ID") or os.environ.get("RUN_NAME")
    if not run_id:
        raise RuntimeError(
            "JOB_ID or RUN_NAME is required for cache-allocation barriers.")
    timeout_ms = int(
        os.environ.get("MAXTEXT_VLLM_DISPATCH_BARRIER_TIMEOUT_MS", "1800000"))
    client.wait_at_barrier(f"{run_id}_vllm_cache_{stage}", timeout_ms)


# default layout (order) used by kv cache manager
'''

OLD_KV_INIT = '''    def __init__(self, runner: "TPUModelRunner"):
        self.runner = runner
        # Layer pairings for cross-layer KV sharing.
'''

NEW_KV_INIT = '''    def __init__(self, runner: "TPUModelRunner"):
        self.runner = runner
        # Every initialize/reinitialize pass needs distinct coordination keys.
        self._allocation_generation = 0
        # Layer pairings for cross-layer KV sharing.
'''

OLD_KV_INITIALIZE = '''    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        self.maybe_reinitialize_input_batch(kv_cache_config)
'''

NEW_KV_INITIALIZE = '''    def initialize_kv_cache(self, kv_cache_config: KVCacheConfig) -> None:
        allocation_generation = self._allocation_generation
        self._allocation_generation += 1
        _global_cache_allocation_barrier(
            f"{allocation_generation}_initialize_start")
        self.maybe_reinitialize_input_batch(kv_cache_config)
'''

OLD_MAMBA_ALLOCATE = '''                        mamba_allocate = jax.jit(_allocate_mamba,
                                                 out_shardings=sharding)
                        mamba_states.append(mamba_allocate())
'''

NEW_MAMBA_ALLOCATE = '''                        mamba_allocate = jax.jit(_allocate_mamba,
                                                 out_shardings=sharding)
                        allocation_stage = (
                            f"{allocation_generation}_mamba_{i}_{j}_{state_index}")
                        _global_cache_allocation_barrier(allocation_stage)
                        mamba_state = mamba_allocate()
                        jax.block_until_ready(mamba_state)
                        _global_cache_allocation_barrier(
                            allocation_stage + "_complete")
                        mamba_states.append(mamba_state)
'''

OLD_ATTN_ALLOCATE = '''                        kv_cache = create_kv_caches(
                            num_blocks=num_blocks,
                            block_size=block_size,
                            num_kv_heads=layer_spec.num_kv_heads,
                            head_size=layer_spec.head_size,
                            mesh=self.runner.mesh,
                            layer_names=[f'kv_cache_tensor.{i}'],
                            cache_dtype=t2j_dtype(layer_spec.dtype),
                            use_mla=self.use_mla,
                        )[0]
                        kv_caches.append(kv_cache)
'''

NEW_ATTN_ALLOCATE = '''                        allocation_stage = (
                            f"{allocation_generation}_attention_{i}_{j}")
                        _global_cache_allocation_barrier(allocation_stage)
                        kv_cache = create_kv_caches(
                            num_blocks=num_blocks,
                            block_size=block_size,
                            num_kv_heads=layer_spec.num_kv_heads,
                            head_size=layer_spec.head_size,
                            mesh=self.runner.mesh,
                            layer_names=[f'kv_cache_tensor.{i}'],
                            cache_dtype=t2j_dtype(layer_spec.dtype),
                            use_mla=self.use_mla,
                        )[0]
                        jax.block_until_ready(kv_cache)
                        _global_cache_allocation_barrier(
                            allocation_stage + "_complete")
                        kv_caches.append(kv_cache)
'''

OLD_KV_COMPLETE = '''        logger.info(" | ".join(log_parts))

    def delete_kv_cache(self) -> None:
'''

NEW_KV_COMPLETE = '''        _global_cache_allocation_barrier(
            f"{allocation_generation}_initialize_complete")
        logger.info(" | ".join(log_parts))

    def delete_kv_cache(self) -> None:
'''

OLD_FUSED_MOE_USE_EP = '''    # Use expert parallelism if the expert axis has size > 1
    use_ep = self.get_expert_parallelism_size() > 1
'''

NEW_FUSED_MOE_USE_EP = '''    # This fused path executes inside tpu-inference, whose logical expert axis
    # is a product of the hybrid/model mesh axes. MaxText's narrower literal
    # ``expert`` lookup reports one for DP-attention meshes and incorrectly
    # selects tensor-parallel GMM, over-sharding Qwen's width-512 experts.
    from tpu_inference.layers.common.sharding import ShardingAxisName
    from tpu_inference.utils import get_mesh_shape_product
    use_ep = get_mesh_shape_product(self.mesh, ShardingAxisName.EXPERT) > 1
'''

OLD_RAGGED_PARTITION_GUARD = '''    num_row_partitions = num_cores // num_column_partitions
    assert (num_row_partitions <= num_simd_lanes
            ), f"{num_row_partitions=} must be <= {num_simd_lanes=}"
    num_row_subchunks, row_chunk_size = _calculate_row_tiling(
        input_size, num_simd_lanes, num_row_partitions)
'''

NEW_RAGGED_PARTITION_GUARD = '''    num_row_partitions = num_cores // num_column_partitions
    # Large expert-parallel meshes can expose more SparseCore row partitions
    # than hardware SIMD lanes. The optimized kernel cannot represent that
    # grid; preserve correctness with the existing TensorCore fallback instead
    # of aborting model warmup.
    if num_row_partitions > num_simd_lanes:
        return _fallback_implementation(x, indices, topk_weights,
                                        valid_rows_mask, reduce_group_size)
    num_row_subchunks, row_chunk_size = _calculate_row_tiling(
        input_size, num_simd_lanes, num_row_partitions)
'''


def replace_once(path: Path, old: str, new: str, marker: str) -> None:
    source = path.read_text()
    if marker in source:
        return
    if source.count(old) != 1:
        raise RuntimeError(f"Pinned source contract changed in {path}")
    path.write_text(source.replace(old, new))
    py_compile.compile(str(path), doraise=True)


def replace_move(path: Path) -> None:
    source = path.read_text()
    marker = "addressable_devices_indices_map("
    if marker in source:
        return
    candidates = [old for old in (V1_MOVE, OLD_MOVE) if source.count(old) == 1]
    if len(candidates) != 1:
        raise RuntimeError(f"Pinned source contract changed in {path}")
    path.write_text(source.replace(candidates[0], NEW_MOVE))
    py_compile.compile(str(path), doraise=True)


def patch_memory_controls(source_root: Path) -> None:
    """Expose opt-in rollout memory controls without changing other recipes."""
    config = source_root / "src/maxtext/configs/types.py"
    anchor = '  swap_space_vllm_gb: int = Field(2, ge=0, description="Swap space in GB for vLLM.")'
    replace_once(
        config, anchor,
        '  rl_offload_to_cpu: bool = Field(False, description="Offload RL models, not optimizer states, to CPU between phases.")\n'
        '  vllm_num_gpu_blocks_override: Optional[int] = Field(None, gt=0, description="Explicit vLLM KV block count; None uses the memory budget.")\n' + anchor,
        "  rl_offload_to_cpu: bool = Field(",
    )
    trainer = source_root / "src/maxtext/trainers/post_train/rl/train_rl.py"
    replace_once(
        trainer, "      offload_to_cpu=False,",
        "      offload_to_cpu=trainer_config.rl_offload_to_cpu,",
        "offload_to_cpu=trainer_config.rl_offload_to_cpu",
    )
    anchor = '              "hf_overrides": trainer_config.vllm_hf_overrides,'
    replace_once(
        trainer, anchor,
        '              **({"num_gpu_blocks_override": trainer_config.vllm_num_gpu_blocks_override}\n'
        '                 if trainer_config.vllm_num_gpu_blocks_override is not None else {}),\n' + anchor,
        '"num_gpu_blocks_override": trainer_config.vllm_num_gpu_blocks_override',
    )


def patch_memory_ownership(venv: Path) -> None:
    package = venv / "lib/python3.12/site-packages/tunix"
    destination = package / "memory_diagnostic.py"
    destination.write_text(Path(__file__).with_name("memory_diagnostic.py").read_text())
    py_compile.compile(str(destination), doraise=True)
    cluster = package / "rl/rl_cluster.py"
    trainer = package / "sft/peft_trainer.py"
    for path in (cluster, trainer):
        replace_once(path, 'from flax import nnx',
                     'from flax import nnx\nfrom tunix import memory_diagnostic',
                     'from tunix import memory_diagnostic')
    replace_once(cluster,
        '''        model_or_path = nnx.merge(
            graph, reshard.reshard_pytree(tmp_state, dst_shardings)
        )''',
        '''        transferred_state = reshard.reshard_pytree(tmp_state, dst_shardings)
        if memory_diagnostic.enabled():
          model_or_path = memory_diagnostic.replace_model_state(model_or_path, transferred_state)
        else:
          model_or_path = nnx.merge(graph, transferred_state)
        del transferred_state''',
        'transferred_state = reshard.reshard_pytree')
    replace_once(cluster,
        '''        new_params = rl_utils.put_params_on_memory_kind(state, "pinned_host")
        model_or_path = nnx.merge(graph, new_params)''',
        '''        memory_diagnostic.memory_checkpoint("before_model_offload")
        new_params = rl_utils.put_params_on_memory_kind(state, "pinned_host")
        if memory_diagnostic.enabled():
          model_or_path = memory_diagnostic.replace_model_state(model_or_path, new_params)
        else:
          model_or_path = nnx.merge(graph, new_params)
        del state, new_params
        gc.collect()
        memory_diagnostic.memory_checkpoint("after_model_offload")''',
        'memory_checkpoint("before_model_offload")')
    replace_once(trainer,
        '    self.optimizer = nnx.Optimizer(self.model, optimizer, wrt=wrt_target)',
        '''    if memory_diagnostic.enabled():
      optimizer = memory_diagnostic.sharded_optimizer(optimizer)
    self.optimizer = nnx.Optimizer(self.model, optimizer, wrt=wrt_target)''',
        'optimizer = memory_diagnostic.sharded_optimizer(optimizer)')


def patch_host_optimizer(venv: Path) -> None:
    """Pinned Tunix CPU-update boundary; ordinary runs remain unchanged."""
    package = venv / "lib/python3.12/site-packages/tunix"
    trainer = package / "sft/peft_trainer.py"
    expected = {
        ("GradientAccumulator", "add"): "65a6293bd8cd8ad587e05b09b690e1cd9b5d89c2b56a2e008b523cef88265064",
        ("GradientAccumulator", "get"): "86407a76e7d55992f07b66084d78d5f556bb0341e93abd32483c77551e727ef7",
        ("GradientAccumulator", "reset"): "eb01aa9c5e2b3c61f7f4ceac9d49b0600854819b42ce6b2cda4717718a6d3a03",
        ("PeftTrainer", "_train_step"): "ad29ef23dcf053acf599e4932f314ba5a0ca2fc1fddbd8a82d1b0e2496fe6d03",
    }
    found = {}
    for cls in ast.parse(trainer.read_text()).body:
        if isinstance(cls, ast.ClassDef):
            for method in cls.body:
                if isinstance(method, ast.FunctionDef) and (cls.name, method.name) in expected:
                    found[cls.name, method.name] = hashlib.sha256(
                        ast.dump(method, include_attributes=False).replace(", type_params=[]", "").encode()).hexdigest()
    if found != expected:
        raise RuntimeError("Pinned Tunix numerical semantics changed; revalidate host optimizer")
    destination = package / "host_offload.py"
    destination.write_text(Path(__file__).with_name("host_offload.py").read_text())
    py_compile.compile(str(destination), doraise=True)
    trainer = package / "sft/peft_trainer.py"
    replace_once(trainer, 'from tunix import memory_diagnostic',
                 'from tunix import memory_diagnostic\nfrom tunix import host_offload',
                 'from tunix import host_offload')
    replace_once(trainer,
        '    if memory_diagnostic.enabled():\n      optimizer = memory_diagnostic.sharded_optimizer(optimizer)',
        '    if host_offload.enabled():\n      optimizer = host_offload.host_optimizer(optimizer)\n    elif memory_diagnostic.enabled():\n      optimizer = memory_diagnostic.sharded_optimizer(optimizer)',
        'optimizer = host_offload.host_optimizer(optimizer)')
    replace_once(trainer,
        '              lambda x: jnp.zeros_like(x, dtype=accumulator_dtype), state',
        '              lambda x: (host_offload.host_zeros_like(x, dtype=accumulator_dtype)\n                         if host_offload.enabled() else jnp.zeros_like(x, dtype=accumulator_dtype)), state',
        'host_offload.host_zeros_like(x, dtype=accumulator_dtype)')
    replace_once(trainer,
        '    self.denom = nnx.Variable(jnp.zeros((), dtype=jnp.float32))',
        '    if host_offload.enabled():\n      with jax.default_device(next(iter(host_offload.cpu_sharding().device_set))):\n        self.denom = nnx.Variable(jnp.zeros((), dtype=jnp.float32))\n    else:\n      self.denom = nnx.Variable(jnp.zeros((), dtype=jnp.float32))',
        'with jax.default_device(next(iter(host_offload.cpu_sharding().device_set))):')
    replace_once(trainer,
        '    train_step = self.create_train_step_fn()\n    eval_step = self.create_eval_step_fn()',
        '    if host_offload.enabled():\n      return host_offload.train_and_eval(self, skip_jit, cache_nnx_graph)\n    train_step = self.create_train_step_fn()\n    eval_step = self.create_eval_step_fn()',
        'return host_offload.train_and_eval(self, skip_jit, cache_nnx_graph)')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--venv", required=True, type=Path)
    args = parser.parse_args()
    patch_memory_controls(args.source_root)
    if os.environ.get("GEMMA_GRPO_MEMORY_FIXES") == "1":
        patch_memory_ownership(args.venv)
        if os.environ.get("GEMMA_GRPO_HOST_OPTIMIZER") == "1":
            patch_host_optimizer(args.venv)
    replace_move(args.venv / "lib/python3.12/site-packages/tunix/rl/utils.py")
    replace_once(
        args.venv / "lib/python3.12/site-packages/tunix/sft/sharding_utils.py",
        OLD_GET_SHARDING,
        NEW_GET_SHARDING,
        "seen_axes = set()",
    )
    replace_once(
        args.venv / "lib/python3.12/site-packages/tunix/sft/peft_trainer.py",
        OLD_OPTIMIZER_MOVE,
        NEW_OPTIMIZER_MOVE,
        "Build the global value from each process's local value instead",
    )
    replace_once(
        args.source_root / "src/maxtext/trainers/post_train/rl/train_rl.py",
        OLD_METRICS,
        NEW_METRICS,
        "project_name=trainer_config.wandb_project_name",
    )
    replace_once(
        args.source_root / "src/maxtext/trainers/post_train/rl/math_verify_pool.py",
        OLD_MATH_POOL,
        NEW_MATH_POOL,
        "Hide accelerators in the inherited environment before",
    )
    kv_manager = (
        args.venv
        / "lib/python3.12/site-packages/tpu_inference/runner/kv_cache_manager.py"
    )
    replace_once(
        kv_manager, OLD_KV_IMPORT, NEW_KV_IMPORT,
        "from jax._src import distributed as jax_distributed",
    )
    replace_once(
        kv_manager, OLD_KV_LOGGER, NEW_KV_LOGGER,
        "def _global_cache_allocation_barrier(stage: str)",
    )
    replace_once(
        kv_manager, OLD_KV_INIT, NEW_KV_INIT,
        "self._allocation_generation = 0",
    )
    replace_once(
        kv_manager, OLD_KV_INITIALIZE, NEW_KV_INITIALIZE,
        "allocation_generation = self._allocation_generation",
    )
    replace_once(
        kv_manager, OLD_MAMBA_ALLOCATE, NEW_MAMBA_ALLOCATE,
        'allocation_stage + "_complete"',
    )
    replace_once(
        kv_manager, OLD_ATTN_ALLOCATE, NEW_ATTN_ALLOCATE,
        'f"{allocation_generation}_attention_{i}_{j}"',
    )
    replace_once(
        kv_manager, OLD_KV_COMPLETE, NEW_KV_COMPLETE,
        'f"{allocation_generation}_initialize_complete"',
    )
    replace_once(
        args.source_root / "src/maxtext/layers/moe.py",
        OLD_FUSED_MOE_USE_EP,
        NEW_FUSED_MOE_USE_EP,
        "whose logical expert axis",
    )
    replace_once(
        args.venv
        / "lib/python3.12/site-packages/tpu_inference/kernels/sparse_core/ragged_gather_reduce_v2.py",
        OLD_RAGGED_PARTITION_GUARD,
        NEW_RAGGED_PARTITION_GUARD,
        "Large expert-parallel meshes can expose more SparseCore row partitions",
    )


if __name__ == "__main__":
    main()

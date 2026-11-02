from pathlib import Path
import tempfile
import unittest

import runtime_patch


class ReplaceMoveTest(unittest.TestCase):

    def _exercise(self, body: str) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "utils.py"
            path.write_text("def move(params, original_shardings, memory_kind):\n" + body)
            runtime_patch.replace_move(path)
            first = path.read_text()
            self.assertIn("addressable_devices_indices_map(", first)
            self.assertNotIn("for device in target_sharding.addressable_devices\n", first)
            runtime_patch.replace_move(path)
            self.assertEqual(first, path.read_text())

    def test_upgrades_pristine_source(self) -> None:
        self._exercise(runtime_patch.OLD_MOVE)

    def test_upgrades_v1_source(self) -> None:
        self._exercise(runtime_patch.V1_MOVE)

    def test_deduplicates_only_size_one_mesh_axes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sharding_utils.py"
            path.write_text("def get_sharding(x, mesh, pspec):\n" + runtime_patch.OLD_GET_SHARDING + "    pass\n")
            runtime_patch.replace_once(
                path,
                runtime_patch.OLD_GET_SHARDING,
                runtime_patch.NEW_GET_SHARDING,
                "seen_axes = set()",
            )
            first = path.read_text()
            self.assertIn("mesh.shape[name] == 1", first)
            self.assertIn("pspec = shd.PartitionSpec(*normalized)", first)
            runtime_patch.replace_once(
                path,
                runtime_patch.OLD_GET_SHARDING,
                runtime_patch.NEW_GET_SHARDING,
                "seen_axes = set()",
            )
            self.assertEqual(first, path.read_text())

    def test_optimizer_uses_process_local_global_array_construction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "peft_trainer.py"
            path.write_text("def shard(x, sharding):\n" + runtime_patch.OLD_OPTIMIZER_MOVE)
            runtime_patch.replace_once(
                path,
                runtime_patch.OLD_OPTIMIZER_MOVE,
                runtime_patch.NEW_OPTIMIZER_MOVE,
                "Build the global value from each process's local value instead",
            )
            first = path.read_text()
            self.assertIn("jax.make_array_from_process_local_data(sharding, x)", first)
            runtime_patch.replace_once(
                path,
                runtime_patch.OLD_OPTIMIZER_MOVE,
                runtime_patch.NEW_OPTIMIZER_MOVE,
                "Build the global value from each process's local value instead",
            )
            self.assertEqual(first, path.read_text())

    def test_math_workers_inherit_cpu_only_environment_before_spawn(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "math_verify_pool.py"
            path.write_text(
                "import multiprocessing\nimport os\n"
                "def make(num_procs):\n"
                + runtime_patch.OLD_MATH_POOL
            )
            runtime_patch.replace_once(
                path,
                runtime_patch.OLD_MATH_POOL,
                runtime_patch.NEW_MATH_POOL,
                "Hide accelerators in the inherited environment before",
            )
            first = path.read_text()
            self.assertLess(first.index("os.environ.update(child_env)"), first.index("_POOL = ctx.Pool("))
            self.assertIn('"TPU_VISIBLE_DEVICES": ""', first)
            self.assertIn("os.environ.pop(name, None)", first)
            runtime_patch.replace_once(
                path,
                runtime_patch.OLD_MATH_POOL,
                runtime_patch.NEW_MATH_POOL,
                "Hide accelerators in the inherited environment before",
            )
            self.assertEqual(first, path.read_text())

    def test_hybrid_cache_allocations_are_globally_serialized(self) -> None:
        self.assertIn("jax.effects_barrier()", runtime_patch.NEW_KV_LOGGER)
        self.assertIn("client.wait_at_barrier", runtime_patch.NEW_KV_LOGGER)
        self.assertIn(
            "allocation_generation = self._allocation_generation",
            runtime_patch.NEW_KV_INITIALIZE,
        )
        self.assertIn("jax.block_until_ready(mamba_state)", runtime_patch.NEW_MAMBA_ALLOCATE)
        self.assertIn("jax.block_until_ready(kv_cache)", runtime_patch.NEW_ATTN_ALLOCATE)
        self.assertIn("_complete", runtime_patch.NEW_MAMBA_ALLOCATE)
        self.assertIn("_complete", runtime_patch.NEW_ATTN_ALLOCATE)

    def test_fused_moe_uses_tpu_inference_expert_axis(self) -> None:
        self.assertIn(
            "get_mesh_shape_product(self.mesh, ShardingAxisName.EXPERT) > 1",
            runtime_patch.NEW_FUSED_MOE_USE_EP,
        )
        self.assertNotIn(
            "self.get_expert_parallelism_size()",
            runtime_patch.NEW_FUSED_MOE_USE_EP,
        )

    def test_oversized_sparsecore_grid_uses_correct_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ragged_gather_reduce_v2.py"
            path.write_text(
                "def ragged(x, indices, topk_weights, valid_rows_mask, reduce_group_size):\n"
                + runtime_patch.OLD_RAGGED_PARTITION_GUARD
            )
            runtime_patch.replace_once(
                path,
                runtime_patch.OLD_RAGGED_PARTITION_GUARD,
                runtime_patch.NEW_RAGGED_PARTITION_GUARD,
                "Large expert-parallel meshes can expose more SparseCore row partitions",
            )
            first = path.read_text()
            self.assertIn("if num_row_partitions > num_simd_lanes:", first)
            self.assertIn("return _fallback_implementation", first)
            self.assertNotIn("must be <=", first)
            runtime_patch.replace_once(
                path,
                runtime_patch.OLD_RAGGED_PARTITION_GUARD,
                runtime_patch.NEW_RAGGED_PARTITION_GUARD,
                "Large expert-parallel meshes can expose more SparseCore row partitions",
            )
            self.assertEqual(first, path.read_text())


if __name__ == "__main__":
    unittest.main()

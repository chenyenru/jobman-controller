from pathlib import Path
import re
import unittest


SCRIPT = (Path(__file__).parent / "run_nonpathways.sh").read_text()


class TopologyContractTest(unittest.TestCase):

    def test_candidate_mesh_products_match_device_counts(self) -> None:
        cases = re.findall(
            r"rl_gsm8k_(qwen3_5_35b_a3b|gemma4_26b_a4b)_\*:([0-9]+)\)\n"
            r"(?:\s+#.*\n)*"
            r"\s+topology_args\+\=\(ici_fsdp_parallelism=([0-9]+) "
            r"ici_tensor_parallelism=([0-9]+) ici_expert_parallelism=([0-9]+)",
            SCRIPT,
        )
        self.assertEqual(7, len(cases))
        for model, devices, fsdp, tensor, expert in cases:
            with self.subTest(model=model, devices=devices):
                self.assertEqual(int(devices), int(fsdp) * int(tensor) * int(expert))
                self.assertEqual(1, int(expert))
                if model == "qwen3_5_35b_a3b":
                    self.assertLessEqual(int(tensor), 2)

    def test_qwen_rollout_uses_single_scheduler_and_expert_sharding(self) -> None:
        cases = re.findall(
            r"rl_gsm8k_qwen3_5_35b_a3b_\*:([0-9]+)\)\n"
            r"\s+topology_args\+\=.*?rollout_data_parallelism=([0-9]+) "
            r"rollout_tensor_parallelism=([0-9]+) rollout_expert_parallelism=([0-9]+) "
            r"enable_expert_parallel=true",
            SCRIPT,
        )
        self.assertEqual(3, len(cases))
        for devices, data, tensor, expert in cases:
            with self.subTest(devices=devices):
                self.assertEqual(1, int(data))
                self.assertEqual(
                    int(devices), int(data) * int(tensor) * int(expert)
                )
        expert_topology_lines = [
            line for line in SCRIPT.splitlines()
            if "rollout_expert_parallelism=" in line and "enable_expert_parallel=true" in line
        ]
        self.assertEqual(6, len(expert_topology_lines))
        for line in expert_topology_lines:
            self.assertIn("enable_dp_attention=true", line)
        self.assertEqual(5, sum("max_num_seqs=8" in line for line in expert_topology_lines))
        self.assertEqual(1, sum("max_num_seqs=4" in line for line in expert_topology_lines))

    def test_gemma_v6e8_rollout_uses_one_scheduler_and_ep4(self) -> None:
        case = re.search(
            r"rl_gsm8k_gemma4_26b_a4b_\*:8\)\n"
            r"(?:\s+#.*\n)*"
            r"\s+topology_args\+\=.*?rollout_data_parallelism=([0-9]+) "
            r"rollout_tensor_parallelism=([0-9]+) rollout_expert_parallelism=([0-9]+).*?max_num_seqs=([0-9]+)",
            SCRIPT,
        )
        self.assertIsNotNone(case)
        data, tensor, expert, max_seqs = map(int, case.groups())
        self.assertEqual((1, 2, 4, 4), (data, tensor, expert, max_seqs))

    def test_gemma_large_rollouts_use_one_scheduler(self) -> None:
        for devices in (32, 64):
            case = re.search(
                rf"rl_gsm8k_gemma4_26b_a4b_\*:{devices}\)\n"
                r"\s+topology_args\+\=.*?rollout_data_parallelism=([0-9]+) "
                r"rollout_tensor_parallelism=([0-9]+) rollout_expert_parallelism=([0-9]+)",
                SCRIPT,
            )
            self.assertIsNotNone(case)
            data, tensor, expert = map(int, case.groups())
            self.assertEqual(1, data)
            self.assertEqual(devices, data * tensor * expert)

    def test_gemma_local_attention_defaults_are_concrete(self) -> None:
        for key in (
            "local_sa_block_q",
            "local_sa_block_kv",
            "local_sa_block_kv_compute",
            "local_sa_block_q_dkv",
            "local_sa_block_kv_dkv",
            "local_sa_block_kv_dkv_compute",
            "local_sa_block_q_dq",
            "local_sa_block_kv_dq",
        ):
            self.assertIn(f"{key}: 512", SCRIPT)

    def test_smoke_uses_production_batch_geometry(self) -> None:
        for setting in (
            "batch_size=32",
            "rollout_micro_batch_size=16",
            "rl.num_generations=8",
        ):
            self.assertIn(setting, SCRIPT)

    def test_gemma_memory_safe_actor_microbatch(self) -> None:
        self.assertIn("train_micro_batch_size=4", SCRIPT)
        self.assertIn(
            "rl_gsm8k_gemma4_26b_a4b_*:8) train_micro_batch_size=1", SCRIPT
        )
        self.assertIn(
            "rl_gsm8k_gemma4_26b_a4b_*:32) train_micro_batch_size=1", SCRIPT
        )
        self.assertIn('train_micro_batch_size="$train_micro_batch_size"', SCRIPT)
        self.assertIn(
            'production_args+=(train_micro_batch_size="$train_micro_batch_size")',
            SCRIPT,
        )

    def test_v5p_scoped_vmem_limit_matches_driver_maximum(self) -> None:
        self.assertIn(
            'export LIBTPU_INIT_ARGS="--xla_tpu_scoped_vmem_limit_kib=65472"',
            SCRIPT,
        )
        self.assertNotIn("xla_tpu_scoped_vmem_limit_kib=65536", SCRIPT)

    def test_global_mesh_rollout_scheduling_is_synchronous(self) -> None:
        self.assertIn("rollout_scheduling_args=(async_scheduling=false)", SCRIPT)
        self.assertIn('"${rollout_scheduling_args[@]}" \\', SCRIPT)
        self.assertIn(
            '"${production_args[@]}" "${rollout_scheduling_args[@]}"', SCRIPT
        )

    def test_compilation_cache_is_isolated_by_attempt(self) -> None:
        self.assertIn('attempt_cache="$work/jax-cache-$JOB_ID"', SCRIPT)
        self.assertIn('export JAX_COMPILATION_CACHE_DIR="$attempt_cache"', SCRIPT)
        self.assertIn('export VLLM_XLA_CACHE_PATH="$attempt_cache"', SCRIPT)
        self.assertIn("export NUM_PRECOMPILE_WORKERS=1", SCRIPT)


if __name__ == "__main__":
    unittest.main()

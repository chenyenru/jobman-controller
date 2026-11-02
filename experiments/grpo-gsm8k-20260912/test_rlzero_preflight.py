import unittest
from rlzero_preflight import config_hash, validate


class PreflightRegressionTests(unittest.TestCase):
    def fixture(self):
        config = dict(reward_functions="correctness_reward", reward_exact_answer=1.0,
                      reward_white_space_format_match=0.0, reward_exact_format_match=0.0,
                      reward_partial_format_match=0.0, penalty_incorrect_format=0.0,
                      penalty_incorrect_answer=0.0, use_pathways=False, async_scheduling=False,
                      use_weight_converter=True, enable_wandb=True, chat_template_path="",
                      dataset_processor_path="rlzero_correctness.py", reward_functions_path="rlzero_correctness.py",
                      rl={"use_agentic_rollout": False})
        evidence = dict(source="runtime-shape-trace", resolved_config_sha256=config_hash(config),
                        phases={p: [{"name": "attention_batch", "axis_size": 8, "mesh_partitions": 8}]
                                for p in ("rollout", "reference_scoring", "actor_forward", "actor_backward")})
        return config, evidence

    def test_valid_synthetic_constraints(self):
        self.assertEqual(validate(*self.fixture()), [])

    def test_previous_failures(self):
        for size, partitions in [(2, 8), (2, 4), (8, 16)]:
            config, evidence = self.fixture()
            evidence["phases"]["reference_scoring"][0].update(axis_size=size, mesh_partitions=partitions)
            self.assertTrue(any("cannot shard" in e for e in validate(config, evidence)))

    def test_override_invalidates_evidence(self):
        config, evidence = self.fixture()
        config["train_micro_batch_size"] = 1
        self.assertTrue(any("exact resolved config" in e for e in validate(config, evidence)))

    def test_missing_phase_fails(self):
        config, evidence = self.fixture()
        del evidence["phases"]["actor_backward"]
        self.assertTrue(any("actor_backward" in e for e in validate(config, evidence)))

    def test_format_bonus_fails(self):
        config, evidence = self.fixture()
        config["reward_exact_format_match"] = 0.1
        self.assertTrue(any("reward_exact_format_match" in e for e in validate(config, evidence)))

    def test_unset_attention_blocks_fail(self):
        config, evidence = self.fixture()
        config["attention"] = "flash"
        self.assertTrue(any("local_sa_block_q" in e for e in validate(config, evidence)))


if __name__ == "__main__":
    unittest.main()

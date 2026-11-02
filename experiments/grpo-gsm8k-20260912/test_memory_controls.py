"""Bounded tests against the source archive actually staged by the launcher."""
import ast
from pathlib import Path
import tarfile
import tempfile
import unittest

import runtime_patch


class MemoryControlsTest(unittest.TestCase):
    def test_launch_archive_patch_is_valid_and_idempotent(self):
        root = Path(__file__).parent
        archive = root / "maxtext-cc79eb8b0172849875f9dd767946113dc9c40d28.tar.gz"
        paths = ["src/maxtext/configs/types.py",
                 "src/maxtext/trainers/post_train/rl/train_rl.py"]
        with tempfile.TemporaryDirectory() as directory, tarfile.open(archive) as tar:
            target = Path(directory)
            for name in paths:
                dest = target / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(tar.extractfile(name).read())
            runtime_patch.patch_memory_controls(target)
            first = [(target / name).read_text() for name in paths]
            runtime_patch.patch_memory_controls(target)
            self.assertEqual(first, [(target / name).read_text() for name in paths])
            for name, source in zip(paths, first):
                compile(source, name, "exec")
            tree = ast.parse(first[0])
            fields = [node for node in ast.walk(tree) if isinstance(node, ast.AnnAssign)
                      and isinstance(node.target, ast.Name)
                      and node.target.id in {"rl_offload_to_cpu", "vllm_num_gpu_blocks_override"}]
            self.assertEqual(len(fields), 2)
            defaults = {node.target.id: ast.literal_eval(node.value.args[0]) for node in fields}
            self.assertEqual(defaults, {"rl_offload_to_cpu": False, "vllm_num_gpu_blocks_override": None})
            self.assertIn("offload_to_cpu=trainer_config.rl_offload_to_cpu", first[1])
            self.assertIn('"num_gpu_blocks_override": trainer_config.vllm_num_gpu_blocks_override', first[1])

    def test_diagnostic_overrides_preserve_generation_budget(self):
        source = (Path(__file__).parent / "run_nonpathways.sh").read_text()
        branch = source.split("# Single-host v6e-8 isolation:", 1)[1].split(") ;;", 1)[0]
        for value in ["rl_offload_to_cpu=true", "vllm_num_gpu_blocks_override=64",
                      "max_num_seqs=4", "max_prefill_predict_length=256", "max_target_length=1280"]:
            self.assertIn(value, branch)
        self.assertGreaterEqual(64 * 128, 4 * (1280 + 256))
        self.assertLess(source.index("export GEMMA_GRPO_MEMORY_FIXES=1"),
                        source.index('"$root/runtime_patch.py"'))


if __name__ == "__main__":
    unittest.main()

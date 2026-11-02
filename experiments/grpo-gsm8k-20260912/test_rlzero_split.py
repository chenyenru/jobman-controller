import unittest
from rlzero_split import DATASET_REVISION, build_split_manifest, split_indices


class SplitTests(unittest.TestCase):
    def test_disjoint_complete_stable(self):
        train, held = split_indices(7473)
        self.assertEqual(len(held), 256)
        self.assertEqual(len(train), 7217)
        self.assertFalse(set(train) & set(held))
        self.assertEqual(sorted(train + held), list(range(7473)))
        self.assertEqual((train, held), split_indices(7473))
        self.assertNotEqual(held, split_indices(7473, seed=43)[1])

    def test_manifest_content_binding(self):
        rows = [{"question": f"Question {i}", "answer": "work\n#### 1"} for i in range(10)]
        manifest = build_split_manifest(rows, DATASET_REVISION, holdout_size=2)
        rows[0]["answer"] = "different work\n#### 1"
        changed = build_split_manifest(rows, DATASET_REVISION, holdout_size=2)
        self.assertNotEqual(manifest["source_rows_sha256"], changed["source_rows_sha256"])
        self.assertNotIn("work", str(manifest))

    def test_duplicate_leakage_blocked(self):
        rows = [{"question": "Same question", "answer": "#### 1"} for i in range(10)]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build_split_manifest(rows, DATASET_REVISION, holdout_size=2)

    def test_wrong_revision_blocked(self):
        with self.assertRaisesRegex(ValueError, "revision"):
            build_split_manifest([], "main")


if __name__ == "__main__":
    unittest.main()

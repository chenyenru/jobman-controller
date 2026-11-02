import unittest

from lmms_eval.tasks.cv_bench import utils, utils_passk


def _doc(idx=0, answer="(C)"):
    return {
        "idx": idx,
        "prompt": "How many animals are in the image? Select from the following choices.\n(A) 6\n(B) 0\n(C) 3\n(D) 5\n(E) 2\n(F) 4",
        "choices": ["6", "0", "3", "5", "2", "4"],
        "answer": answer,
        "type": "count",
        "task": "2D",
        "source": "COCO",
    }


def _doc_with_remapped_answer():
    for idx in range(100):
        doc = _doc(idx=idx)
        variant = utils._build_shuffled_doc_variant(doc)
        if variant["remapped_answer"] != variant["original_answer"]:
            return doc, variant
    raise AssertionError("Could not find a shuffled CV-Bench doc with a remapped answer")


class CvBenchVariantTests(unittest.TestCase):
    def test_shuffled_prompt_changes_order_and_remaps_answer(self):
        doc, variant = _doc_with_remapped_answer()
        prompt = utils.cv_bench_doc_to_text_shuffled(doc, {"pre_prompt": "", "post_prompt": "Please answer with the option letter from the options above."})

        self.assertIn("(A)", prompt)
        self.assertIn("(F)", prompt)
        self.assertNotEqual(["A", "B", "C", "D", "E", "F"], variant["shuffle_order"])
        self.assertNotEqual(variant["original_answer"], variant["remapped_answer"])
        self.assertIn(f"({variant['remapped_answer']}) 3", prompt)

    def test_shuffled_scoring_uses_remapped_answer(self):
        doc, variant = _doc_with_remapped_answer()

        correct = utils.cv_bench_process_results_shuffled(doc, [variant["remapped_answer"]])["cv_bench_acc"]
        old_label = utils.cv_bench_process_results_shuffled(doc, [variant["original_answer"]])["cv_bench_acc"]

        self.assertTrue(correct["is_correct"])
        self.assertFalse(old_label["is_correct"])
        self.assertEqual(correct["gt_content"], variant["remapped_answer"])
        self.assertEqual(correct["original_answer"], variant["original_answer"])

    def test_direct_number_scores_normalized_value_only(self):
        doc = _doc()

        value = utils.cv_bench_process_results_direct_number(doc, ["  \\boxed{3}.  "])["cv_bench_acc"]
        letter = utils.cv_bench_process_results_direct_number(doc, ["C"])["cv_bench_acc"]

        self.assertTrue(value["is_correct"])
        self.assertFalse(letter["is_correct"])
        self.assertEqual(value["gt_content"], "3")
        self.assertEqual(value["original_answer"], "C")

    def test_free_response_prompt_removes_choices(self):
        prompt = utils.cv_bench_doc_to_text_free_response(
            _doc(),
            {"pre_prompt": "", "post_prompt": "Answer with the value directly."},
        )

        self.assertIn("How many animals are in the image?", prompt)
        self.assertIn("Answer with the value directly.", prompt)
        self.assertNotIn("Select from the following choices", prompt)
        self.assertNotIn("(A)", prompt)
        self.assertNotIn("(C) 3", prompt)

    def test_free_response_scores_value_and_rejects_letter(self):
        doc = _doc()

        value = utils.cv_bench_process_results_free_response(doc, ["  \\boxed{3}.  "])["cv_bench_acc"]
        letter = utils.cv_bench_process_results_free_response(doc, ["C"])["cv_bench_acc"]

        self.assertTrue(value["is_correct"])
        self.assertFalse(letter["is_correct"])
        self.assertEqual(value["prompt_variant"], "free_response")
        self.assertEqual(value["gt_content"], "3")

    def test_passk_wrappers_use_variant_scorers(self):
        doc = _doc()
        result = utils_passk.pass_at_k_direct_number(doc, [["3", "C", "3"]])

        self.assertAlmostEqual(result["cv_bench_acc"], 1.0)
        self.assertAlmostEqual(result["pass@1"], 2 / 3)
        self.assertAlmostEqual(result["pass@3"], 1.0)

        free_response_result = utils_passk.pass_at_k_free_response(doc, [["3", "C", "3"]])
        self.assertEqual(free_response_result, result)


if __name__ == "__main__":
    unittest.main()

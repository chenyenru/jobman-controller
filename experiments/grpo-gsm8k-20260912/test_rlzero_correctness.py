import json
import unittest

from rlzero_correctness import correctness_reward, gold_answer, numeric_value, process_data, score_completion


class CorrectnessTests(unittest.TestCase):
    def test_exact_numeric_equivalence(self):
        for predicted, gold in [("42", "42.0"), ("1,000", "1000"),
                                ("-2.50", "-2.5"), (".5", "0.50"), ("-0", "0")]:
            with self.subTest(predicted=predicted):
                self.assertEqual(score_completion("Reasoning.\nAnswer: " + predicted, gold)["reward"], 1)

    def test_no_format_bonus(self):
        value = score_completion("Answer: 41", "42")
        self.assertTrue(value["format_valid"])
        self.assertEqual(value["reward"], 0)

    def test_no_substring_or_ambiguous_reward(self):
        for text in ["The gold might be 42.\nAnswer: 41", "142", "Answer: 142",
                     "Answer: 42\nAnswer: 41", "Answer: 41\nAnswer: 42",
                     "Answer: 42\nActually something else.", "<answer>42</answer>",
                     "Answer: 42 or 41", "Answer: 42 dollars", "Answer: 4,2",
                     "Answer: NaN", "Answer: inf", "Answer: 6*7", "Answer: ",
                     "Answer: 42\nanswer: 41", "", "Answer: 1e999999"]:
            with self.subTest(text=text):
                self.assertEqual(score_completion(text, "42")["reward"], 0)

    def test_terminal_whitespace(self):
        self.assertEqual(score_completion("Answer: 42\n\n", "42")["reward"], 1)

    def test_invalid_golds_fail_closed(self):
        for gold in ["NaN", "42 or 43", ""]:
            with self.assertRaises(ValueError):
                score_completion("Answer: 42", gold)
        with self.assertRaises(ValueError):
            gold_answer("no delimiter")

    def test_no_worked_solution_leak(self):
        sentinel = "SECRET_WORKED_SOLUTION"
        item = process_data(None, None, None, None,
                            {"question": "What is 6 times 7?", "answer": sentinel + "\n#### 42"})
        self.assertNotIn(sentinel, json.dumps(item))
        self.assertEqual(item["answer"], '["42"]')
        self.assertNotIn("<think>", item["prompts"])
        self.assertNotIn("<|turn>", item["prompts"])

    def test_batch_abi(self):
        self.assertEqual(correctness_reward(["q", "q"], ["Answer: 42", "Answer: 0"],
                                            ['["42"]', '["42"]']), [1.0, 0.0])
        with self.assertRaises(ValueError):
            correctness_reward(["q"], ["Answer: 42", "Answer: 0"], ['["42"]'])

    def test_no_float_rounding(self):
        self.assertNotEqual(numeric_value("9007199254740992"), numeric_value("9007199254740993"))
        self.assertEqual(score_completion("Answer: 9007199254740992", "9007199254740993")["reward"], 0)


if __name__ == "__main__":
    unittest.main()

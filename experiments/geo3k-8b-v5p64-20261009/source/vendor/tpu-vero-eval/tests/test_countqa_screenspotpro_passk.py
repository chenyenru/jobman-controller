import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from lmms_eval.tasks.countqa import utils_passk as countqa_passk
from lmms_eval.tasks.screenspotpro import utils_passk as screenspot_passk
from lmms_eval.tasks.screenspotpro import utils_point as screenspot_utils


class DensePassKTest(unittest.TestCase):
    def assert_dense_metrics(self, result):
        self.assertEqual({f"pass@{k}" for k in range(1, 65)}, {key for key in result if key.startswith("pass@")})

    def test_countqa_direct_dense_passk(self):
        doc = {"answer": "3"}
        predictions = ["3"] * 16 + ["4"] * 48
        result = countqa_passk.pass_at_k(doc, [predictions])

        self.assert_dense_metrics(result)
        self.assertEqual(result["exact_match"], 1.0)
        self.assertAlmostEqual(result["pass@1"], 0.25)
        self.assertEqual(result["pass@64"], 1.0)

    def test_countqa_reasoning_uses_last_integer(self):
        doc = {"answer": "3"}
        predictions = ["I first counted 2, but the final answer is 3."] * 64
        result = countqa_passk.pass_at_k_cot(doc, [predictions])

        self.assert_dense_metrics(result)
        self.assertEqual(result["exact_match"], 1.0)
        self.assertTrue(all(result[f"pass@{k}"] == 1.0 for k in range(1, 65)))

    def test_screenspot_qwen3_tool_call_dense_passk(self):
        doc = self._screenspot_doc("relative_1000")
        correct = '<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coordinate":[500,500]}}</tool_call>'
        result = screenspot_passk.pass_at_k_qwen3(doc, [[correct] * 32 + ["invalid"] * 32])

        self.assert_dense_metrics(result)
        self.assertTrue(result["screenspot_PointInBox_ACC"]["correct"])
        self.assertAlmostEqual(result["pass@1"], 0.5)
        self.assertEqual(result["pass@64"], 1.0)

    def test_screenspot_qwen3_thinking_and_json_protocols(self):
        relative_doc = self._screenspot_doc("relative_1000")
        absolute_doc = self._screenspot_doc("abs_pixel")
        qwen = screenspot_passk.pass_at_k_qwen3_thinking(
            relative_doc, [["<think>locate it</think><tool_call>{\"arguments\":{\"coordinate\":[500,500]}}</tool_call>"] * 64]
        )
        relative = screenspot_passk.pass_at_k(relative_doc, [['[{"point_2d":[500,500]}]'] * 64])
        absolute = screenspot_passk.pass_at_k(absolute_doc, [['[{"point_2d":[50,50]}]'] * 64])

        for result in (qwen, relative, absolute):
            self.assert_dense_metrics(result)
            self.assertTrue(result["screenspot_PointInBox_ACC"]["correct"])
            self.assertEqual(result["pass@64"], 1.0)

    def test_screenspot_local_dataset_loader(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "annotations").mkdir()
            (root / "images").mkdir()
            Image.new("RGB", (20, 10)).save(root / "images" / "sample.png")
            (root / "annotations" / "sample.json").write_text(
                json.dumps(
                    [
                        {
                            "id": "sample-1",
                            "img_filename": "sample.png",
                            "instruction": "Click the button",
                            "bbox": [1, 2, 3, 4],
                            "ui_type": "text",
                            "platform": "windows",
                            "application": "settings",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"SCREENSPOTPRO_ROOT": tmpdir}):
                screenspot_utils._SCREENSPOTPRO_ROOT = None
                dataset = screenspot_utils.screenspotpro_load_dataset()
                screenspot_utils._SCREENSPOTPRO_ROOT = None

            self.assertEqual(list(dataset), ["train"])
            self.assertEqual(len(dataset["train"]), 1)
            self.assertEqual(dataset["train"][0]["instruction"], "Click the button")

    @staticmethod
    def _screenspot_doc(pred_format):
        return {
            "image": Image.new("RGB", (100, 100)),
            "instruction": "Click the target",
            "bbox": [40.0, 40.0, 60.0, 60.0],
            "file_name": "sample",
            "data_type": "icon",
            "data_source": "windows_test",
            "pred_point_format": pred_format,
            "gt_bbox_format": "abs_pixel",
        }


if __name__ == "__main__":
    unittest.main()

import re
from typing import Any, Dict, Optional

from PIL import Image as PILImage
from lmms_eval.filters.extraction import RegexFilter
from lmms_eval.tasks._task_utils.answer_extraction import extract_final_answer


_QUESTION_KEYS = [
    "question",
    "prompt",
    "query",
    "instruction",
    "text",
    "caption",
]

_ANSWER_KEYS = [
    "answer",
    "label",
    "target",
]


def _get_first_image(doc: Dict[str, Any]):
    if "image" in doc:
        img = doc["image"]
        try:
            return img.convert("RGB")
        except Exception:
            return img
    if "images" in doc and isinstance(doc["images"], (list, tuple)) and len(doc["images"]) > 0:
        img = doc["images"][0]
        try:
            return img.convert("RGB")
        except Exception:
            return img
    if "image_path" in doc and isinstance(doc["image_path"], str):
        try:
            return PILImage.open(doc["image_path"]).convert("RGB")
        except Exception:
            return PILImage.open(doc["image_path"])  # best effort
    return None


def tallyqa_doc_to_visual(doc: Dict[str, Any]):
    img = _get_first_image(doc)
    return [img] if img is not None else []


def tallyqa_doc_to_text(doc: Dict[str, Any], lmms_eval_specific_kwargs: Optional[Dict[str, Any]] = None) -> str:
    pre = ""
    post = ""
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}
    if lmms_eval_specific_kwargs.get("pre_prompt"):
        pre = lmms_eval_specific_kwargs["pre_prompt"]
    if lmms_eval_specific_kwargs.get("post_prompt"):
        post = lmms_eval_specific_kwargs["post_prompt"]

    # Handle nested QA structure: doc['qa'] is a list of QA pairs
    question = None
    if "qa" in doc and isinstance(doc["qa"], list) and len(doc["qa"]) > 0:
        # Use the first QA pair
        qa_pair = doc["qa"][0]
        if isinstance(qa_pair, dict) and "question" in qa_pair:
            question = qa_pair["question"].strip()

    # Fallback: try to find question at top level
    if question is None:
        for k in _QUESTION_KEYS:
            if k in doc and isinstance(doc[k], str) and doc[k].strip():
                question = doc[k].strip()
                break

    if question is None:
        question = "How many objects are present?"
    return f"{pre}{question}{post}"


_NUM_WORDS = {
    # basic units
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    # tens
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}


def _parse_number_words(text: str) -> Optional[int]:
    """Parse simple number words up to 99, supports hyphenation: 'twenty-one'."""
    t = text.strip().lower()
    # direct mapping
    if t in _NUM_WORDS:
        return _NUM_WORDS[t]
    # hyphenated or spaced (e.g., 'twenty-one', 'twenty one')
    t = t.replace("-", " ")
    parts = [p for p in t.split() if p]
    val = 0
    matched = False
    for p in parts:
        if p in _NUM_WORDS:
            val += _NUM_WORDS[p]
            matched = True
        else:
            # stop parsing at first unknown token
            break
    return val if matched else None


def _extract_int_from_text(s: Any) -> Optional[int]:
    if isinstance(s, (int, float)):
        try:
            return int(s)
        except Exception:
            return None
    if not isinstance(s, str):
        return None
    t = s.strip().lower()
    # digits first
    m = re.search(r"[-+]?\d+", t)
    if m:
        try:
            return int(m.group(0))
        except Exception:
            pass
    # number words (simple)
    num = _parse_number_words(t)
    if num is not None:
        return num
    return None


def _extract_last_int_from_text(s: Any) -> Optional[int]:
    if isinstance(s, (int, float)):
        try:
            return int(s)
        except Exception:
            return None
    if not isinstance(s, str):
        return None
    t = s.strip().lower()
    matches = re.findall(r"[-+]?\d+", t)
    if matches:
        try:
            return int(matches[-1])
        except Exception:
            pass
    # search for the last number word in text order
    found = None
    for w, v in _NUM_WORDS.items():
        if w in t:
            found = v
    return found


def tallyqa_doc_to_target(doc: Dict[str, Any]) -> str:
    """Extract the ground truth answer from the document."""
    # Handle nested QA structure: doc['qa'] is a list of QA pairs
    if "qa" in doc and isinstance(doc["qa"], list) and len(doc["qa"]) > 0:
        qa_pair = doc["qa"][0]
        if isinstance(qa_pair, dict) and "answer" in qa_pair:
            return str(qa_pair["answer"]).strip()

    # Fallback: try to find answer at top level
    for k in _ANSWER_KEYS:
        if k in doc and doc[k] is not None:
            return str(doc[k]).strip()

    return ""


def _get_ground_truth_answer(doc: Dict[str, Any]) -> Optional[str]:
    """Helper to get ground truth answer (reuses tallyqa_doc_to_target logic)."""
    # Handle nested QA structure: doc['qa'] is a list of QA pairs
    if "qa" in doc and isinstance(doc["qa"], list) and len(doc["qa"]) > 0:
        qa_pair = doc["qa"][0]
        if isinstance(qa_pair, dict) and "answer" in qa_pair:
            return str(qa_pair["answer"]).strip()

    # Fallback: try to find answer at top level
    for k in _ANSWER_KEYS:
        if k in doc and doc[k] is not None:
            return str(doc[k]).strip()

    return None


def tallyqa_process_results(doc: Dict[str, Any], results):
    pred = results[0] if isinstance(results, (list, tuple)) else results
    if isinstance(pred, (list, tuple)):
        pred = pred[-1] if len(pred) > 0 else ""
    pred = extract_final_answer(pred)
    pred_str = str(pred).strip()
    pred_int = _extract_int_from_text(pred_str)

    gt_raw = _get_ground_truth_answer(doc)
    if gt_raw is None:
        return {"exact_match": 0.0}
    gt_int = _extract_int_from_text(gt_raw)

    # Prefer numeric EM if both parseable
    if pred_int is not None and gt_int is not None:
        return {"exact_match": 1.0 if pred_int == gt_int else 0.0}

    # Fallback to case-insensitive string EM
    return {"exact_match": 1.0 if pred_str.lower() == gt_raw.lower() else 0.0}


def tallyqa_cot_process_results(doc: Dict[str, Any], results):
    pred = results[0] if isinstance(results, (list, tuple)) else results
    if isinstance(pred, (list, tuple)):
        pred = pred[-1] if len(pred) > 0 else ""
    pred = extract_final_answer(pred)
    pred_str = str(pred).strip()
    pred_int = _extract_last_int_from_text(pred_str)

    gt_raw = _get_ground_truth_answer(doc)
    if gt_raw is None:
        return {"exact_match": 0.0}
    gt_int = _extract_int_from_text(gt_raw)

    if pred_int is not None and gt_int is not None:
        return {"exact_match": 1.0 if pred_int == gt_int else 0.0}

    # Fallback to case-insensitive string EM
    return {"exact_match": 1.0 if pred_str.lower() == gt_raw.lower() else 0.0}


class DigitsOnlyFilter(RegexFilter):
    def __init__(self, group_select: int = 0, fallback: str = "[invalid]") -> None:
        super().__init__(regex_pattern=r"(-?\d+)", group_select=group_select, fallback=fallback)


class FinalAnswerRegexFilter(RegexFilter):
    def __init__(self, regex_pattern: str = r"(?i)answer[\s]*[:：][\s]*(-?\d+)", group_select: int = 0, fallback: str = "[invalid]") -> None:
        super().__init__(regex_pattern=regex_pattern, group_select=group_select, fallback=fallback)


class FinalAnswerNumberFilter(RegexFilter):
    """Extract the final integer, preferring <answer> content then </think>."""

    def __init__(
        self,
        regex_pattern: str = r"(?s)<answer>.*?(-?\d+).*?</answer>|(?s)</think>.*?(-?\d+)\s*$|(-?\d+)\s*$",
        group_select: int = 0,
        fallback: str = "[invalid]",
    ) -> None:
        super().__init__(regex_pattern=regex_pattern, group_select=group_select, fallback=fallback)

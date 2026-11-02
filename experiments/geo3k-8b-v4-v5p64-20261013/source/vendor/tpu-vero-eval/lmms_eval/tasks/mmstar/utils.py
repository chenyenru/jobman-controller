import datetime
import json
import os
import random
import re
import string
import io
import base64
from PIL import Image
from collections import defaultdict
from typing import Any, Dict, List, Optional

from loguru import logger as eval_logger

from lmms_eval.tasks._task_utils.answer_extraction import extract_final_answer
from lmms_eval.tasks._task_utils.answer_parsing import extract_answer_from_response
from lmms_eval.tasks._task_utils.file_utils import generate_submission_file

from math_verify import parse as math_verify_parse
from math_verify.parser import StringExtractionConfig

dir_name = os.path.dirname(os.path.abspath(__file__))

eval_type_dict = {
    "coarse perception": ["image scene and topic", "image style & quality", "image emotion"],
    "fine-grained perception": ["object counting", "recognition", "localization"],
    "instance reasoning": ["single-instance reasoning", "cross-instance attribute reasoning", "cross-instance relation reasoning"],
    "logical reasoning": ["code & sequence reasoning", "diagram reasoning", "common reasoning"],
    "science & technology": ["biology & chemistry & physics", "electronics & energy & mechanical eng.", "geography & earth science & agriculture"],
    "math": ["geometry", "numeric commonsense and calculation", "statistical reasoning"],
}


replace_prompt = " Please answer yes or no."


def _split_inline_options(options_text: str) -> List[Dict[str, str]]:
    options = []
    if not options_text:
        return options
    pattern = re.compile(r"\b([A-Z])\s*[:\).]\s*", flags=re.IGNORECASE)
    matches = list(pattern.finditer(options_text))
    if not matches:
        return options
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(options_text)
        label = match.group(1).upper()
        text = options_text[start:end].strip()
        text = text.rstrip(",").strip()
        if text:
            options.append({"label": label, "text": text})
    return options


def _reformat_options_in_question(question: str) -> str:
    if "Options:" not in question:
        return question
    lines = question.splitlines()
    for idx, line in enumerate(lines):
        if "Options:" not in line:
            continue
        before, after = line.split("Options:", 1)
        new_lines = []
        new_lines.extend(lines[:idx])
        if before.strip():
            new_lines.append(before.rstrip())
        options_text = after.strip()
        consumed = 0
        if not options_text:
            option_lines = []
            for follow_line in lines[idx + 1 :]:
                if re.search(r"\b[A-Z]\s*[:\).]", follow_line, flags=re.IGNORECASE):
                    option_lines.append(follow_line.strip())
                    consumed += 1
                else:
                    break
            if option_lines:
                options_text = " ".join(option_lines)
        remaining_lines = lines[idx + 1 + consumed :]
        options = _split_inline_options(options_text)
        if options:
            new_lines.append("# Options:")
            for option in options:
                new_lines.append(f"# {option['label']}. {option['text']}")
        else:
            new_lines.append(f"Options:{after}".rstrip())
        new_lines.extend(remaining_lines)
        return "\n".join(new_lines)
    return question


def mmstar_doc_to_visual(doc):
    return [doc["image"].convert("RGB")]

def mmstar_oc_doc_to_visual(doc):
    """
    Opencompass version of MMStar
    https://huggingface.co/datasets/morpheushoc/MMStar_opencompass
    """
    byte_string = doc["image"]
    img_data = base64.b64decode(byte_string)
    image = Image.open(io.BytesIO(img_data))
    return [image]


def mmstar_oc_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    """
    Opencompass version of MMStar: https://huggingface.co/datasets/morpheushoc/MMStar_opencompass
    Modified from: https://github.com/open-compass/VLMEvalKit/blob/19c0e386c0967936b5ab4357abdabd670ba5d361/vlmeval/vlm/qwen3_vl/prompt.py#L93
    """
    pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "")
    post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "")

    question = doc["question"]
    options = {cand: doc[cand] for cand in string.ascii_uppercase if cand in doc}

    options_prompt = "Options:\n"
    for key, item in options.items():
        options_prompt += f"{key}. {item}\n"

    prompt = f"{pre_prompt}{question}\n"
    prompt += options_prompt
    prompt += f"{post_prompt}"
    prompt = prompt.rstrip()
    return prompt


def mmstar_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    question = doc["question"].strip()
    question = _reformat_options_in_question(question)
    if "pre_prompt" in lmms_eval_specific_kwargs and lmms_eval_specific_kwargs["pre_prompt"] != "":
        question = question.replace(replace_prompt, "")
        question = f"{lmms_eval_specific_kwargs['pre_prompt']}{question}"
    if "post_prompt" in lmms_eval_specific_kwargs and lmms_eval_specific_kwargs["post_prompt"] != "":
        question = question.replace(replace_prompt, "")
        question = f"{question}\n{lmms_eval_specific_kwargs['post_prompt']}"
    return question


def _parse_multi_choice_response(
    response: str,
    all_choices: List[str],
    index2ans: Optional[Dict[str, str]] = None,
) -> str:
    for char in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(char)
    response = f" {response} "

    index_ans = True
    ans_with_brack = False
    candidates = []
    for choice in all_choices:
        if f"({choice})" in response:
            candidates.append(choice)
            ans_with_brack = True

    if len(candidates) == 0:
        for choice in all_choices:
            if f"{choice} " in response.upper():
                candidates.append(choice)

    if len(candidates) == 0:
        for choice in all_choices:
            if f"{choice}." in response.upper():
                candidates.append(choice)

    if len(candidates) == 0 and index2ans and len(response.split()) > 5:
        for index, ans in index2ans.items():
            if ans.lower() in response.lower():
                candidates.append(index)
                index_ans = False

    if len(candidates) == 0:
        return random.choice(all_choices) if all_choices else ""
    if len(candidates) > 1:
        start_indexes = []
        if index_ans:
            if ans_with_brack:
                for can in candidates:
                    start_indexes.append(response.rfind(f"({can})"))
            else:
                for can in candidates:
                    start_indexes.append(response.rfind(f" {can} "))
        else:
            for can in candidates:
                start_indexes.append(response.lower().rfind(index2ans[can].lower()))
        pred_index = candidates[max(range(len(start_indexes)), key=start_indexes.__getitem__)]
    else:
        pred_index = candidates[0]
    return pred_index


def _extract_answer_letter(
    text: str,
    option_labels: Optional[List[str]] = None,
    index2ans: Optional[Dict[str, str]] = None,
) -> str:
    if not isinstance(text, str):
        return ""
    text = text.strip()
    if not text:
        return ""
    if option_labels and math_verify_parse and StringExtractionConfig:
        try:
            parsed = math_verify_parse(text, extraction_config=[StringExtractionConfig(strings=tuple(option_labels))])
        except Exception:
            parsed = None
        if parsed:
            parsed_choice = str(parsed[0]).strip()
            if parsed_choice:
                parsed_choice = parsed_choice.upper()
                if parsed_choice in option_labels:
                    return parsed_choice
    if option_labels:
        return _parse_multi_choice_response(text, option_labels, index2ans=index2ans)
    letter_match = re.search(r"\b([A-Z])\b", text, flags=re.IGNORECASE)
    if letter_match:
        return letter_match.group(1).upper()
    return ""


def _strip_option_prefix(text: str) -> str:
    if not isinstance(text, str):
        return str(text)
    return re.sub(r"^\s*[\(\[]?(?:[A-Z][\)\].:\-]?\s+|\d+[\)\].:\-]\s*)", "", text, flags=re.IGNORECASE)


def _build_option_labels(choices: Optional[List[Any]]) -> List[str]:
    if not isinstance(choices, (list, tuple)) or not choices:
        return []
    labels = []
    for i, item in enumerate(choices):
        label = None
        if isinstance(item, str):
            match = re.match(r"\s*[\(\[]?([A-Z])[\)\].:\s]", item, flags=re.IGNORECASE)
            if match:
                label = match.group(1).upper()
        labels.append(label or chr(65 + i))
    return labels


def _build_index2ans(option_labels: List[str], choices: Optional[List[Any]]) -> Dict[str, str]:
    if not option_labels or not isinstance(choices, (list, tuple)):
        return {}
    index2ans = {}
    for label, item in zip(option_labels, choices):
        index2ans[label] = _strip_option_prefix(item)
    return index2ans


def _build_extraction_question(doc) -> str:
    question = doc.get("question", "")
    if not isinstance(question, str):
        question = str(question)
    choices = doc.get("choices") or doc.get("options")
    if isinstance(choices, (list, tuple)) and choices:
        labels = _build_option_labels(list(choices))
        formatted = []
        for label, item in zip(labels, choices):
            text = _strip_option_prefix(item)
            formatted.append(f"{label}) {text}")
        options_string = "\n".join(formatted)
        question = f"{question}\n{options_string}" if question else options_string
    return question


def exact_match(pred, gt):
    """Brought from MMStar"""
    answer = gt.lower().replace("\n", " ").strip()
    predict = pred.lower().replace("\n", " ").strip()
    try:
        if answer == predict[0]:
            return 1.0
        elif predict[0] == "(" and answer == predict[1]:
            return 1.0
        elif predict[0:7] == "option " and answer == predict[7]:
            return 1.0
        elif predict[0:14] == "the answer is " and answer == predict[14]:
            return 1.0
    except Exception as e:
        return 0.0
    return 0.0


def mmstar_process_results(doc, results):
    """
    Args:
        doc: a instance of the eval dataset
        results: [pred]
    Returns:
        a dictionary with key: metric name, value: metric value
    """
    pred = results[0]
    gt = doc["answer"]

    pred = extract_final_answer(pred)

    choices = doc.get("choices") or doc.get("options")
    option_labels = _build_option_labels(choices)
    index2ans = _build_index2ans(option_labels, choices)
    parsed_pred = _extract_answer_letter(
        pred,
        option_labels=option_labels or None,
        index2ans=index2ans or None,
    )
    if parsed_pred:
        pred = parsed_pred

    score = exact_match(pred, gt)
    category = doc["category"]
    l2_category = doc["l2_category"]
    return {category: {"question_id": doc["index"], "l2_category": l2_category, "score": score}, "average": {"question_id": doc["index"], "l2_category": l2_category, "score": score}}


def mmstar_process_results_extract(doc, results):
    """
    Args:
        doc: a instance of the eval dataset
        results: [pred]
    Returns:
        a dictionary with key: metric name, value: metric value
    """
    pred = results[0]
    gt = doc["answer"]

    pred = extract_final_answer(pred)

    question = _build_extraction_question(doc)
    extracted = extract_answer_from_response(pred, question=question)
    if extracted:
        pred = extracted

    choices = doc.get("choices") or doc.get("options")
    option_labels = _build_option_labels(choices)
    index2ans = _build_index2ans(option_labels, choices)
    parsed_pred = _extract_answer_letter(
        pred,
        option_labels=option_labels or None,
        index2ans=index2ans or None,
    )
    if parsed_pred:
        pred = parsed_pred

    score = exact_match(pred, gt)
    category = doc["category"]
    l2_category = doc["l2_category"]
    return {category: {"question_id": doc["index"], "l2_category": l2_category, "score": score}, "average": {"question_id": doc["index"], "l2_category": l2_category, "score": score}}


def mmstar_aggregate_results(results):
    """
    Args:
        results: a list of values returned by process_results
    Returns:
        A score
    """
    l2_category_scores = defaultdict(list)
    for result in results:
        score = result["score"]
        l2_category = result["l2_category"]
        l2_category_scores[l2_category].append(score)

    l2_category_avg_score = {}
    for l2_category, scores in l2_category_scores.items():
        avg_score = sum(scores) / len(scores)
        l2_category_avg_score[l2_category] = avg_score
        eval_logger.info(f"{l2_category}: {avg_score:.2f}")

    avg_score = sum(l2_category_avg_score.values()) / len(l2_category_avg_score)
    return avg_score

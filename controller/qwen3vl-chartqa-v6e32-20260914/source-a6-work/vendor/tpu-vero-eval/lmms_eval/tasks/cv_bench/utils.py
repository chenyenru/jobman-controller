import hashlib
import random
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

from lmms_eval.tasks._task_utils.answer_extraction import extract_final_answer
from lmms_eval.tasks._task_utils.answer_parsing import extract_answer_from_response

from math_verify import parse as math_verify_parse
from math_verify.parser import StringExtractionConfig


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
        return ""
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


def _normalize_option_text(text: Any) -> str:
    normalized = "" if text is None else str(text)
    normalized = normalized.strip()
    normalized = re.sub(r"\\(?:boxed|fbox)\s*\{([^{}]*)\}", r"\1", normalized)
    normalized = normalized.strip().strip("\"'`")
    normalized = normalized.strip(" \t\r\n.,:;!?()[]{}")
    normalized = re.sub(r"\s+", " ", normalized).lower()
    return normalized


def _match_option_text_exact(response: str, index2ans: Optional[Dict[str, str]]) -> str:
    if not index2ans:
        return ""
    normalized_response = _normalize_option_text(response)
    if not normalized_response:
        return ""
    matches = [label for label, option_text in index2ans.items() if _normalize_option_text(option_text) == normalized_response]
    if len(matches) == 1:
        return matches[0]
    return ""


def _extract_answer_letter(
    text: str,
    option_labels: Optional[List[str]] = None,
    index2ans: Optional[Dict[str, str]] = None,
) -> str:
    """
    Extract the answer choice letter from a string.

    Examples:
    'A answer1' -> 'A'
    'A) answer2' -> 'A'
    '(B) answer' -> 'B'
    'C' -> 'C'
    '(C)' -> 'C'
    'A.' -> 'A'

    Return an empty string if no letter is found.
    """
    if not isinstance(text, str):
        return ""
    text = text.strip()
    if not text:
        return ""

    if option_labels:
        direct_match = re.fullmatch(r"[\(\[]?\s*([A-Z])\s*[\)\].:]?", text, flags=re.IGNORECASE)
        if direct_match:
            direct_choice = direct_match.group(1).upper()
            if direct_choice in option_labels:
                return direct_choice

    exact_option_match = _match_option_text_exact(text, index2ans=index2ans)
    if exact_option_match:
        return exact_option_match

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


def cv_bench_doc_to_text(doc: dict[str, Any], lmms_eval_specific_kwargs: Optional[dict[str, Any]] = None) -> str:
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}

    num_options = len(doc["choices"])
    options_labels = [chr(65 + i) for i in range(num_options)]
    options_current_task = ", ".join(options_labels[:num_options])
    prompt = lmms_eval_specific_kwargs.get("pre_prompt", "").format(options_current_task) + "\n" + doc["prompt"] + "\n" + lmms_eval_specific_kwargs.get("post_prompt", "")
    return prompt.strip()


def cv_bench_doc_to_text_shuffled(doc: dict[str, Any], lmms_eval_specific_kwargs: Optional[dict[str, Any]] = None) -> str:
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}

    variant = _build_shuffled_doc_variant(doc)
    return _format_cv_bench_prompt(variant["prompt"], variant["option_labels"], lmms_eval_specific_kwargs)


def cv_bench_doc_to_text_direct_number(doc: dict[str, Any], lmms_eval_specific_kwargs: Optional[dict[str, Any]] = None) -> str:
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}

    question, choices = _get_question_and_choices(doc)
    prompt = _build_prompt_from_question_and_choices(question, choices)
    option_labels = [label for label, _ in choices]
    return _format_cv_bench_prompt(prompt, option_labels, lmms_eval_specific_kwargs)


def cv_bench_doc_to_text_free_response(doc: dict[str, Any], lmms_eval_specific_kwargs: Optional[dict[str, Any]] = None) -> str:
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}

    parsed_question, _ = _get_question_and_choices(doc)
    question = str(doc.get("question") or parsed_question)
    question = _strip_choice_instruction(question)
    pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "")
    post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "")
    return (pre_prompt + "\n" + question + "\n" + post_prompt).strip()


def cv_bench_doc_to_visual(doc: dict) -> list:
    return [doc["image"].convert("RGB")]


def _format_cv_bench_prompt(prompt: str, option_labels: List[str], lmms_eval_specific_kwargs: Dict[str, Any]) -> str:
    options_current_task = ", ".join(option_labels)
    pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "").format(options_current_task)
    post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "")
    return (pre_prompt + "\n" + prompt + "\n" + post_prompt).strip()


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


def _parse_prompt_question_and_choices(prompt: Any) -> Tuple[str, List[Tuple[str, str]]]:
    if not isinstance(prompt, str):
        prompt = str(prompt)
    lines = prompt.splitlines()
    option_pattern = re.compile(r"^\s*(?:[\(\[]([A-Z])[\)\]]|([A-Z])[\)\].:\-]|([A-Z])\s+)(.+?)\s*$")
    option_lines: List[Tuple[str, str]] = []
    question_lines: List[str] = []
    in_options = False
    for line in lines:
        match = option_pattern.match(line)
        if match:
            in_options = True
            label = next(group for group in match.groups()[:3] if group)
            option_lines.append((label.upper(), _strip_option_prefix(line)))
        elif in_options and line.strip():
            question_lines.append(line)
        elif not in_options:
            question_lines.append(line)
    return "\n".join(question_lines).strip(), option_lines


def _get_question_and_choices(doc: Dict[str, Any]) -> Tuple[str, List[Tuple[str, str]]]:
    prompt_question, prompt_choices = _parse_prompt_question_and_choices(doc.get("prompt", ""))
    choices = doc.get("choices")
    if isinstance(choices, (list, tuple)) and choices:
        option_labels = _build_option_labels(list(choices))
        return prompt_question, [(label, _strip_option_prefix(item)) for label, item in zip(option_labels, choices)]
    return prompt_question, prompt_choices


def _build_prompt_from_question_and_choices(question: str, choices: List[Tuple[str, str]]) -> str:
    options = "\n".join(f"({label}) {text}" for label, text in choices)
    if question and options:
        return f"{question}\n{options}"
    return question or options


def _strip_choice_instruction(question: str) -> str:
    choice_instructions = (
        r"select\s+(?:an?\s+answer\s+)?from\s+the\s+following\s+choices?",
        r"choose\s+(?:an?\s+answer\s+)?from\s+the\s+following\s+(?:choices?|options?)",
        r"select\s+the\s+(?:best|correct)\s+(?:answer|option)\s+from\s+the\s+(?:choices?|options?)(?:\s+(?:above|below))?",
        r"answer\s+with\s+the\s+(?:option|choice)(?:'s)?\s+(?:letter|number|value)",
    )
    cleaned = question
    for instruction in choice_instructions:
        cleaned = re.sub(rf"(?i)(?:please\s+)?{instruction}\s*[.!:?]?", "", cleaned)
    cleaned = re.sub(r"(?i)\b(?:choices?|options?)\s*:\s*$", "", cleaned)
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([?.!,])", r"\1", cleaned)
    return cleaned.strip()


def _stable_doc_seed(doc: Dict[str, Any]) -> int:
    stable_id = doc.get("idx", doc.get("id", doc.get("question_id", doc.get("prompt", ""))))
    digest = hashlib.sha256(str(stable_id).encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _shuffle_choices_for_doc(doc: Dict[str, Any]) -> List[Tuple[str, str]]:
    _, choices = _get_question_and_choices(doc)
    shuffled = list(choices)
    if len(shuffled) <= 1:
        return shuffled
    random.Random(_stable_doc_seed(doc)).shuffle(shuffled)
    if shuffled == choices:
        shuffled = shuffled[1:] + shuffled[:1]
    return shuffled


def _build_shuffled_doc_variant(doc: Dict[str, Any]) -> Dict[str, Any]:
    question, original_choices = _get_question_and_choices(doc)
    shuffled_choices = _shuffle_choices_for_doc(doc)
    new_labels = [chr(65 + i) for i in range(len(shuffled_choices))]
    relabeled_choices = [(new_label, text) for new_label, (_, text) in zip(new_labels, shuffled_choices)]
    original_answer = doc["answer"].strip("()")
    remapped_answer = ""
    for new_label, (old_label, _) in zip(new_labels, shuffled_choices):
        if old_label == original_answer:
            remapped_answer = new_label
            break
    original_index2ans = {label: text for label, text in original_choices}
    shuffled_index2ans = {label: text for label, text in relabeled_choices}
    return {
        "prompt": _build_prompt_from_question_and_choices(question, relabeled_choices),
        "original_answer": original_answer,
        "remapped_answer": remapped_answer,
        "option_labels": new_labels,
        "index2ans": shuffled_index2ans,
        "original_index2ans": original_index2ans,
        "shuffle_order": [old_label for old_label, _ in shuffled_choices],
    }


def _build_cv_bench_submission(doc: Dict, response: str, grounded_output: str, pred_parsed: str, flag: bool, prompt_variant: str, **extra_fields: Any) -> Dict[str, Any]:
    submission = {
        "id": doc["idx"],
        "gt_content": grounded_output,
        "pred_parsed": pred_parsed,
        "pred": response,
        "type": doc["type"],
        "task": doc["task"],
        "source": doc["source"],
        "is_correct": flag,
        "prompt_variant": prompt_variant,
    }
    submission.update(extra_fields)
    return submission


def _get_answer_value(doc: Dict[str, Any]) -> str:
    grounded_output = doc["answer"].strip("()")
    _, choices = _get_question_and_choices(doc)
    index2ans = {label: text for label, text in choices}
    return index2ans.get(grounded_output, "")


def _build_extraction_question(doc: Dict[str, Any]) -> str:
    question = doc.get("prompt", "")
    if not isinstance(question, str):
        question = str(question)
    choices = doc.get("choices")
    if isinstance(choices, (list, tuple)) and choices:
        labels = _build_option_labels(list(choices))
        formatted = []
        for label, item in zip(labels, choices):
            text = _strip_option_prefix(item)
            formatted.append(f"{label}) {text}")
        options_string = "\n".join(formatted)
        question = f"{question}\n{options_string}" if question else options_string
    return question


def cv_bench_process_results(doc: Dict, result: List[str]) -> Dict[str, Dict]:
    key_name = "cv_bench_acc"
    # extract grounded answer
    grounded_output = doc["answer"].strip("()")
    response = result[0]

    response = extract_final_answer(response)

    # extract predicted answer
    choices = doc.get("choices")
    option_labels = _build_option_labels(choices)
    index2ans = _build_index2ans(option_labels, choices)
    pred_letter = _extract_answer_letter(
        response,
        option_labels=option_labels or None,
        index2ans=index2ans or None,
    )
    flag = pred_letter == grounded_output

    cv_bench_submission = _build_cv_bench_submission(doc, response, grounded_output, pred_letter, flag, "default")
    return {key_name: cv_bench_submission}


def cv_bench_process_results_shuffled(doc: Dict, result: List[str]) -> Dict[str, Dict]:
    key_name = "cv_bench_acc"
    variant = _build_shuffled_doc_variant(doc)
    grounded_output = variant["remapped_answer"]
    response = extract_final_answer(result[0])
    pred_letter = _extract_answer_letter(
        response,
        option_labels=variant["option_labels"] or None,
        index2ans=variant["index2ans"] or None,
    )
    flag = pred_letter == grounded_output

    cv_bench_submission = _build_cv_bench_submission(
        doc,
        response,
        grounded_output,
        pred_letter,
        flag,
        "shuffled",
        original_answer=variant["original_answer"],
        remapped_answer=grounded_output,
        shuffle_order=variant["shuffle_order"],
    )
    return {key_name: cv_bench_submission}


def cv_bench_process_results_direct_number(doc: Dict, result: List[str]) -> Dict[str, Dict]:
    key_name = "cv_bench_acc"
    grounded_output = doc["answer"].strip("()")
    answer_value = _get_answer_value(doc)
    response = extract_final_answer(result[0])
    pred_value = _normalize_option_text(response)
    target_value = _normalize_option_text(answer_value)
    flag = bool(target_value) and pred_value == target_value

    cv_bench_submission = _build_cv_bench_submission(
        doc,
        response,
        answer_value,
        pred_value,
        flag,
        "direct_number",
        original_answer=grounded_output,
        answer_value=answer_value,
    )
    return {key_name: cv_bench_submission}


def cv_bench_process_results_free_response(doc: Dict, result: List[str]) -> Dict[str, Dict]:
    key_name = "cv_bench_acc"
    original_answer = doc["answer"].strip("()")
    answer_value = _get_answer_value(doc)
    response = extract_final_answer(result[0])
    pred_value = _normalize_option_text(response)
    target_value = _normalize_option_text(answer_value)
    flag = bool(target_value) and pred_value == target_value

    cv_bench_submission = _build_cv_bench_submission(
        doc,
        response,
        answer_value,
        pred_value,
        flag,
        "free_response",
        original_answer=original_answer,
        answer_value=answer_value,
    )
    return {key_name: cv_bench_submission}


def cv_bench_process_results_extract(doc: Dict, result: List[str]) -> Dict[str, Dict]:
    key_name = "cv_bench_acc"
    # extract grounded answer
    grounded_output = doc["answer"].strip("()")
    response = result[0]

    response = extract_final_answer(response)

    question = _build_extraction_question(doc)
    extracted = extract_answer_from_response(response, question=question)
    if extracted:
        response = extracted

    # extract predicted answer
    choices = doc.get("choices")
    option_labels = _build_option_labels(choices)
    index2ans = _build_index2ans(option_labels, choices)
    pred_letter = _extract_answer_letter(
        response,
        option_labels=option_labels or None,
        index2ans=index2ans or None,
    )
    flag = pred_letter == grounded_output

    cv_bench_submission = _build_cv_bench_submission(doc, response, grounded_output, pred_letter, flag, "extract")
    return {key_name: cv_bench_submission}


def cv_bench_aggregate_results(results: List[Dict]):
    total_samples = len(results)
    total_correct = 0

    for sample in results:
        if sample["is_correct"]:
            total_correct += 1

    accuracy = total_correct / total_samples if total_samples > 0 else 0
    return accuracy


def cv_bench_default_aggregate_results(results: List[Dict]):
    source_samples = defaultdict(list)
    for elem in results:
        source = elem["source"]
        source_samples[source].append(elem["is_correct"])
    source_accuracies = {source: sum(scores) / len(scores) for source, scores in source_samples.items()}
    ade20k_2d = source_accuracies["ADE20K"]
    coco_2d = source_accuracies["COCO"]
    omni_3d = source_accuracies["Omni3D"]

    # original formula
    cv_bench_accuracy = 1 / 2 * ((ade20k_2d + coco_2d) / 2 + omni_3d)
    return cv_bench_accuracy

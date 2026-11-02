import json

from loguru import logger

from lmms_eval.tasks._task_utils.answer_extraction import extract_final_answer
from lmms_eval.tasks._task_utils.file_utils import generate_submission_file
from lmms_eval.tasks._task_utils.answer_parsing import extract_answer_from_response
from lmms_eval.api.metrics import anls as compute_anls


def docvqa_doc_to_visual(doc):
    return [doc["image"].convert("RGB")]


def docvqa_doc_to_text(doc, lmms_eval_specific_kwargs):
    question = doc["question"]
    pre_prompt = lmms_eval_specific_kwargs["pre_prompt"]
    post_prompt = lmms_eval_specific_kwargs["post_prompt"]
    return f"{pre_prompt}{question}{post_prompt}"


def docvqa_test_process_results(doc, results):
    pred = results[0]
    pred = extract_final_answer(pred)
    questionId = doc["questionId"]
    return {"anls": {"questionId": int(questionId), "answer": pred}, "submission": {"questionId": int(questionId), "answer": pred}}


def docvqa_test_aggregate_results(results, args):
    # save results as json
    path = generate_submission_file("docvqa_test_for_submission.json", args)
    with open(path, "w") as f:
        json.dump(results, f)
    logger.info(f"Results saved to {path}")


def _strip_answer_tags(response: str) -> str:
    return extract_final_answer(response)


def _normalize_question_id(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return value


def docvqa_cot_process_results(doc, results):
    raw_pred = results[0]
    parsed = extract_answer_from_response(raw_pred)
    if not parsed:
        parsed = _strip_answer_tags(raw_pred)

    references = doc.get("answers", [])
    score = compute_anls(references, [parsed])["anls"]

    question_id = _normalize_question_id(doc.get("questionId"))
    output = {"anls": score}
    if question_id is not None:
        output["submission"] = {"questionId": question_id, "answer": parsed}
    return output

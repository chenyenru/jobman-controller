from lmms_eval.tasks._task_utils.passk_utils import calculate_passk
from lmms_eval.tasks.screenspotpro.utils_point import (
    screenspot_point_process_result,
    screenspot_point_process_result_qwen3,
    screenspot_point_process_result_qwen3_thinking,
)


PRIMARY_METRIC = "screenspot_PointInBox_ACC"


def _generations(results):
    if len(results) == 1 and isinstance(results[0], (list, tuple)):
        return list(results[0])
    return list(results)


def _pass_at_k_with_scorer(doc, results, scorer):
    generations = _generations(results)
    processed = [scorer(doc, [prediction])[PRIMARY_METRIC] for prediction in generations]
    scores = [1.0 if item.get("correct") else 0.0 for item in processed]
    num_correct = int(sum(scores))

    output = {PRIMARY_METRIC: processed[0] if processed else {"correct": False}}
    for k in range(1, len(scores) + 1):
        output[f"pass@{k}"] = calculate_passk(len(scores), num_correct, k)
    return output


def pass_at_k(doc, results):
    return _pass_at_k_with_scorer(doc, results, screenspot_point_process_result)


def pass_at_k_qwen3(doc, results):
    return _pass_at_k_with_scorer(doc, results, screenspot_point_process_result_qwen3)


def pass_at_k_qwen3_thinking(doc, results):
    return _pass_at_k_with_scorer(doc, results, screenspot_point_process_result_qwen3_thinking)

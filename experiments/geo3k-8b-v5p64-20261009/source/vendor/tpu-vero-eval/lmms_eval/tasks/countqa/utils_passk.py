from lmms_eval.tasks._task_utils.passk_utils import calculate_passk
from lmms_eval.tasks.countqa.utils import countqa_cot_process_results, countqa_process_results


def _generations(results):
    if len(results) == 1 and isinstance(results[0], (list, tuple)):
        return list(results[0])
    return list(results)


def _pass_at_k_with_scorer(doc, results, scorer):
    generations = _generations(results)
    scores = [float(scorer(doc, [prediction])["exact_match"]) for prediction in generations]
    num_correct = int(sum(scores))

    output = {"exact_match": scores[0] if scores else 0.0}
    for k in range(1, len(scores) + 1):
        output[f"pass@{k}"] = calculate_passk(len(scores), num_correct, k)
    return output


def pass_at_k(doc, results):
    return _pass_at_k_with_scorer(doc, results, countqa_process_results)


def pass_at_k_cot(doc, results):
    return _pass_at_k_with_scorer(doc, results, countqa_cot_process_results)

from lmms_eval.tasks._task_utils.passk_utils import calculate_passk
from lmms_eval.tasks.mathvista.utils import mathvista_process_results


def _passk_values(num_of_gen: int) -> list[int]:
    common = [1, 3, 5, 10, 16, 32, 64, 128]
    vals = [k for k in common if k <= num_of_gen]
    if num_of_gen not in vals:
        vals.append(num_of_gen)
    return vals


def _score_prediction(doc, prediction: str) -> float:
    result = mathvista_process_results(doc, [prediction])["submission"]
    return 1.0 if result.get("true_false") else 0.0


def pass_at_k(doc, results):
    results = results[0]
    num_of_gen = len(results)
    scores = [_score_prediction(doc, pred) for pred in results]
    num_correct = int(sum(scores))

    return_dict = {"submission": scores[0] if scores else 0.0}
    for val_k in _passk_values(num_of_gen):
        return_dict[f"pass@{val_k}"] = calculate_passk(n=num_of_gen, c=num_correct, k=val_k)
    return return_dict

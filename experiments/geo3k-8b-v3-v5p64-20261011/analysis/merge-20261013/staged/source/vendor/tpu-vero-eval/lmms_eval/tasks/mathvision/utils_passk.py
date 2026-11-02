from lmms_eval.tasks._task_utils.passk_utils import calculate_passk
from lmms_eval.tasks.mathvision.utils import mathvision_process_results


def _passk_values(num_of_gen: int) -> list[int]:
    common = [1, 3, 5, 10, 16, 32, 64, 128]
    vals = [k for k in common if k <= num_of_gen]
    if num_of_gen not in vals:
        vals.append(num_of_gen)
    return vals


def pass_at_k(doc, results):
    results = results[0]
    processed = mathvision_process_results(doc, results)["mathvision_standard_eval"]
    scores = [1.0 if score else 0.0 for score in processed.get("scores", [])]
    num_of_gen = len(scores)
    num_correct = int(sum(scores))

    return_dict = {"mathvision_standard_eval": scores[0] if scores else 0.0}
    for val_k in _passk_values(num_of_gen):
        return_dict[f"pass@{val_k}"] = calculate_passk(n=num_of_gen, c=num_correct, k=val_k)
    return return_dict

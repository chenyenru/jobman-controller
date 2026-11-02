from lmms_eval.tasks._task_utils.passk_utils import calculate_passk
from lmms_eval.tasks.cv_bench.utils import cv_bench_process_results, cv_bench_process_results_direct_number, cv_bench_process_results_free_response, cv_bench_process_results_shuffled


def _passk_values(num_of_gen: int) -> list[int]:
    common = [1, 3, 5, 10, 16, 32, 64, 128]
    vals = [k for k in common if k <= num_of_gen]
    if num_of_gen not in vals:
        vals.append(num_of_gen)
    return vals


def _pass_at_k_with_scorer(doc, results, scorer):
    results = results[0]
    scores = []
    for prediction in results:
        processed = scorer(doc, [prediction])["cv_bench_acc"]
        scores.append(1.0 if processed.get("is_correct") else 0.0)

    num_of_gen = len(scores)
    num_correct = int(sum(scores))

    return_dict = {"cv_bench_acc": scores[0] if scores else 0.0}
    for val_k in _passk_values(num_of_gen):
        return_dict[f"pass@{val_k}"] = calculate_passk(n=num_of_gen, c=num_correct, k=val_k)
    return return_dict


def pass_at_k(doc, results):
    return _pass_at_k_with_scorer(doc, results, cv_bench_process_results)


def pass_at_k_shuffled(doc, results):
    return _pass_at_k_with_scorer(doc, results, cv_bench_process_results_shuffled)


def pass_at_k_direct_number(doc, results):
    return _pass_at_k_with_scorer(doc, results, cv_bench_process_results_direct_number)


def pass_at_k_free_response(doc, results):
    return _pass_at_k_with_scorer(doc, results, cv_bench_process_results_free_response)

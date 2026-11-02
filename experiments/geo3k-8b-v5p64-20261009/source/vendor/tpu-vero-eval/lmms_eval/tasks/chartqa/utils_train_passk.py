"""pass@k scoring for the ChartQA *train*-split difficulty probe.

Unlike utils_passk.pass_at_k this emits no human/augmented split metrics
(train docs carry type human_train/machine_train, so the conditional split
keys would be inconsistent across docs), and adds solve_rate = c/n — the
quantity the GRPO difficulty filter consumes.
"""

from lmms_eval.tasks.chartqa.utils import relaxed_correctness
from lmms_eval.tasks._task_utils.passk_utils import calculate_passk


def _extract(pred: str) -> str:
    if "<answer>" in pred:
        return pred.split("<answer>")[1].split("</answer>")[0].strip()
    return pred.strip()


def pass_at_k_nosplit(doc, results):
    target = doc["answer"]
    results = results[0]
    n = len(results)
    scores = [1 if relaxed_correctness(_extract(p), target) else 0 for p in results]
    c = sum(scores)
    out = {"relaxed_overall": float(scores[0]), "solve_rate": c / n}
    for k in (1, 3, 5, 8):
        if k <= n:
            out[f"pass@{k}"] = calculate_passk(n=n, c=c, k=k)
    return out

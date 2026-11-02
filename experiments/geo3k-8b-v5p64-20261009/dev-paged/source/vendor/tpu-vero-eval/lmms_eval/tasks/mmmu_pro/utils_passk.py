import ast

from lmms_eval.tasks._task_utils.answer_extraction import extract_final_answer
from lmms_eval.tasks._task_utils.passk_utils import calculate_passk
from lmms_eval.tasks.mmmu_pro.utils import eval_multi_choice, get_multi_choice_info, parse_mcq


def _passk_values(num_of_gen: int) -> list[int]:
    common = [1, 3, 5, 10, 16, 32, 64, 128]
    vals = [k for k in common if k <= num_of_gen]
    if num_of_gen not in vals:
        vals.append(num_of_gen)
    return vals


def _score_prediction(doc, prediction: str) -> float:
    prediction = extract_final_answer(prediction)
    index2ans, all_choices = get_multi_choice_info(ast.literal_eval(doc["options"]))
    parsed_pred = parse_mcq(prediction, all_choices, index2ans=index2ans)
    return 1.0 if eval_multi_choice(doc["answer"], parsed_pred) else 0.0


def pass_at_k(doc, results):
    results = results[0]
    num_of_gen = len(results)
    scores = [_score_prediction(doc, pred) for pred in results]
    num_correct = int(sum(scores))

    return_dict = {"mmmu_acc": scores[0] if scores else 0.0}
    for val_k in _passk_values(num_of_gen):
        return_dict[f"pass@{val_k}"] = calculate_passk(n=num_of_gen, c=num_correct, k=val_k)
    return return_dict

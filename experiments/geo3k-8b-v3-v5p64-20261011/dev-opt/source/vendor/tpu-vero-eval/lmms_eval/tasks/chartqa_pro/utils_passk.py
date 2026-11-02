import math
from lmms_eval.tasks.chartqa_pro.utils import relaxed_correctness
from lmms_eval.tasks._task_utils.answer_parsing import extract_answer_from_response
from lmms_eval.tasks._task_utils.passk_utils import calculate_passk


def _score_to_binary(score: float) -> float:
    return 1.0 if math.isclose(score, 1.0, rel_tol=1e-9, abs_tol=1e-9) else 0.0


def extract_chartqa_answer(prediction: str) -> str:
    if "<answer>" in prediction:
        pred = prediction.split("<answer>")[1].split("</answer>")[0].strip()
    else:
        pred = prediction.strip()
    return pred


def pass_at_k(doc, results):
    k = [5, 10]
    target = doc["Answer"]
    results = results[0]
    num_of_gen = len(results)
    pred = results[0] 
    # type = doc["type"]
    pred = extract_chartqa_answer(pred)
    raw_score = relaxed_correctness(pred, target, doc=doc)
    return_dict = {"relaxed_overall": raw_score}
    # if type == "human_test":
    #     return_dict["relaxed_human_split"] = score
    # else:
    #     return_dict["relaxed_augmented_split"] = score
    pass_results = []
    for pred in results:
        pred = extract_chartqa_answer(pred)
        score = relaxed_correctness(pred, target, doc=doc)
        pass_results.append(_score_to_binary(score))
    num_correct = int(sum(pass_results))
    for val_k in k:
        passk = calculate_passk(n=num_of_gen, c=num_correct, k=val_k)
        return_dict[f"pass@{val_k}"] = passk
        # if type == "human_test":
        #     return_dict[f"pass@{val_k}_human_split"] = passk
        # else:
        #     return_dict[f"pass@{val_k}_augmented_split"] = passk
    
    return return_dict

def pass_at_k_cot(doc, results):
    k = [5,10]
    target = doc["Answer"]
    results = results[0]
    num_of_gen = len(results)
    pred = results[0] 
    # type = doc["type"]
    pred = extract_answer_from_response(pred)
    raw_score = relaxed_correctness(pred, target, doc=doc)
    return_dict = {"relaxed_overall": raw_score}
    # if type == "human_test":
    #     return_dict["relaxed_human_split"] = score
    # else:
    #     return_dict["relaxed_augmented_split"] = score
    pass_results = []
    for pred in results:
        pred = extract_answer_from_response(pred)
        score = relaxed_correctness(pred, target, doc=doc)
        pass_results.append(_score_to_binary(score))
    num_correct = int(sum(pass_results))
    for val_k in k:
        passk = calculate_passk(n=num_of_gen, c=num_correct, k=val_k)
        return_dict[f"pass@{val_k}"] = passk
        # if type == "human_test":
        #     return_dict[f"pass@{val_k}_human_split"] = passk
        # else:
        #     return_dict[f"pass@{val_k}_augmented_split"] = passk
    
    return return_dict

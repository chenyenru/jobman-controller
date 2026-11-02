import math
from lmms_eval.tasks.chartqa.utils import relaxed_correctness
from lmms_eval.tasks._task_utils.answer_extraction import extract_final_answer
from lmms_eval.tasks._task_utils.answer_parsing import extract_answer_from_response
from lmms_eval.tasks._task_utils.passk_utils import calculate_passk


def _passk_values(num_of_gen: int) -> list[int]:
    common = [1, 3, 5, 10, 16, 32, 64, 128]
    vals = [k for k in common if k <= num_of_gen]
    if num_of_gen not in vals:
        vals.append(num_of_gen)
    return vals


def extract_chartqa_answer(prediction: str) -> str:
    if "<answer>" in prediction:
        pred = prediction.split("<answer>")[1].split("</answer>")[0].strip()
    else:
        pred = prediction.strip()
    return pred


def pass_at_k(doc, results):
    target = doc["answer"]
    results = results[0]
    num_of_gen = len(results)
    pred = results[0] 
    type = doc["type"]
    pred = extract_chartqa_answer(pred)
    score = relaxed_correctness(pred, target)
    score = 1.0 if score else 0.0
    return_dict = {"relaxed_overall": score}
    if type == "human_test":
        return_dict["relaxed_human_split"] = score
    else:
        return_dict["relaxed_augmented_split"] = score
    pass_results = []
    for pred in results:
        pred = extract_chartqa_answer(pred)
        score = relaxed_correctness(pred, target)
        pass_results.append(score)
    num_correct = sum(pass_results)
    for val_k in _passk_values(num_of_gen):
        passk = calculate_passk(n=num_of_gen, c=num_correct, k=val_k)
        return_dict[f"pass@{val_k}"] = passk
        if type == "human_test":
            return_dict[f"pass@{val_k}_human_split"] = passk
        else:
            return_dict[f"pass@{val_k}_augmented_split"] = passk
    
    return return_dict

def pass_at_k_cot(doc, results):
    target = doc["answer"]
    results = results[0]
    num_of_gen = len(results)
    pred = results[0] 
    type = doc["type"]
    pred = extract_answer_from_response(pred)
    score = relaxed_correctness(pred, target)
    score = 1.0 if score else 0.0
    return_dict = {"relaxed_overall": score}
    if type == "human_test":
        return_dict["relaxed_human_split"] = score
    else:
        return_dict["relaxed_augmented_split"] = score
    pass_results = []
    for pred in results:
        pred = extract_answer_from_response(pred)
        score = relaxed_correctness(pred, target)
        pass_results.append(score)
    num_correct = sum(pass_results)
    for val_k in _passk_values(num_of_gen):
        passk = calculate_passk(n=num_of_gen, c=num_correct, k=val_k)
        return_dict[f"pass@{val_k}"] = passk
        if type == "human_test":
            return_dict[f"pass@{val_k}_human_split"] = passk
        else:
            return_dict[f"pass@{val_k}_augmented_split"] = passk
    
    return return_dict


def pass_at_k_final_answer(doc, results):
    target = doc["answer"]
    results = results[0]
    num_of_gen = len(results)
    pred = results[0]
    type = doc["type"]
    pred = extract_final_answer(pred)
    score = relaxed_correctness(pred, target)
    score = 1.0 if score else 0.0
    return_dict = {"relaxed_overall": score}
    if type == "human_test":
        return_dict["relaxed_human_split"] = score
    else:
        return_dict["relaxed_augmented_split"] = score
    pass_results = []
    for pred in results:
        pred = extract_final_answer(pred)
        score = relaxed_correctness(pred, target)
        pass_results.append(score)
    num_correct = sum(pass_results)
    for val_k in _passk_values(num_of_gen):
        passk = calculate_passk(n=num_of_gen, c=num_correct, k=val_k)
        return_dict[f"pass@{val_k}"] = passk
        if type == "human_test":
            return_dict[f"pass@{val_k}_human_split"] = passk
        else:
            return_dict[f"pass@{val_k}_augmented_split"] = passk

    return return_dict

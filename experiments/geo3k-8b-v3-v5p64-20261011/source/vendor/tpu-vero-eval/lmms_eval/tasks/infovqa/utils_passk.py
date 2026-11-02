import math
from lmms_eval.tasks.infovqa.utils import infovqa_zs_process_results_base, _normalize_question_id, _strip_answer_tags, infovqa_cot_process_results_base
from lmms_eval.tasks._task_utils.answer_parsing import extract_answer_from_response
from lmms_eval.tasks._task_utils.passk_utils import calculate_passk


def extract_chartqa_answer(prediction: str) -> str:
    if "<answer>" in prediction:
        pred = prediction.split("<answer>")[1].split("</answer>")[0].strip()
    else:
        pred = prediction.strip()
    return pred



def pass_at_k(doc, results):
   k = [5, 10]
   results = results[0]
   num_of_gen = len(results)
   pass_results = []
   score = 0
   parsed = _strip_answer_tags(results[0])
   for pred in results:
      pred = [pred]
      score = infovqa_zs_process_results_base(doc, pred)["anls"]
      pass_results.append(1 if score > 0 else 0)

   return_dict = {"anls": score}
   
   num_correct = sum(pass_results)
   for val_k in k:
      passk = calculate_passk(n=num_of_gen, c=num_correct, k=val_k)
      return_dict[f"anls_pass@{val_k}"] = passk
   
   pred = results[0]
   question_id = _normalize_question_id(doc.get("questionId"))
   if question_id is not None:
        return_dict["submission"] = {"questionId": question_id, "answer": parsed}
   return return_dict
   


def pass_at_k_cot(doc, results):
   k = [5,10]
   results = results[0]
   num_of_gen = len(results)
   pass_results = []
   score = 0
   parsed = extract_answer_from_response(results[0])
   if not parsed:
        parsed = _strip_answer_tags(results[0])
   for pred in results:
      pred = [pred]
      score = infovqa_cot_process_results_base(doc, pred)["anls"]
      pass_results.append(1 if score > 0 else 0)

   return_dict = {"anls": score}
   
   num_correct = sum(pass_results)
   for val_k in k:
      passk = calculate_passk(n=num_of_gen, c=num_correct, k=val_k)
      return_dict[f"anls_pass@{val_k}"] = passk
   
   pred = results[0]
   question_id = _normalize_question_id(doc.get("questionId"))
   if question_id is not None:
        return_dict["submission"] = {"questionId": question_id, "answer": parsed}
   return return_dict
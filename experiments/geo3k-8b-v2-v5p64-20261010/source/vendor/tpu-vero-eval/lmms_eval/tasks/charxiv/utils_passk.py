import math
from lmms_eval.tasks.chartqa.utils import relaxed_correctness
from lmms_eval.tasks._task_utils.answer_parsing import extract_answer_from_response
from lmms_eval.tasks._task_utils.passk_utils import calculate_passk


def pass_at_k(doc, results):
   raise NotImplementedError

def pass_at_k_cot(doc, results):
    raise NotImplementedError
"""Shared Geo3K score; use unchanged for VERL training and validation."""
import re
from mathruler.grader import extract_boxed_content,grade_answer

def compute_score(data_source,solution_str,ground_truth,extra_info=None,**kwargs):
    extracted=extract_boxed_content(solution_str)
    correct=float(grade_answer(extracted,str(ground_truth)))
    formatting=float(re.fullmatch(r'<think>.*</think>.*\\boxed\{.*\}.*',solution_str,flags=re.DOTALL) is not None)
    return {'score':0.9*correct+0.1*formatting,'acc':correct,'format':formatting,'extraction_failed':float(not extracted or extracted=='None')}

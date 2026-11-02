"""DeepScaleR grading of one completion, run on the controller in score-venv.

Uses the pinned DeepScaleR grader (deepscaler-src/rllm/rewards/math_utils/utils.py): last \\boxed{} answer, then
grade_answer_mathd OR grade_answer_sympy against each acceptable ground truth (a ground truth containing \\boxed is
extracted first), exactly as RewardMathFn. No LLM ORM (DeepScaleR's default enable_llm=False).

Labeled deviation: RewardMathFn scores a response without '</think>' as a format error. Gemma 4 base with thinking off emits
no '</think>', so the gate is not applied; when '</think>' is present the text after it is graded, as in RewardMathFn.

Protocol: reads JSON lines {id, text, answer} on stdin and writes {id, predicted, correct, extraction_failure} per line.
Each item is graded in a child process with a 10 s limit (sympy can hang); a timeout counts as incorrect and is reported.
"""
import json,sys,multiprocessing as mp
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent/'deepscaler-src'))
from rllm.rewards.math_utils.utils import extract_answer,grade_answer_mathd,grade_answer_sympy
THINK_END='</think>'
TIMEOUT=10
def grade(text,answer):
 solution=text.split(THINK_END,1)[1] if THINK_END in text else text
 pred=extract_answer(solution)
 if pred is None:return dict(predicted=None,correct=False,extraction_failure=True,timeout=False)
 truths=answer if isinstance(answer,list) else [answer];processed=[]
 for t in truths:
  t=str(t)
  if '\\boxed' in t:
   e=extract_answer(t)
   if e is not None:processed.append(e)
  else:processed.append(t)
 correct=any(grade_answer_mathd(pred,t) or grade_answer_sympy(pred,t) for t in processed)
 return dict(predicted=pred,correct=bool(correct),extraction_failure=False,timeout=False)
def _child(q,text,answer):q.put(grade(text,answer))
def grade_limited(text,answer):
 q=mp.Queue();p=mp.Process(target=_child,args=(q,text,answer));p.start();p.join(TIMEOUT)
 if p.is_alive():
  p.kill();p.join()
  solution=text.split(THINK_END,1)[1] if THINK_END in text else text
  return dict(predicted=extract_answer(solution),correct=False,extraction_failure=False,timeout=True)
 return q.get()
if __name__=='__main__':
 for line in sys.stdin:
  x=json.loads(line);r=grade_limited(x['text'],x['answer']);r['id']=x['id'];print(json.dumps(r),flush=True)

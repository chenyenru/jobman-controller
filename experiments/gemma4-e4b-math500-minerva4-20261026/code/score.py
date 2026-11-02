"""Score collected MATH-500 job files with lm-evaluation-harness minerva_math code, verbatim (lmeval_minerva_utils.py @ d6de816).

Gold = process_docs: normalize_final_answer(remove_boxed(last_boxed_only_string(solution))). Per sample = process_results(doc,
[completion]) -> exact_match (Final Answer line, normalized, sympy is_equiv) and math_verify (math_verify.verify(parse(solution),
parse(completion))). Run with the scoring venv (sympy, antlr4-python3-runtime 4.11, math-verify).
usage: score.py <job.jsonl.gz> ...  -> one JSON line per record: {problem_idx, gold, samples: [{exact_match, math_verify, extracted}]}
"""
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lmeval_minerva_utils as U  # noqa: E402


def gold_of(solution):
  return U.normalize_final_answer(U.remove_boxed(U.last_boxed_only_string(solution)))


def main(paths):
  for p in paths:
    for line in gzip.open(p, 'rt'):
      r = json.loads(line)
      doc = dict(problem=r['problem'], solution=r['solution'], answer=gold_of(r['solution']))
      out = []
      for x in r['samples']:
        res = U.process_results(doc, [x['text']])
        out.append(dict(exact_match=int(res['exact_match']), math_verify=int(res['math_verify']), extracted=U.get_unnormalized_answer(x['text'])))
      print(json.dumps(dict(problem_idx=r['problem_idx'], gold=doc['answer'], samples=out)))


if __name__ == '__main__':
  main(sys.argv[1:])

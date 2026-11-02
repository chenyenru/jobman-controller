"""Per-trace verification for the SFT/RL prompt "<question>\\nPlease reason step by step, and put your final answer within \\boxed{}."

The teacher's completion starts inside <think> (Qwen3.8's template opens it); the SFT target is "<think>\\n" + completion.
- format_ok: exactly one "</think>", non-empty reasoning before it, non-empty final answer after it, and a non-empty
  \\boxed{...} in the final answer. (Vero's own format_reward requires <answer> tags, which this prompt does not ask for.)
- accuracy: Vero's acc_reward, unchanged (vendored vero_reward @ zlab-princeton/vero 025ca3c), on the final answer: with no
  <answer> tags it takes the whole final answer and, for every reward type in this selection (numeric, string_match,
  multiple_choice, number_list, web_action), the last \\boxed{} payload, then the type's own matcher. 0 when format fails.
The RL reward for the same prompt should use these two checks.
"""
from vero_reward import math_verify_reward_type_boxed as vero


def score(completion, ground_truth, extra_info):
  text = completion or ''
  head, sep, final = text.partition('</think>')
  final = final.strip()
  boxed = vero._extract_boxed_contents(final) if sep else []  # pylint: disable=protected-access
  pred = boxed[-1].strip() if boxed and boxed[-1].strip() else ''
  format_ok = bool(sep) and text.count('</think>') == 1 and '<think>' not in text and bool(head.strip()) and bool(final) and bool(pred)
  accuracy = 0.0
  if format_ok:
    try:
      accuracy = float(vero.acc_reward(final, str(ground_truth), extra_info=extra_info))
    except Exception:  # pylint: disable=broad-except
      accuracy = 0.0
  return dict(think_closed=bool(sep), format_ok=format_ok, final_answer=final[-2000:], boxed=pred[:500], accuracy=accuracy)

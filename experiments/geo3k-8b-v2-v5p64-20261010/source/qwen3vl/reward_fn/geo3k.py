"""Geometry3K answer/format reward matching VERL's Geo3K example.

Reference: verl/utils/reward_score/geo3k.py (Apache-2.0, ByteDance).
"""
from __future__ import annotations

import re


INSTRUCTION = (
    'Reason through the geometry problem inside <think>...</think> tags, '
    'then put the final answer inside \\boxed{}.'
)


def format_reward(text: str) -> float:
    return float(re.fullmatch(r'<think>.*</think>.*\\boxed\{.*\}.*', text,
                              flags=re.DOTALL) is not None)


def answer_reward(text: str, answer: str) -> float:
    # Fail closed if the matching math grader is not installed.
    from mathruler.grader import extract_boxed_content, grade_answer
    return float(grade_answer(extract_boxed_content(text), answer))


def score(completions, labels):
    if len(completions) != len(labels):
        raise ValueError('completion/label cardinality mismatch')
    accuracy, formatting = [], []
    for text, answers in zip(completions, labels, strict=True):
        if len(answers) != 1:
            raise ValueError('Geo3K requires exactly one ground-truth answer')
        accuracy.append(answer_reward(text, str(answers[0])))
        formatting.append(format_reward(text))
    return accuracy, formatting

"""GSM8K RL-zero: plain prompts and a single exact numeric reward.

No external dependencies, model calls, format bonuses, or substring matching.
The same score_completion function is intended for training and evaluation.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
from fractions import Fraction

PROMPT_PREFIX = "Solve the following math problem."
PROMPT_SUFFIX = "Put the final numeric answer on its own last line as Answer: <number>."
_NUMBER = re.compile(r"[+-]?(?:(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?|\.[0-9]+)", re.ASCII)
_MARKER = re.compile(r"^\s*Answer\s*:", re.MULTILINE)
_LINE = re.compile(r"Answer: ([^\r\n]+)")


def numeric_value(text: str) -> Fraction | None:
    """Exact finite decimal/integer; reject units, expressions, NaN and infinity."""
    if not isinstance(text, str):
        return None
    value = text.strip()
    if len(value) > 128 or not _NUMBER.fullmatch(value):
        return None
    return Fraction(value.replace(",", ""))


def gold_answer(raw_answer: str) -> str:
    """Strip GSM8K's worked solution before creating the trainer's example."""
    if not isinstance(raw_answer, str) or raw_answer.count("####") != 1:
        raise ValueError("Expected exactly one GSM8K gold-answer delimiter")
    answer = raw_answer.split("####", 1)[1].strip()
    if numeric_value(answer) is None:
        raise ValueError("Gold answer is not a supported finite numeric value")
    return answer


def render_prompt(question: str) -> str:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be nonempty text")
    return f"{PROMPT_PREFIX}\n\n{question.strip()}\n\n{PROMPT_SUFFIX}\n"


def configure_plain_tokenizer(tokenizer, config):
    """The plain custom processor needs no chat template; do not synthesize one."""
    if (config.chat_template_path or config.chat_template or config.use_chat_template
            or config.rl.use_agentic_rollout
            or Path(config.dataset_processor_path).name != 'rlzero_correctness.py'):
        raise ValueError('Plain tokenizer hook requires the exact non-chat scientific recipe')
    if (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id) != (2, 1, 0):
        raise ValueError('Gemma special-token identities changed')


def score_completion(completion: str, gold: str) -> dict:
    target = numeric_value(gold)
    if target is None:
        raise ValueError("Invalid gold answer must not silently become zero reward")
    if not isinstance(completion, str):
        raise TypeError("Expected completion-only decoded text")
    lines = completion.strip().splitlines()
    marker_count = len(_MARKER.findall(completion))
    last = _LINE.fullmatch(lines[-1].strip()) if lines else None
    parsed = numeric_value(last.group(1)) if last else None
    extracted = marker_count == 1 and parsed is not None
    return {
        "reward": float(extracted and parsed == target),
        "correct": bool(extracted and parsed == target),
        "extraction_failed": not extracted,
        "format_valid": extracted,
        "extracted_answer": last.group(1).strip() if extracted else None,
    }


def correctness_reward(prompts, completions, answer, tmvp_config=None, **kwargs):
    """Pinned MaxText custom-reward ABI; golds are JSON singleton lists.

    Tunix must expand metadata along with completions. Reject misalignment
    instead of relying on zip truncation or guessing a broadcast order.
    """
    del tmvp_config, kwargs
    if not (len(prompts) == len(completions) == len(answer)):
        raise ValueError("Prompt/completion/gold batch lengths differ")
    rewards = []
    diagnostics = []
    for completion, encoded_gold in zip(completions, answer):
        labels = json.loads(encoded_gold)
        if not isinstance(labels, list) or len(labels) != 1 or not isinstance(labels[0], str):
            raise ValueError("Expected one numeric gold answer per completion")
        scored = score_completion(completion, labels[0])
        rewards.append(scored["reward"])
        diagnostics.append(dict(scored, completion=completion, gold=labels[0]))
    audit_path = os.environ.get("RLZERO_COMPLETIONS_LOG")
    if audit_path and os.environ.get("GRPO_WORKER") == "0":
        with Path(audit_path).open("a") as stream:
            for prompt, result in zip(prompts, diagnostics):
                stream.write(json.dumps(dict(result, prompt=prompt), ensure_ascii=False) + "\n")
        print("RLZERO_REWARD_AUDIT " + json.dumps({"samples": len(rewards),
            "correct": sum(rewards), "extraction_failures": sum(x['extraction_failed'] for x in diagnostics)}), flush=True)
    return rewards


def process_data(dataset_name, tokenizer, template, config, x):
    """Pinned trainer dataset hook: construct prompts from questions only.

    No apply_chat_template call; labels carry only the final number, never the
    worked solution. Tokenizer BOS/EOS handling is separately protocol-bound.
    """
    del dataset_name, tokenizer, template, config
    question = x["question"]
    return {"prompts": render_prompt(question), "question": question,
            "answer": json.dumps([gold_answer(x["answer"])])}

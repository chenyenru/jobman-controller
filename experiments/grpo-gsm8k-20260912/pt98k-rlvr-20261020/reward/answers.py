"""Central final-answer extraction and deterministic equivalence checking."""

from __future__ import annotations

import dataclasses
import math
import os
import re
import signal
import threading
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from itertools import permutations
from typing import Any


ANSWER_EXTRACTION_VERSION = "answers-v2-post-think-conclusion"


@dataclasses.dataclass(frozen=True)
class ParsedAnswer:
    raw: str | None
    normalized: str | None
    parse_success: bool
    method: str | None = None


def _balanced_braced_spans(
    text: str, command: str = r"\boxed",
) -> list[tuple[str, int, int]]:
    values: list[tuple[str, int, int]] = []
    start = 0
    while True:
        pos = text.find(command, start)
        if pos < 0:
            break
        cursor = pos + len(command)
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor >= len(text) or text[cursor] != "{":
            start = cursor
            continue
        depth = 0
        for end in range(cursor, len(text)):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
                if depth == 0:
                    values.append((text[cursor + 1 : end].strip(), pos, end + 1))
                    start = end + 1
                    break
        else:
            start = cursor + 1
    return values


def _balanced_braced_values(text: str, command: str = r"\boxed") -> list[str]:
    return [value for value, _, _ in _balanced_braced_spans(text, command)]


def _multi_boxed_final_values(text: str) -> list[str] | None:
    """Return sibling boxes in the final answer, without merging prior work.

    A model often boxes each member of a multi-part answer separately.  Walk
    backward from the last box only across presentation-only connectors.  This
    intentionally does not merge prose such as ``first ... then ...``, for
    which the ordinary last-box rule remains appropriate.
    """
    spans = _balanced_braced_spans(text)
    if len(spans) < 2:
        return None
    first = len(spans) - 1
    connector = re.compile(
        r"(?is)^(?:\s|[,;:&]|\\(?:quad|qquad|,|;|!|:)|"
        r"\\text\s*\{\s*(?:and|or)\s*\}|(?:and|or)|"
        r"\\[()[\]]|\$)+$"
    )
    while first > 0:
        between = text[spans[first - 1][2] : spans[first][1]]
        if len(between) > 128 or not connector.fullmatch(between):
            break
        first -= 1
    values = [value for value, _, _ in spans[first:]]
    return values if len(values) >= 2 else None


def _labeled_multi_boxed_final_values(text: str) -> list[str] | None:
    """Preserve labels such as ``f(2,2)=`` around separately boxed values."""
    markers = list(re.finditer(r"(?i)final\s+answer", text))
    region = text[markers[-1].end() :] if markers else text[-3000:]
    labeled: list[str] = []
    for value, start, _ in _balanced_braced_spans(region):
        prefix = region[max(0, start - 128) : start]
        match = re.search(
            r"([A-Za-z](?:_[A-Za-z0-9{}]+)?(?:\([^()\n]{1,96}\))?)\s*=\s*$",
            prefix,
        )
        if match:
            labeled.append(f"{match.group(1).strip()}={value}")
    return labeled if len(labeled) >= 2 else None


def normalize_answer(value: str | None) -> str | None:
    if value is None:
        return None
    out = str(value).strip()
    out = re.sub(r"^\$+|\$+$", "", out).strip()
    out = re.sub(r"^\\\[|\\\]$", "", out).strip()
    out = re.sub(r"^\\\(|\\\)$", "", out).strip()
    out = re.sub(r"^\\boxed\s*\{(.*)\}$", r"\1", out, flags=re.DOTALL).strip()
    # Join adjacent inline-math spans used for multi-part benchmark answers,
    # e.g. ``$\angle A=90$,$\angle B=90$``.
    out = re.sub(r"\$\s*,\s*\$", ",", out)
    out = out.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    out = out.replace(r"\leqslant", r"\leq").replace(r"\geqslant", r"\geq")
    out = out.replace(r"\left", "").replace(r"\right", "")
    # TeX negative thin-space after a comma unambiguously marks a thousands
    # separator. Handle it before stripping spacing commands so a value list
    # such as ``72,216,432`` is not collapsed into one large integer.
    out = out.replace(r",\!", "")
    out = re.sub(r"\\(?:[,!;:]|quad|qquad)", "", out)
    out = out.replace(r"\{", "{").replace(r"\}", "}")
    out = out.replace("−", "-").replace("–", "-").replace("∞", r"\infty")
    out = re.sub(r"\\text\s*\{\s*([^{}]*)\s*\}", r"\1", out)
    out = re.sub(r"\s+", "", out)
    # Canonicalize common compact TeX fractions such as ``\frac\pi2`` and
    # ``\frac12`` to the braced form used by most teacher trajectories.
    out = re.sub(
        r"\\frac(\\[A-Za-z]+|[A-Za-z0-9])([A-Za-z0-9])",
        r"\\frac{\1}{\2}",
        out,
    )
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+", out):
        out = out.replace(",", "")
    out = out.rstrip(".。")
    return out or None


def _conclusion_prose_value(raw: str) -> str | None:
    r"""Extract one explicitly emphasized value from a conclusion sentence.

    Polished solutions often end with prose such as ``the answer is **No**``
    or ``the value is \(9\)``.  Keeping the entire sentence makes an otherwise
    correct answer incomparable with a terse benchmark gold.  Refine only
    when there is exactly one emphasized span; multiple spans remain intact
    because they may encode a multi-part answer.
    """
    bold_spans = re.findall(r"\*\*([^*\n]{1,300})\*\*", raw)
    math_spans: list[str] = []
    math_spans.extend(re.findall(r"\\\[([\s\S]{1,600}?)\\\]", raw))
    math_spans.extend(re.findall(r"\\\(([^\n]{1,500}?)\\\)", raw))
    math_spans.extend(re.findall(r"(?<!\$)\$([^$\n]{1,500})\$(?!\$)", raw))
    if len(bold_spans) + len(math_spans) == 1:
        candidate = (bold_spans or math_spans)[0].strip()
        if candidate:
            # A lone math variable embedded in descriptive prose is commonly
            # just the subject (``all odd positive integers \(n\)``), not the
            # answer itself. Bold single-letter answers remain eligible.
            if not (
                math_spans
                and re.fullmatch(r"[A-Za-z]", normalize_answer(candidate) or "")
            ):
                # A raw answer consisting only of its math delimiters needs no
                # refinement and should keep its original extraction method.
                if normalize_answer(raw) != normalize_answer(candidate):
                    return candidate

    # A labelled conclusion often appends a justification to the answer on
    # the same line. Remove only strongly signalled explanatory suffixes; do
    # not split ordinary commas used by tuples or multi-part answers.
    for pattern in (
        r"(?is)^(.+?)(?:,|;)\s+(?:which|since|because|as\s+required|so\s+that)\b",
        r"(?is)^(.+?)[.!?]\s+(?:this|that|therefore|thus|hence|it)\b",
        r"(?is)^(.+?)\s+(?:is\s+the\s+requested|is\s+our\s+final)\b",
    ):
        match = re.match(pattern, raw.strip())
        if match and normalize_answer(match.group(1)):
            return match.group(1).strip()

    # If prose surrounds exactly one atomic mathematical value, that value is
    # the only unambiguous answer-bearing span. Multiple values remain intact
    # because selecting one would silently corrupt lists and derivations.
    atoms = re.findall(
        r"\\frac\s*\{[^{}]+\}\s*\{[^{}]+\}|"
        r"\\sqrt\s*\{[^{}]+\}|"
        r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:\\?%|%)?",
        raw,
    )
    if len(atoms) == 1 and re.search(r"[A-Za-z]", raw):
        candidate = atoms[0].strip()
        if normalize_answer(raw) != normalize_answer(candidate):
            return candidate
    return None


def _without_repeated_problem_domain(
    answer: str | None, problem: str | None,
) -> str | None:
    """Drop a simple domain bound repeated verbatim from the question.

    Some trajectories restate the question's domain as part of their answer,
    e.g. ``m >= 3 and m != 4`` when the question already says ``m >= 3``.
    Only simple one-variable inequality bounds are removable; equalities and
    exclusions remain answer content even if similar text occurs elsewhere.
    """
    if not answer or not problem:
        return answer
    parts = _split_top_level_commas(answer)
    if not parts or len(parts) < 2:
        return answer
    compact_problem = normalize_answer(problem) or ""
    domain_bound = re.compile(
        r"[A-Za-z](?:_[A-Za-z0-9{}]+)?"
        r"(?:\\geq|\\leq|>=|<=|>|<)"
        r"[+-]?(?:\d+(?:\.\d+)?|[A-Za-z])"
    )
    kept = [
        part for part in parts
        if not (domain_bound.fullmatch(part) and part in compact_problem)
    ]
    if kept and len(kept) < len(parts):
        return ",".join(kept)
    return answer


def _expanded_permutation_answer(
    answer: str | None, text: str, problem: str | None,
) -> str | None:
    """Expand a boxed tuple when the final answer explicitly says permutations."""
    if not answer or not re.search(r"(?i)find\s+all\s+triples", problem or ""):
        return answer
    if not re.search(r"(?i)and\s+(?:all\s+)?its\s+permutations", text[-1000:]):
        return answer
    match = re.fullmatch(r"\(([^()]*)\)", answer)
    if not match:
        return answer
    items = _split_top_level_commas(match.group(1))
    if not items or len(items) > 6:
        return answer
    expanded = list(dict.fromkeys(permutations(items)))
    return ",".join(f"({','.join(values)})" for values in expanded)


def extract_final_answer(
    text: str | None, *, problem: str | None = None,
) -> ParsedAnswer:
    if not text or not str(text).strip():
        return ParsedAnswer(None, None, False, None)

    def parsed(raw: str, method: str) -> ParsedAnswer:
        if method in {"label", "therefore", "last_line"}:
            concise = _conclusion_prose_value(raw)
            if concise is not None:
                raw = concise
                method = f"{method}+conclusion_value"
        normalized = normalize_answer(raw)
        expanded = _expanded_permutation_answer(normalized, value, problem)
        if expanded != normalized:
            return ParsedAnswer(expanded, expanded, True, f"{method}+permutations")
        reduced = _without_repeated_problem_domain(normalized, problem)
        if reduced != normalized:
            return ParsedAnswer(reduced, reduced, True, f"{method}+problem_domain")
        return ParsedAnswer(raw, normalized, True, method)

    value = str(text)
    if "</think>" in value:
        final_channel = value.rsplit("</think>", 1)[1].strip()
        if final_channel:
            final_parsed = extract_final_answer(final_channel, problem=problem)
            if final_parsed.parse_success:
                return dataclasses.replace(
                    final_parsed,
                    method=f"post_think+{final_parsed.method}",
                )
            # The text after a closed reasoning block is an explicit final
            # channel, so short textual answers such as ``No`` are valid even
            # without a numeric or TeX marker.
            if len(final_channel) <= 500:
                return parsed(final_channel, "post_think")
    labeled_multi_boxed = _labeled_multi_boxed_final_values(value)
    if labeled_multi_boxed:
        raw = ", ".join(labeled_multi_boxed)
        return parsed(raw, "labeled_multi_boxed")
    multi_boxed = _multi_boxed_final_values(value)
    if multi_boxed:
        raw = ", ".join(multi_boxed)
        return parsed(raw, "multi_boxed")
    boxed = _balanced_braced_values(value)
    if boxed:
        raw = boxed[-1]
        return parsed(raw, "last_boxed")
    boxed_plain = re.findall(r"(?i)\bboxed\s*\(([^()\n]+)\)", value)
    if boxed_plain:
        raw = boxed_plain[-1].strip()
        return parsed(raw, "boxed_parentheses")
    labelled = re.findall(
        r"(?im)(?:final\s+answer|answer)\s*(?:is\s*)?(?:=|:|-)?\s*([^\n]+)",
        value,
    )
    if labelled:
        raw = labelled[-1].strip().strip("*` ")
        return parsed(raw, "label")
    therefore = re.findall(r"(?im)(?:therefore|thus|hence)[,:]?\s+([^\n]+)", value)
    if therefore:
        raw = therefore[-1].strip().strip("*` ")
        if len(raw) <= 256:
            return parsed(raw, "therefore")
    lines = [line.strip().strip("*` ") for line in value.splitlines() if line.strip()]
    if lines:
        candidate = lines[-1]
        if len(candidate) <= 128 and re.search(r"\d|\\(?:frac|sqrt)|[{}()[\],±]", candidate):
            return parsed(candidate, "last_line")
    return ParsedAnswer(None, None, False, None)


def _fraction(value: str) -> Fraction | None:
    text = value
    frac = re.fullmatch(r"([+-]?)\\frac\{([^{}]+)\}\{([^{}]+)\}", text)
    if frac:
        try:
            return Fraction(frac.group(1) + frac.group(2)) / Fraction(frac.group(3))
        except (ValueError, ZeroDivisionError):
            return None
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        try:
            return Fraction(Decimal(text))
        except (InvalidOperation, ValueError, ZeroDivisionError):
            return None


def _collection(value: str) -> tuple[str, frozenset[str]] | None:
    if len(value) < 2 or value[0] not in "{[(" or value[-1] not in "}])":
        return None
    inner = value[1:-1]
    if not inner or not any(separator in inner for separator in (",", ";")):
        return None
    parts = [normalize_answer(part) or "" for part in re.split(r"[,;]", inner)]
    if any(not part for part in parts):
        return None
    kind = "set" if value[0] == "{" else "interval"
    return kind + value[0] + value[-1], frozenset(parts) if kind == "set" else frozenset({"|".join(parts)})


class _VerificationTimeout(BaseException):
    """Hard outer timeout not swallowed by math-verify's Exception handler."""


def _math_verify(predicted: str, reference: str) -> bool | None:
    try:
        from math_verify import parse, verify  # type: ignore
    except ImportError:
        return None
    try:
        # Parsed answers no longer include their original math delimiters. Wrapping
        # restores the unambiguous LaTeX context expected by math-verify.
        gold = parse(f"${reference}$")
        answer = parse(f"${predicted}$")
        if not gold or not answer:
            return None
        # math-verify's one-shot SIGALRM can be consumed by an unrelated
        # object's ``__del__`` while a streamed dataset is being collected.
        # Use a repeating outer alarm and disable its inner alarm so a single
        # pathological SymPy expression cannot wedge the entire build.
        if os.name == "posix" and threading.current_thread() is threading.main_thread():
            old_handler = signal.getsignal(signal.SIGALRM)
            old_timer = signal.getitimer(signal.ITIMER_REAL)

            def handler(signum, frame):  # type: ignore[no-untyped-def]
                raise _VerificationTimeout("math verification exceeded 5 seconds")

            signal.signal(signal.SIGALRM, handler)
            signal.setitimer(signal.ITIMER_REAL, 5.0, 5.0)
            try:
                return bool(verify(gold, answer, timeout_seconds=None))
            except _VerificationTimeout:
                return None
            finally:
                signal.setitimer(signal.ITIMER_REAL, *old_timer)
                signal.signal(signal.SIGALRM, old_handler)
        return bool(verify(gold, answer))
    except Exception:
        return None


def _sympy_equivalent(predicted: str, reference: str) -> bool | None:
    if len(predicted) > 256 or len(reference) > 256:
        return None
    try:
        import sympy  # type: ignore
        from sympy.parsing.sympy_parser import parse_expr  # type: ignore
    except ImportError:
        return None
    allowed = re.compile(r"^[0-9A-Za-z_+*/^().{}\\-]+$")
    if not allowed.fullmatch(predicted) or not allowed.fullmatch(reference):
        return None
    def convert(text: str) -> str:
        text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", text)
        text = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", text)
        return text.replace("^", "**")
    try:
        left = parse_expr(convert(predicted), evaluate=True)
        right = parse_expr(convert(reference), evaluate=True)
        return bool(sympy.simplify(left - right) == 0)
    except Exception:
        return None


def _percent_label(value: str) -> str | None:
    match = re.fullmatch(r"(.+?)(?:\\%|%|percent)", value, flags=re.IGNORECASE)
    return normalize_answer(match.group(1)) if match else None


_KNOWN_DISPLAY_UNITS = {
    "value", "values", "solution", "solutions", "way", "ways",
    "integer", "integers", "distinctinteger", "distinctintegers",
    "unit", "units", "squnit", "squnits", "squareunit", "squareunits",
    "cubicunit", "cubicunits", "sqcm", "squarecm", "squarecentimeter",
    "squarecentimeters", "squaremetre", "squaremetres", "squaremeter",
    "squaremeters", "cm", "centimeter", "centimeters", "metre", "metres",
    "meter", "meters", "ft", "foot", "feet", "inch", "inches",
    "dollar", "dollars", "cent", "cents",
}


def _presentational_unit_core(value: str, problem: str | None) -> str | None:
    match = re.fullmatch(r"(.+?)([A-Za-z]+)", value)
    if not match:
        return None
    core, suffix = match.group(1), match.group(2).casefold()
    if not re.search(r"\d|\\(?:frac|sqrt)", core):
        return None
    compact_problem = re.sub(r"[^a-z]", "", (problem or "").casefold())
    if suffix not in _KNOWN_DISPLAY_UNITS and suffix not in compact_problem:
        return None
    return normalize_answer(core)


def _split_top_level_commas(value: str) -> list[str] | None:
    parts: list[str] = []
    start = 0
    depth = 0
    index = 0
    while index < len(value):
        character = value[index]
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth = max(0, depth - 1)
        elif character == "," and depth == 0:
            parts.append(value[start:index])
            start = index + 1
        elif depth == 0:
            conjunction = re.match(r"(?i)(?:and|or)", value[index:])
            if conjunction:
                end = index + len(conjunction.group(0))
                before = value[index - 1] if index else ""
                after = value[end] if end < len(value) else ""
                # Avoid splitting the substring inside an ordinary word.
                if not (before.isalpha() and after.isalpha()):
                    parts.append(value[start:index])
                    start = end
                    index = end
                    continue
        index += 1
    if not parts:
        return None
    parts.append(value[start:])
    normalized = [normalize_answer(part) for part in parts]
    return [part for part in normalized if part] if all(normalized) else None


def _set_values(value: str) -> list[str] | None:
    candidate = value
    membership = re.fullmatch(r"[A-Za-z](?:_[A-Za-z0-9{}]+)?\\in(\{.*\})", value)
    if membership:
        candidate = membership.group(1)
    if len(candidate) < 2 or candidate[0] != "{" or candidate[-1] != "}":
        return None
    return _split_top_level_commas(candidate[1:-1])


def _assignment_values(value: str) -> list[str] | None:
    parts = _split_top_level_commas(value)
    if not parts:
        parts = [value]
    values: list[str] = []
    for part in parts:
        # Accept both ordinary variables (``a=1``) and evaluated function
        # labels (``d(6)=1/3``).  The labels are presentation metadata when
        # the gold answer supplies the corresponding ordered value list.
        match = re.fullmatch(
            r"(?:[A-Za-z](?:_(?:[A-Za-z0-9]+|\{\\?[A-Za-z0-9]+\}))?"
            r"(?:\([^()=]{1,96}\))?"
            r"|\\angle[A-Za-z0-9_{}]+)=(.+)",
            part,
        )
        if not match:
            return None
        values.append(match.group(1))
    return values


def _sequences_equivalent(left: list[str], right: list[str], *, unordered: bool = False) -> bool:
    if len(left) != len(right) or len(left) > 32:
        return False
    if not unordered:
        return all(answers_equivalent(a, b) for a, b in zip(left, right))
    remaining = list(right)
    for item in left:
        for index, candidate in enumerate(remaining):
            if answers_equivalent(item, candidate):
                del remaining[index]
                break
        else:
            return False
    return True


def _descriptive_count_values(value: str) -> list[str] | None:
    if not re.search(r"[A-Za-z]", value) or "=" in value:
        return None
    values = re.findall(r"[-+]?\d+(?:\.\d+)?", value)
    return values if values else None


def _solution_values(value: str) -> list[str] | None:
    tuple_assignment = re.fullmatch(r"\(([A-Za-z](?:,[A-Za-z])+)\)=\((.+)\)", value)
    if tuple_assignment:
        names = tuple_assignment.group(1).split(",")
        values = _split_top_level_commas(tuple_assignment.group(2))
        return values if values and len(values) == len(names) else None
    pieces = value.split("=")
    if len(pieces) >= 3 and all(re.fullmatch(r"[A-Za-z]", part) for part in pieces[:-1]):
        final = normalize_answer(pieces[-1])
        return [final] * (len(pieces) - 1) if final else None
    if len(value) >= 2 and value[0] == "(" and value[-1] == ")":
        return _split_top_level_commas(value[1:-1])
    return None


def _parameterized_unit_fraction_family(value: str) -> tuple[int, int] | None:
    """Recognize alpha-equivalent ``(k+1)/k`` bounded families."""
    fraction = re.search(r"\\frac\{([A-Za-z])\+1\}\{\1\}", value)
    if not fraction:
        return None
    variable = re.escape(fraction.group(1))
    bounds = re.search(rf"(\d+)\\leq{variable}\\leq(\d+)", value)
    if not bounds:
        return None
    return int(bounds.group(1)), int(bounds.group(2))


def _base_annotation(value: str, problem: str | None) -> str | None:
    """Remove an explicit base subscript when the prompt supplies that base."""
    match = re.fullmatch(r"([0-9A-Za-z]+)_\{?(\d+)\}?", value)
    if not match:
        return None
    base = match.group(2)
    if not re.search(rf"(?i)base\s*{re.escape(base)}\b", problem or ""):
        return None
    return match.group(1)


def _half_infinite_solution(value: str) -> tuple[str, str, bool] | None:
    """Canonicalize a one-sided inequality or half-infinite interval."""
    inequality = re.fullmatch(
        r"[A-Za-z](?:_[A-Za-z0-9{}]+)?(\\leq|\\geq|<|>)(.+)", value,
    )
    if inequality:
        operator, endpoint = inequality.groups()
        if operator in ("<", r"\leq"):
            return "upper", endpoint, operator == r"\leq"
        return "lower", endpoint, operator == r"\geq"
    if len(value) < 5 or value[0] not in "([" or value[-1] not in ")]":
        return None
    parts = _split_top_level_commas(value[1:-1])
    if not parts or len(parts) != 2:
        return None
    lower, upper = parts
    if lower == r"-\infty":
        return "upper", upper, value[-1] == "]"
    if upper == r"\infty":
        return "lower", lower, value[0] == "["
    return None


def _factor_list_product(value: str, problem: str | None) -> str | None:
    """Interpret a benchmark's comma-separated factors in function answers."""
    if not re.search(r"(?i)as\s+a\s+function\s+of|in\s+terms\s+of", problem or ""):
        return None
    parts = _split_top_level_commas(value)
    if not parts or len(parts) != 2:
        return None
    has_numeric_factor = any(_fraction(part) is not None for part in parts)
    has_symbolic_factor = any(re.search(r"[A-Za-z]|\\sqrt", part) for part in parts)
    if not (has_numeric_factor and has_symbolic_factor):
        return None
    return "".join(f"({part})" for part in parts)


def _explicit_or_alternatives(value: str | None) -> list[str] | None:
    """Split benchmark answers that explicitly list equivalent ``OR`` forms.

    Omni-MATH uses uppercase ``OR`` for alternate display forms. Lowercase
    ``or`` commonly enumerates distinct solutions and must remain one answer.
    A long uppercase list of definitions of the same function is likewise a
    solution family rather than a choice of notation.
    """
    if not value:
        return None
    parts = re.split(
        r"\\text\s*\{\s*OR\s*\}|(?<=\s)OR(?=\s)",
        str(value),
    )
    normalized = [normalize_answer(part) for part in parts]
    if len(parts) <= 1 or not all(normalized):
        return None
    function_names: list[str | None] = []
    for part in normalized:
        match = re.match(r"([A-Za-z])\([^)]*\)\s*(?:=|\\equiv)", part or "")
        function_names.append(match.group(1) if match else None)
    if len(parts) >= 3 and function_names[0] and len(set(function_names)) == 1:
        return None
    return [part for part in normalized if part]


def answers_equivalent(
    predicted: str | None, reference: str | None, *, problem: str | None = None,
) -> bool:
    pred_alternatives = _explicit_or_alternatives(predicted)
    ref_alternatives = _explicit_or_alternatives(reference)
    if pred_alternatives and any(
        answers_equivalent(item, reference, problem=problem) for item in pred_alternatives
    ):
        return True
    if ref_alternatives and any(
        answers_equivalent(predicted, item, problem=problem) for item in ref_alternatives
    ):
        return True
    pred = normalize_answer(predicted)
    ref = normalize_answer(reference)
    if pred is None or ref is None:
        return False
    if pred.casefold() == ref.casefold():
        return True
    pred_base, ref_base = _base_annotation(pred, problem), _base_annotation(ref, problem)
    if pred_base is not None and answers_equivalent(pred_base, ref, problem=problem):
        return True
    if ref_base is not None and answers_equivalent(pred, ref_base, problem=problem):
        return True
    pred_interval = _half_infinite_solution(pred)
    ref_interval = _half_infinite_solution(ref)
    if pred_interval and ref_interval:
        if (
            pred_interval[0] == ref_interval[0]
            and pred_interval[2] == ref_interval[2]
            and answers_equivalent(pred_interval[1], ref_interval[1])
        ):
            return True
    pred_solution, ref_solution = _solution_values(pred), _solution_values(ref)
    if pred_solution and ref_solution and _sequences_equivalent(pred_solution, ref_solution):
        return True
    pred_family = _parameterized_unit_fraction_family(pred)
    ref_family = _parameterized_unit_fraction_family(ref)
    if pred_family is not None and pred_family == ref_family:
        return True
    # In percentage questions, benchmark answers inconsistently treat the
    # percent sign as a display unit: e.g. `7` and `7\%` both mean seven
    # percent. Math-Verify still handles ratio semantics such as `0.07`.
    percent_question = bool(re.search(r"(?i)percent(?:age)?|\\%", problem or ""))
    pred_percent, ref_percent = _percent_label(pred), _percent_label(ref)
    if percent_question and ((pred_percent is None) != (ref_percent is None)):
        pred_core = pred_percent if pred_percent is not None else pred
        ref_core = ref_percent if ref_percent is not None else ref
        if answers_equivalent(pred_core, ref_core):
            return True
    pred_unit = _presentational_unit_core(pred, problem)
    ref_unit = _presentational_unit_core(ref, problem)
    if (pred_unit is None) != (ref_unit is None):
        pred_core = pred_unit if pred_unit is not None else pred
        ref_core = ref_unit if ref_unit is not None else ref
        if answers_equivalent(pred_core, ref_core):
            return True
    pred_parts, ref_parts = _split_top_level_commas(pred), _split_top_level_commas(ref)
    pred_product = _factor_list_product(pred, problem)
    ref_product = _factor_list_product(ref, problem)
    if pred_product is not None and answers_equivalent(pred_product, ref, problem=problem):
        return True
    if ref_product is not None and answers_equivalent(pred, ref_product, problem=problem):
        return True
    pred_set, ref_set = _set_values(pred), _set_values(ref)
    if pred_set and ref_parts and _sequences_equivalent(pred_set, ref_parts, unordered=True):
        return True
    if ref_set and pred_parts and _sequences_equivalent(pred_parts, ref_set, unordered=True):
        return True
    if pred_parts and ref_parts and _sequences_equivalent(pred_parts, ref_parts):
        return True
    pred_assignments, ref_assignments = _assignment_values(pred), _assignment_values(ref)
    if pred_assignments and ref_parts and not ref_assignments:
        if _sequences_equivalent(pred_assignments, ref_parts):
            return True
    if ref_assignments and pred_parts and not pred_assignments:
        if _sequences_equivalent(pred_parts, ref_assignments):
            return True
    if pred_assignments and not ref_parts:
        if all(answers_equivalent(value, ref) for value in pred_assignments):
            return True
    if ref_assignments and not pred_parts:
        if all(answers_equivalent(pred, value) for value in ref_assignments):
            return True
    unordered_answer = bool(re.search(
        r"(?i)all\s+(?:possible\s+)?values|possible\s+values|determine\s+all|find\s+all",
        problem or "",
    ))
    if unordered_answer and pred_parts and ref_parts:
        if _sequences_equivalent(pred_parts, ref_parts, unordered=True):
            return True
    count_answer = bool(re.search(r"(?i)how\s+many(?:\s+of\s+each)?", problem or ""))
    if count_answer:
        pred_descriptive = _descriptive_count_values(pred)
        ref_descriptive = _descriptive_count_values(ref)
        if pred_descriptive and ref_parts and not ref_descriptive and _sequences_equivalent(pred_descriptive, ref_parts):
            return True
        if ref_descriptive and pred_parts and not pred_descriptive and _sequences_equivalent(pred_parts, ref_descriptive):
            return True
    pred_fraction, ref_fraction = _fraction(pred), _fraction(ref)
    if pred_fraction is not None and ref_fraction is not None:
        return pred_fraction == ref_fraction
    pred_collection, ref_collection = _collection(pred), _collection(ref)
    if pred_collection is not None and ref_collection is not None:
        if pred_collection == ref_collection:
            return True
        # Different but potentially equivalent LaTeX spellings (notably
        # `\tfrac83` versus `\frac{8}{3}` in interval endpoints) must fall
        # through to math-verify instead of being rejected here.
    verified = _math_verify(pred, ref)
    if verified is not None:
        return verified
    symbolic = _sympy_equivalent(pred, ref)
    return bool(symbolic) if symbolic is not None else False


def verifier_uncertain(
    predicted: str | None, reference: str | None, *, known_mismatch: bool = False,
) -> bool:
    from difflib import SequenceMatcher
    pred = normalize_answer(predicted)
    ref = normalize_answer(reference)
    return bool(
        pred and ref and (known_mismatch or not answers_equivalent(pred, ref))
        and SequenceMatcher(None, pred, ref).ratio() >= 0.9
    )

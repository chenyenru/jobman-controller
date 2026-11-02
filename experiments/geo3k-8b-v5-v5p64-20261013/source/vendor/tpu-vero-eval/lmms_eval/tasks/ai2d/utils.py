import re

from lmms_eval.filters.extraction import ExtendedRegexFilter
from lmms_eval.filters.transformation import MapFilter

from lmms_eval.tasks._task_utils.answer_parsing import (
    extract_answer_from_response as parse_final_answer,
)

from math_verify import parse as math_verify_parse
from math_verify.parser import StringExtractionConfig

EXTRACT_ANSWER_PROMPT = """**Task**: Extract only the **final answer** from a model’s response.

**Instructions**:

* Output only the extracted answer—no explanations or reasoning.
* If there is no model response, leave it empty.

**Output Format**:

{
  "extracted_answer": "<string>"
}

**Guidelines**:

* **Numbers**: Use digits and a decimal point only.

  * Strip `%`, `$`, and commas.
  * Examples:

    * `"The answer is 83%."` → `"83"`
    * `"Revenue per visit in Q4 '12 is 0.27$."` → `"0.27"`
    * `"The total was 3,280."` → `"3280"`
    * `"The answer is **22,500**."` → `"22500"`

* **Multiple choice**: If the model’s final answer is a letter option, return just the letter.

  * Example: `"the answer is A. left"` → `"A"`
  * Example: `"the answer is A. E"` → `"A"`

**Example**:

* Response: `The letter of the subplot where all bars are above 35 is b.`

{
  "extracted_answer": "b"
}

**Your Turn**:
* Response: <|response|>\n"""

def extract_answer_from_response(response, max_tokens=512):
    return parse_final_answer(
        response,
        max_tokens=max_tokens,
        prompt_template=EXTRACT_ANSWER_PROMPT,
    )

def _extract_choice_with_math_verify(text, num_choices):
    if not (math_verify_parse and StringExtractionConfig):
        return ""
    if not isinstance(text, str):
        return ""
    if not isinstance(num_choices, int) or num_choices <= 0:
        return ""
    options = tuple(chr(ord("A") + i) for i in range(num_choices))
    try:
        parsed = math_verify_parse(text, extraction_config=[StringExtractionConfig(strings=options)])
    except Exception:
        parsed = None
    if parsed:
        parsed_choice = str(parsed[0]).strip()
        if parsed_choice:
            parsed_choice = parsed_choice.upper()
            if parsed_choice in options:
                return parsed_choice
    return ""


def ai2d_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    question, choices = doc["question"], doc["options"]
    len_choices = len(choices)
    post_prompt = lmms_eval_specific_kwargs["post_prompt"]
    pre_prompt = lmms_eval_specific_kwargs["pre_prompt"]
    if lmms_eval_specific_kwargs["prompt_format"] == "mcq":
        options = [chr(ord("A") + i) for i in range(len_choices)]
        choices_str = "\n".join([f"{option}. {choice}" for option, choice in zip(options, choices)])
        return f"{pre_prompt}{question}\n{choices_str}{post_prompt}"
    elif lmms_eval_specific_kwargs["prompt_format"] == "qa":
        options = "\n".join(choices)
        return f"{pre_prompt}{question}{options}{post_prompt}"
    elif lmms_eval_specific_kwargs["prompt_format"] == "mcq_xcomposer":
        options = [chr(ord("A") + i) for i in range(len_choices)]
        choices_str = " ".join([f"{option}. {choice}" for option, choice in zip(options, choices)])
        return f"{pre_prompt}{question}\nContext: N/A\n{choices_str}{post_prompt}"
    else:
        raise ValueError(f"Unknown prompt format: {lmms_eval_specific_kwargs['prompt_format']}")


def ai2d_doc_to_visual(doc):
    return [doc["image"].convert("RGB")]

# def ai2d_doc_to_target(doc, model_specific_target_kwargs):
#     if model_specific_target_kwargs == "mcq":
#         len_choices = len(doc["options"])
#         options = [chr(ord("A") + i) for i in range(len_choices)]
#         return options[int(doc["answer"])]
#     elif model_specific_target_kwargs == "qa":
#         return doc["options"][int(doc["answer"])]

def ai2d_doc_to_target(doc, model_specific_target_kwargs):
    len_choices = len(doc["options"])
    options = [chr(ord("A") + i) for i in range(len_choices)]
    correct_option = options[int(doc["answer"])]
    correct_answer_text = doc["options"][int(doc["answer"])]
    return [correct_option, correct_answer_text, f"{correct_option}. {correct_answer_text}"]
    # if model_specific_target_kwargs == "mcq":
    #     len_choices = len(doc["options"])
    #     options = [chr(ord("A") + i) for i in range(len_choices)]
    #     return options[int(doc["answer"])]
    # elif model_specific_target_kwargs == "qa":
    #     return doc["options"][int(doc["answer"])]

class MultiChoiceRegexFilter(ExtendedRegexFilter):
    def __init__(self, *args, **kwargs):
        """
        regex_pattern: The basic regex pattern to use. If fails to match, we will use the customized match procedure
                        - step 1 : We parse the choices between ([A-Z])s then try to find these choices in the response.
                        - step 2 : We parse the choice with regex :[\s]*([A-?]), where ? varies by number of choices.
        group_select: Selects the (group_select)th match from the findall result.
        ignore_case: Ignores the case during step 1 matching
        ignore_punctuation: Remove the punctuation during step 1 matching
        regexes_to_ignore: Remove these regexes during step 1 matching
        """
        super().__init__(*args, **kwargs)

    def apply(self, resps, docs):
        # here, we assume we have a list, in which each element is
        # a list of model responses for some particular input/target pair.
        # so we process each of these (same input/target response sets)
        # independently (and keep them a list.)

        filtered_resps = []

        for r, doc in zip(resps, docs):
            choices = doc.get("options") or doc.get("choices")
            num_choices = len(choices) if isinstance(choices, (list, tuple)) else 0
            # Regex to directly extract the option letter from the model response
            option_letter_regex = re.compile(r"^\s*([A-Z])\.")
            answer_tag_regex = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)

            # Process each response
            filtered = []
            for resp in r:
                processed_resp = resp

                tag_matches = answer_tag_regex.findall(resp)
                if tag_matches:
                    for candidate in reversed(tag_matches):
                        stripped_candidate = candidate.strip()
                        if stripped_candidate:
                            processed_resp = stripped_candidate
                            break
                    else:
                        processed_resp = tag_matches[-1].strip()

                parsed_choice = _extract_choice_with_math_verify(processed_resp, num_choices)
                if parsed_choice:
                    filtered.append(parsed_choice)
                    continue

                # Try to match the option letter at the start of the response
                match = option_letter_regex.match(processed_resp)
                if match:
                    # If a match is found, append the matched letter
                    filtered.append(match.group(1))
                else:
                    # If no match, return the processed response
                    filtered.append(processed_resp)

            # Assuming we need the first response that matches or the original response
            filtered_resps.append(filtered[0])

        return filtered_resps

class MultiChoiceRegexFilterCoT(ExtendedRegexFilter):
    def __init__(self, *args, **kwargs):
        """
        regex_pattern: The basic regex pattern to use. If fails to match, we will use the customized match procedure
                        - step 1 : We parse the choices between ([A-Z])s then try to find these choices in the response.
                        - step 2 : We parse the choice with regex :[\s]*([A-?]), where ? varies by number of choices.
        group_select: Selects the (group_select)th match from the findall result.
        ignore_case: Ignores the case during step 1 matching
        ignore_punctuation: Remove the punctuation during step 1 matching
        regexes_to_ignore: Remove these regexes during step 1 matching
        """
        super().__init__(*args, **kwargs)

    def apply(self, resps, docs):
        # here, we assume we have a list, in which each element is
        # a list of model responses for some particular input/target pair.
        # so we process each of these (same input/target response sets)
        # independently (and keep them a list.)

        filtered_resps = []

        for r, doc in zip(resps, docs):
            choices = doc.get("options") or doc.get("choices")
            num_choices = len(choices) if isinstance(choices, (list, tuple)) else 0
            # Regex to directly extract the option letter from the model response
            option_letter_regex = re.compile(r"^\s*([A-Z])\.")

            # Process each response
            filtered = []
            for resp in r:
                resp = extract_answer_from_response(resp)
                parsed_choice = _extract_choice_with_math_verify(resp, num_choices)
                if parsed_choice:
                    filtered.append(parsed_choice)
                    continue

                # Try to match the option letter at the start of the response
                match = option_letter_regex.match(resp)
                if match:
                    # If a match is found, append the matched letter
                    filtered.append(match.group(1))
                else:
                    # If no match, return the original response
                    filtered.append(resp)

            # Assuming we need the first response that matches or the original response
            filtered_resps.append(filtered[0])

        return filtered_resps

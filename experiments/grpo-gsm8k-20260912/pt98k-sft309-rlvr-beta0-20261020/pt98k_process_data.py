"""MaxText `dataset_processor_path` for the PostTraining9.8k RLVR continuations: the SFT's prompt, verbatim.

Each parquet row (build_data.py, already in RL step order) becomes the prompt the SFT trained on:
  <bos><|turn>user\\n{question}<turn|>\\n<|turn>model\\n
i.e. the SFT chat template (worker/chat-template.jinja, identical to gemma4_26b_gsm8k_sft_chat_template.json) with the
generation prompt, the question verbatim and no system prompt. The reward functions get the row's reference_answer,
unboxed canonical_final_answer and question; row_index and rl_step let the entry check that every RL step trains exactly its SFT update's 32 rows.
"""
import json

PREFIX, SUFFIX = '<bos><|turn>user\n', '<turn|>\n<|turn>model\n'


def render(question):
  return PREFIX + question + SUFFIX


def process_data(dataset_name, model_tokenizer, template_config, tmvp_config, x):
  del dataset_name, template_config, tmvp_config

  def text(value):
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)
  question = text(x['question'])
  prompt = render(question)
  rendered = model_tokenizer.apply_chat_template([{'role': 'user', 'content': question}], tokenize=False,
                                                 add_generation_prompt=True)
  if rendered != prompt:  # the tokenizer must carry the SFT template (chat_template_path), not another one
    raise ValueError('chat template does not render the SFT prompt')
  reference = text(x['reference_answer'])
  canonical = text(x['canonical_final_answer'])
  if canonical.startswith('\\boxed{') and canonical.endswith('}'):
    canonical = canonical[len('\\boxed{'):-1]
  return {
      'prompts': prompt,
      'question': question,
      'answer': json.dumps([reference, reference]),  # MaxText's default field; the pt98k rewards read reference_answer
      'reference_answer': reference,
      'canonical_answer': canonical,
      # strings, like every other non-token field the GSM8K runs carried through tunix's batch handling
      'row_index': str(int(x['row_index'])),
      'rl_step': str(int(x['rl_step'])),
  }

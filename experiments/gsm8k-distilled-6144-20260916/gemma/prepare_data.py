import hashlib
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "recipe.json").read_text())
source, assets, output = map(Path, sys.argv[1:])
source_bytes = source.read_bytes()
assert hashlib.sha256(source_bytes).hexdigest() == CFG["dataset_sha256"]
rows = json.loads(source_bytes)
assert len(rows) == CFG["source_rows"]
assert len({row["id"] for row in rows}) == len(rows)
assert all(isinstance(row["problem"], str) and row["problem"].strip() for row in rows)
assert all(isinstance(row["reasoning_solution"], str) and row["reasoning_solution"].strip() for row in rows)
assert sum(bool(row["boxed_answer_success"]) for row in rows) == 6926

tokenizer = AutoTokenizer.from_pretrained(assets, local_files_only=True)
tokenizer.chat_template = (ROOT / "chat_template.jinja").read_text()
output.mkdir(parents=True, exist_ok=False)
tokenizer.save_pretrained(output / "tokenizer")

lengths = []
train_path = output / "train.jsonl"
training_rows = rows + [rows[0]]
with train_path.open("x") as stream:
  for row in training_rows:
    item = {"question": row["problem"], "answer": row["reasoning_solution"]}
    messages = [
        {"role": "user", "content": item["question"]},
        {"role": "assistant", "content": item["answer"]},
    ]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    prompt = tokenizer.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True)
    assert rendered.startswith(prompt)
    assert item["answer"] in rendered, "Chat template removed synthetic reasoning"
    token_ids = tokenizer.encode(rendered, add_special_tokens=False)
    assert token_ids and max(token_ids) < 262144
    if len(token_ids) > CFG["max_length"]:
        raise ValueError(f"Refusing truncated synthetic CoT: {row['id']} has {len(token_ids)} tokens")
    lengths.append(len(token_ids))
    stream.write(json.dumps(item, ensure_ascii=False) + "\n")

manifest = {
    "dataset": CFG["dataset"],
    "dataset_revision": CFG["dataset_revision"],
    "source_sha256": CFG["dataset_sha256"],
    "source_rows": len(rows),
    "training_rows": len(training_rows),
    "batch_padding_duplicates": 1,
    "successful_rows": 6926,
    "flagged_unsuccessful_rows_included": 529,
    "train_jsonl_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
    "min_tokens": min(lengths),
    "mean_tokens": sum(lengths) / len(lengths),
    "max_tokens": max(lengths),
    "rows_over_max_length": sum(length > CFG["max_length"] for length in lengths),
    "max_length": CFG["max_length"],
    "long_example_policy": CFG["long_example_policy"],
}
(output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print((output / "manifest.json").read_text(), flush=True)

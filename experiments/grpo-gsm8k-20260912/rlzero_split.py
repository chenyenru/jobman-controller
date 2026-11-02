"""Pure deterministic GSM8K split planning; does not load data or launch work."""
import hashlib
import json

DATASET_REVISION = "e53f048856ff4f594e959d75785d2c2d37b678ee"


def split_indices(size, holdout_size=256, seed=42):
    if type(size) is not int or type(holdout_size) is not int or not 0 < holdout_size < size:
        raise ValueError("Holdout must be nonempty and smaller than the training split")
    ranked = sorted(range(size), key=lambda i: (
        hashlib.sha256(f"gsm8k-holdout-v1:{seed}:{i}".encode()).hexdigest(), i))
    held = set(ranked[:holdout_size])
    return ([i for i in range(size) if i not in held], sorted(held))


def build_split_manifest(rows, revision, holdout_size=256, seed=42):
    if revision != DATASET_REVISION:
        raise ValueError("Dataset revision differs from the pinned protocol")
    train, held = split_indices(len(rows), holdout_size, seed)
    def question(row):
        text = row["question"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Invalid question")
        return " ".join(text.split())
    if {question(rows[i]) for i in train} & {question(rows[i]) for i in held}:
        raise ValueError("Duplicate questions cross the train/holdout boundary")
    def digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                         separators=(",", ":")).encode()).hexdigest()
    # Hash original records for provenance; no worked solutions are copied into
    # this manifest or into model prompts by the separate dataset processor.
    hashes = [digest({"question": r["question"], "answer": r["answer"]}) for r in rows]
    return {"schema_version": 1, "dataset": "openai/gsm8k", "subset": "main",
            "source_split": "train", "dataset_revision": revision,
            "selection_algorithm": "sha256-row-index-v1", "selection_seed": seed,
            "source_count": len(rows), "source_rows_sha256": digest(hashes),
            "train_indices": train, "holdout_indices": held,
            "row_sha256": hashes, "samples_per_holdout_question": 8,
            "max_prompt_tokens": 512, "max_new_tokens": 2048,
            "max_total_tokens": 2560}

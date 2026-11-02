"""Measure the exact PostTraining8.8K rendered-prompt maximum locally.

This downloads only the pinned public tokenizer from Hugging Face. It performs
no Google Cloud Storage operation and emits no credentials.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoTokenizer

from posttraining.rlvr import full_mixture as full


DATA = Path(
    "/home/rebecca/repo/AfterPretraining/data/publish/posttraining_8_8k/"
    "stage/train-00000-of-00001.parquet"
)
TOKENIZER = Path(
    "/home/rebecca/controller/four-experiments-20260905/"
    "rlvr-tokenizer-6ff857587e040d6d523a3d5f3a56e918f5401d66"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    if file_sha256(DATA) != full.TRAIN_SHA256:
        raise RuntimeError("local training parquet differs from the pinned dataset")
    info = HfApi().model_info(full.TOKENIZER_ID, revision=full.TOKENIZER_REVISION, token=False)
    if info.sha != full.TOKENIZER_REVISION:
        raise RuntimeError("Hugging Face returned a different tokenizer revision")
    snapshot_download(
        repo_id=full.TOKENIZER_ID,
        revision=full.TOKENIZER_REVISION,
        local_dir=TOKENIZER,
        token=False,
        allow_patterns=[
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab.json",
            "merges.txt",
            "tokenizer.model",
            "chat_template.jinja",
        ],
    )
    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER, local_files_only=True, use_fast=True, trust_remote_code=False,
        padding_side="left",
    )
    rows = pq.read_table(
        DATA, columns=["dataset", "id", "problem", "reference_answer"]
    ).to_pylist()
    scheduled, manifest = full.schedule(rows, seed=34521)
    prompts = [
        tokenizer.apply_chat_template(
            [
                {
                    "role": "system",
                    "content": (
                        "Solve the mathematics problem carefully. Show your reasoning, then put "
                        "only the final answer in \\boxed{...} at the end."
                    ),
                },
                {"role": "user", "content": str(row["problem"])},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for row in scheduled
    ]
    lengths = [
        len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        for prompt in prompts
    ]
    result = {
        "status": "MEASURED",
        "tokenizer_id": full.TOKENIZER_ID,
        "tokenizer_revision": full.TOKENIZER_REVISION,
        "dataset_revision": full.DATASET_REVISION,
        "train_sha256": full.TRAIN_SHA256,
        "schedule_order_sha256": manifest["order_sha256"],
        "rendered_prompt_sha256": hashlib.sha256(full.canonical(prompts)).hexdigest(),
        "prompt_length_min": min(lengths),
        "prompt_length_max": max(lengths),
        "scheduled_rows": len(scheduled),
    }
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Create immutable, solution-free GSM8K protocol artifacts from pinned data."""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from rlzero_correctness import gold_answer, render_prompt
from rlzero_split import DATASET_REVISION, build_split_manifest

SOURCE_SHA256 = "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = Path(hf_hub_download("openai/gsm8k", "main/train-00000-of-00001.parquet",
                                 repo_type="dataset", revision=DATASET_REVISION))
    if sha(source.read_bytes()) != SOURCE_SHA256:
        raise ValueError("Pinned parquet checksum mismatch")
    rows = pq.read_table(source).to_pylist()
    manifest = build_split_manifest(rows, DATASET_REVISION)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    artifacts = {}
    for split, index_key in (("train", "train_indices"), ("holdout", "holdout_indices")):
        records = []
        for index in manifest[index_key]:
            row = rows[index]
            prompt = render_prompt(row["question"])
            ids = tokenizer.encode(prompt, add_special_tokens=True).ids
            if not ids or ids[0] != 2 or ids.count(2) != 1 or 1 in ids:
                raise ValueError(f"Unexpected prompt special tokens at source row {index}")
            records.append({"source_row": index, "question": row["question"],
                            "answer": "#### " + gold_answer(row["answer"]),
                            "prompt": prompt, "prompt_tokens": len(ids)})
        overlength = [r["source_row"] for r in records if r["prompt_tokens"] > 512]
        manifest[split + "_audit"] = {"count": len(records),
            "max_prompt_tokens": max(r["prompt_tokens"] for r in records),
            "overlength_source_rows": overlength, "rows_filtered": 0}
        artifacts[split + ".jsonl"] = "".join(json.dumps(r, ensure_ascii=False,
            sort_keys=True) + "\n" for r in records).encode()
    manifest["source_parquet_sha256"] = SOURCE_SHA256
    manifest["tokenizer_sha256"] = sha(args.tokenizer.read_bytes())
    manifest["tokenization"] = {"add_special_tokens": True, "bos_token_id": 2,
                                "eos_token_id": 1, "pad_token_id": 0}
    manifest["artifact_sha256"] = {name: sha(data) for name, data in artifacts.items()}
    manifest["length_gate_passed"] = not any(manifest[s + "_audit"]["overlength_source_rows"]
                                               for s in ("train", "holdout"))
    artifacts["split-manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    # Create once. An identical rerun is safe; never overwrite different evidence.
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in artifacts.items():
        target = args.output / name
        if target.exists():
            if target.read_bytes() != data:
                raise ValueError(f"Refusing to overwrite differing artifact: {target}")
        else:
            with target.open("xb") as stream:
                stream.write(data)
    print(json.dumps({"manifest": str(args.output / "split-manifest.json"),
        "manifest_sha256": sha(artifacts["split-manifest.json"]),
        "train": manifest["train_audit"], "holdout": manifest["holdout_audit"],
        "length_gate_passed": manifest["length_gate_passed"]}, indent=2))
    return 0 if manifest["length_gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

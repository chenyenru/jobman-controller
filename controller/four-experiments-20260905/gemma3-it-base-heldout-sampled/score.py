"""Score generated final answers against a verified canonical source split."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from data.answers import answers_equivalent, extract_final_answer


EXPECTED_VALIDATION_LOGICAL_SHA256 = "0c7e3bba2e196aaad637d963f547a03522d0ada18bb85118f74bb9905a2ba41c"
EXPECTED_ROWS = 445
SCORING_VERSION = "posttraining8k-answer-equivalence-v1"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-parquet", type=Path, required=True)
    parser.add_argument("--generations-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-split", default="validation")
    parser.add_argument("--expected-rows", type=int, default=EXPECTED_ROWS)
    parser.add_argument(
        "--expected-logical-sha256", default=EXPECTED_VALIDATION_LOGICAL_SHA256
    )
    parser.add_argument("--source-label", default="validation")
    parser.add_argument(
        "--dataset-filter",
        help="Score only this complete dataset slice; extra validation generations are ignored.",
    )
    return parser


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value: dict[str, Any]) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            row_id = str(row["id"])
            if row_id in output:
                raise RuntimeError(f"duplicate generation ID at line {line_number}: {row_id}")
            output[row_id] = row
    return output


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    validation_sha = sha256_file(args.validation_parquet)
    source_rows = pq.read_table(
        args.validation_parquet,
        columns=["id", "dataset", "problem", "reference_answer", "split"],
    ).to_pylist()
    if args.expected_rows < 1:
        raise RuntimeError("expected-rows must be positive")
    if len(source_rows) != args.expected_rows or any(
        row["split"] != args.expected_split for row in source_rows
    ):
        raise RuntimeError(
            f"expected exactly {args.expected_rows} canonical {args.expected_split} rows"
        )
    logical_payload = json.dumps(
        source_rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    validation_logical_sha = hashlib.sha256(logical_payload).hexdigest()
    if validation_logical_sha != args.expected_logical_sha256:
        raise RuntimeError("source logical-content hash mismatch")
    generations = load_jsonl(args.generations_jsonl)
    source_ids = {str(row["id"]) for row in source_rows}
    if args.dataset_filter:
        target_rows = [row for row in source_rows if str(row["dataset"]) == args.dataset_filter]
        if not target_rows:
            raise RuntimeError(f"dataset filter matched no validation rows: {args.dataset_filter}")
        target_ids = {str(row["id"]) for row in target_rows}
        missing = sorted(target_ids - set(generations))
        extra = sorted(set(generations) - source_ids)
        if missing or extra:
            raise RuntimeError(
                f"filtered generation ID mismatch: missing={missing[:3]} extra={extra[:3]}"
            )
    else:
        target_rows = source_rows
        if set(generations) != source_ids:
            missing = sorted(source_ids - set(generations))
            extra = sorted(set(generations) - source_ids)
            raise RuntimeError(f"generation ID mismatch: missing={missing[:3]} extra={extra[:3]}")

    scored: list[dict[str, Any]] = []
    for source in target_rows:
        row_id = str(source["id"])
        generation = generations[row_id]
        response = str(generation.get("response") or "")
        problem = str(source["problem"])
        gold = str(source["reference_answer"])
        parsed = extract_final_answer(response, problem=problem)
        correct = bool(
            parsed.parse_success
            and parsed.normalized
            and answers_equivalent(parsed.normalized, gold, problem=problem)
        )
        scored.append(
            {
                "id": row_id,
                "dataset": str(source["dataset"]),
                "problem": problem,
                "gold_answer": gold,
                "response": response,
                "extracted_answer": parsed.raw,
                "normalized_answer": parsed.normalized,
                "parse_success": parsed.parse_success,
                "parse_method": parsed.method,
                "answer_correct": correct,
                "finish_reason": generation.get("finish_reason"),
                "generated_token_count": int(generation.get("generated_token_count") or 0),
            }
        )

    by_dataset: dict[str, dict[str, Any]] = {}
    for dataset in sorted({row["dataset"] for row in scored}):
        subset = [row for row in scored if row["dataset"] == dataset]
        correct = sum(bool(row["answer_correct"]) for row in subset)
        parsed = sum(bool(row["parse_success"]) for row in subset)
        by_dataset[dataset] = {
            "total": len(subset),
            "correct": correct,
            "accuracy": correct / len(subset),
            "parsed": parsed,
            "parse_rate": parsed / len(subset),
        }
    total_correct = sum(bool(row["answer_correct"]) for row in scored)
    total_parsed = sum(bool(row["parse_success"]) for row in scored)
    finish_reasons = collections.Counter(str(row["finish_reason"]) for row in scored)
    summary: dict[str, Any] = {
        "version": 1,
        "scoring_version": SCORING_VERSION,
        "validation_parquet_sha256": validation_sha,
        "validation_logical_sha256": validation_logical_sha,
        "generations_sha256": sha256_file(args.generations_jsonl),
        "dataset_filter": args.dataset_filter,
        "total": len(scored),
        "correct": total_correct,
        "accuracy": total_correct / len(scored),
        "parsed": total_parsed,
        "parse_rate": total_parsed / len(scored),
        "finish_reason_counts": dict(sorted(finish_reasons.items())),
        "by_dataset": by_dataset,
    }
    if args.source_label != "validation" or args.expected_split != "validation":
        summary["source_label"] = args.source_label
        summary["source_split"] = args.expected_split
    summary["manifest_sha256"] = canonical_hash(summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(scored), args.output_dir / "scored.parquet", compression="zstd")
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

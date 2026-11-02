#!/usr/bin/env python3
"""Merge per-host data-parallel shard outputs from a multi-host TPU eval run.

The SHARDED launcher (`examples/eval_qwen3vl_tpu.sh` with `SHARDED=1`) runs an
INDEPENDENT lmms-eval process on each of the 8 hosts, each over a disjoint
1/8 stride of every task's dataset (`LMMS_DP_RANK`/`LMMS_DP_SIZE`, see
`lmms_eval/evaluator.py`). There is no cross-host gather, so every host writes
its own `<ts>_samples_<task>.jsonl` under `<run>/<hostname>/`. This script
recombines them into the global per-task metrics.

All ChartQA-style metrics here are per-sample scores aggregated by a simple
`mean` over documents, which is order-independent and shard-composable: the
global mean is just the mean over the concatenation of every shard's
per-sample scores. We therefore re-aggregate by reading each sample's stored
metric values across all hosts.

Usage:
    python tools/merge_shards.py <run_dir>
where <run_dir> contains one subdirectory per host (e.g. t1v-...-w-0/ ...).
Exits non-zero if no shard samples are found.
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone


def _iter_sample_files(run_dir: str):
    # Each host writes to <run>/<hostname>/<ts>_samples_<task>.jsonl
    yield from glob.glob(os.path.join(run_dir, "*", "*_samples_*.jsonl"))


def _task_of(path: str) -> str:
    m = re.search(r"_samples_(.+)\.jsonl$", os.path.basename(path))
    return m.group(1) if m else os.path.basename(path)


def _metric_values(sample: dict):
    """Yield (metric_name, numeric_value) pairs from a logged sample.

    Most tasks surface per-sample scores as top-level numbers. A few tasks log a
    richer dict under the metric name; for those, pull only the canonical score
    field and ignore metadata such as predictions or categories.
    """
    # Bookkeeping fields surfaced on each sample that are numeric but are NOT
    # task metrics (lmms-eval's evaluation tracker adds turn/message_index for
    # multi-turn tasks). Exclude them so they don't get averaged as "metrics".
    skip = {
        "doc_id", "idx", "doc_hash", "prompt_hash", "target_hash",
        "turn", "message_index", "round", "category", "split_idx",
    }
    for k, v in sample.items():
        if k in skip:
            continue
        if isinstance(v, bool):
            yield k, float(v)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            yield k, float(v)

    cv_bench = sample.get("cv_bench_acc")
    if isinstance(cv_bench, dict) and isinstance(cv_bench.get("is_correct"), bool):
        yield "cv_bench_acc", 1.0 if cv_bench["is_correct"] else 0.0

    for metric in (
        "vstar_direct_attributes_acc",
        "vstar_relative_position_acc",
        "vstar_overall_acc",
    ):
        value = sample.get(metric)
        if not isinstance(value, dict):
            continue
        score = value.get("score")
        if isinstance(score, bool):
            yield metric, float(score)
        elif isinstance(score, (int, float)) and not isinstance(score, bool):
            yield metric, float(score)


def _format_hms(seconds: float | int | None) -> str | None:
    if seconds is None:
        return None
    millis = int(round((float(seconds) - int(float(seconds))) * 1000))
    whole = int(float(seconds))
    if millis == 1000:
        whole += 1
        millis = 0
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    if millis:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _parse_run_timestamp(run_dir: str) -> float | None:
    # Run names usually end in YYYYMMDDTHHMMSSZ. This is stable even when the
    # filesystem does not expose birth time to Python.
    m = re.search(r"(\d{8}T\d{6}Z)$", os.path.basename(os.path.normpath(run_dir)))
    if not m:
        return None
    dt = datetime.strptime(m.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _run_start_timestamp(run_dir: str) -> float | None:
    stat = os.stat(run_dir)
    birth_time = getattr(stat, "st_birthtime", None)
    if birth_time and birth_time > 0:
        return float(birth_time)
    return _parse_run_timestamp(run_dir)


def _parse_log_timestamp(value: str) -> float:
    dt = datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%f%z")
    return dt.timestamp()


def _parse_tqdm_elapsed(value: str) -> int:
    parts = [int(p) for p in value.split(":")]
    if len(parts) == 2:
        minutes, seconds = parts
        return minutes * 60 + seconds
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return hours * 3600 + minutes * 60 + seconds
    raise ValueError(value)


def _build_timing(run_dir: str, write_time: float) -> dict:
    start_time = _run_start_timestamp(run_dir)
    generate_starts: list[float] = []
    inference_times: list[int] = []

    for log_path in glob.glob(os.path.join(run_dir, "*", "run.log")):
        try:
            with open(log_path, errors="replace") as fh:
                text = fh.read()
        except OSError:
            continue

        for match in re.finditer(
            r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+[+-]\d{4}) "
            r"\| evaluate \| INFO - Running generate_until requests",
            text,
        ):
            generate_starts.append(_parse_log_timestamp(match.group(1)))

        for match in re.finditer(
            r"Processed prompts:\s+100%.*?\[((?:\d+:)?\d+:\d{2})<00:00",
            text,
        ):
            inference_times.append(_parse_tqdm_elapsed(match.group(1)))

    total_walltime = write_time - start_time if start_time is not None else None
    prep_time = max(generate_starts) - start_time if start_time is not None and generate_starts else None
    inference_time = max(inference_times) if inference_times else None

    return {
        "total_walltime_seconds": total_walltime,
        "total_walltime_hms": _format_hms(total_walltime),
        "preparation_time_seconds": prep_time,
        "preparation_time_hms": _format_hms(prep_time),
        "inference_time_seconds": inference_time,
        "inference_time_hms": _format_hms(inference_time),
        "notes": {
            "total_walltime": "Run timestamp to merged_results.json write time.",
            "preparation_time": "Run timestamp to the latest shard's generate_until start.",
            "inference_time": "Maximum shard Processed prompts duration from run.log.",
        },
    }


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    run_dir = argv[1]

    files = sorted(_iter_sample_files(run_dir))
    if not files:
        print(f"[merge_shards] no *_samples_*.jsonl under {run_dir}/*/ — nothing to merge", file=sys.stderr)
        return 1

    # task -> metric -> list of per-sample values; task -> set(host dirs seen)
    scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    seen_doc_ids: dict[str, set] = defaultdict(set)
    hosts_per_task: dict[str, set] = defaultdict(set)
    dup = 0

    for fpath in files:
        task = _task_of(fpath)
        host = os.path.basename(os.path.dirname(fpath))
        hosts_per_task[task].add(host)
        with open(fpath) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    s = json.loads(line)
                except json.JSONDecodeError:
                    # Defensive: a truncated/garbled line (e.g. a stale gcsfuse
                    # read) shouldn't abort the whole merge.
                    print(f"[merge_shards] WARNING: skipping malformed line in {fpath}", file=sys.stderr)
                    continue
                # De-dup defensively in case a shard overlap ever occurs
                # (doc_id is the global stride index, so shards are disjoint).
                did = s.get("doc_id")
                if did is not None:
                    if did in seen_doc_ids[task]:
                        # same doc from two shards: count once
                        dup += 1
                        continue
                    seen_doc_ids[task].add(did)
                for mk, value in _metric_values(s):
                    scores[task][mk].append(value)

    print(f"[merge_shards] run_dir={run_dir}")
    print(f"[merge_shards] merged {len(files)} shard file(s) across tasks: {sorted(scores)}")
    if dup:
        print(f"[merge_shards] WARNING: skipped {dup} duplicate doc_id(s) across shards")

    print()
    header = f"| {'Task':<34} | {'Metric':<24} | {'Value':>8} | {'N':>6} | {'hosts':>5} |"
    sep = "|" + "-" * 36 + "|" + "-" * 26 + "|" + "-" * 10 + "|" + "-" * 8 + "|" + "-" * 7 + "|"
    print(header)
    print(sep)
    for task in sorted(scores):
        nhosts = len(hosts_per_task[task])
        for metric in sorted(scores[task]):
            vals = scores[task][metric]
            mean = sum(vals) / len(vals) if vals else float("nan")
            print(f"| {task:<34} | {metric:<24} | {mean:>8.4f} | {len(vals):>6} | {nhosts:>5} |")

    # Also dump a machine-readable summary next to the run.
    timing = _build_timing(run_dir, time.time())
    out = {
        task: {
            # n_samples = the widest metric (relaxed_overall covers every doc;
            # split metrics cover only their subset), not the first-inserted one.
            "n_samples": max((len(v) for v in scores[task].values()), default=0),
            "n_hosts": len(hosts_per_task[task]),
            "timing": timing,
            "metrics": {m: (sum(v) / len(v) if v else None) for m, v in scores[task].items()},
        }
        for task in scores
    }
    summary_path = os.path.join(run_dir, "merged_results.json")
    try:
        with open(summary_path, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"\n[merge_shards] wrote {summary_path}")
    except OSError as e:
        print(f"[merge_shards] could not write summary: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

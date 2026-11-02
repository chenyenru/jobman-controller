#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm


METRIC_PRIORITY = [
    "relaxed_overall,none",
    "relaxed_overall",
    "overall,none",
    "overall",
    "exact_match,flexible-extract",
    "exact_match",
    "accuracy,none",
    "accuracy",
    "macro_f1,none",
    "macro_f1",
    "f1,none",
    "f1",
    "score",
    "individual_score",
    "scores",
    "erqa_acc,none",
    "blink_acc,none",
    "cv_bench_acc,none",
    "embspatial_acc,none",
    "game_qa_acc,none",
    "screenspot_Center_ACC,none",
    "screenspot_PointInBox_ACC,none"
]

SCORE_SCALE = 100.0


SAMPLE_METRIC_ALIASES = {
    "reasoning_acc": "individual_score",
    "reasoning_acc,none": "individual_score",
    "descriptive_acc": "individual_score",
    "descriptive_acc,none": "individual_score",
    "judge_accuracy,none": "individual_score",
    "mathvision_standard_eval,none": "individual_score",
    "llm_as_judge_eval,none": "individual_score",
    "mmmu_acc,none": "individual_score",
    "embspatial_acc,none": "embspatial_is_correct",
}

CHART_QA_PRO_FOLDER_OVERRIDE_TASKS = {"chartqa_pro", "infovqa_val"}


DEFAULT_CONFIG = {
    "title": "Domain Transfer (absolute vs base, x100)",
    "base_key": "base",
    "base_label": "Base",
    "conditions": [
        {"key": "mix_all", "label": "Mix All (DAPO)"},
        {"key": "chart_ocr", "label": "Chart & OCR"},
        {"key": "stem", "label": "STEM"},
        {"key": "spatial_action", "label": "Spatial & Action"},
        {"key": "knowledge_rec", "label": "Knowledge & Recognition"},
        {"key": "grounding_counting_search", "label": "Grounding Counting & Search"},
    ],
    "domains": [
        {
            "key": "chart_ocr",
            "label": "Chart & OCR",
            "tasks": [
                "chartqa_pro",
                "chartqa",
                "infovqa_val",
                "charxiv_val_reasoning",
                "chartmuseum",
                "evochart",
            ],
            "metric_overrides": {
                "chartqa": "pass@10,pass@k",
                "chartqa_pro": "pass@10,pass@k",
            },
        },
        {
            "key": "stem",
            "label": "STEM",
            "tasks": [
                "mmmu_pro_standard",
                "mmmu_pro_vision",
                "mathvision",
                "mathvista_testmini",
            ],
        },
        {
            "key": "spatial_action",
            "label": "Spatial & Action",
            "tasks": [
                "blink",
                "erqa",
                "game_qa_lite",
                "embspatial",
                "cv_bench",
            ],
        },
        {
            "key": "knowledge_rec",
            "label": "Knowledge & Recognition",
            "tasks": [
                "mmstar",
                "realworldqa",
                "simplevqa_en",
            ],
        },
        {
            "key": "grounding_counting_search",
            "label": "Grounding Counting & Search",
            "tasks": [
                "countbenchqa",
                "countqa",
                "tallyqa",
                "mme_realworld",
                "vstar_bench",
                "aerialvg_bbox",
                "visual_probe_easy",
                "visual_probe_medium",
                "visual_probe_hard",
                "screenspot_rec_test",
            ],
        },
    ],
}


@dataclass
class Condition:
    key: str
    label: str


@dataclass
class DomainConfig:
    key: str
    label: str
    tasks: List[str]
    run_dirs: Dict[str, Optional[str]]
    metric_overrides: Dict[str, str]


@dataclass
class TaskPlacement:
    task: str
    declared_domain: str
    source_domain: str
    is_moved: bool


@dataclass
class DomainCheckpointContext:
    mode: str
    join_key: str
    source_checkpoints: Dict[str, str]
    task_sources: Dict[str, str]


def parse_args() -> argparse.Namespace:
    default_output = Path(__file__).with_name("qwen25vl_domain_transfer_heatmap.png")
    default_csv = Path(__file__).with_name("qwen25vl_domain_transfer_heatmap.csv")
    parser = argparse.ArgumentParser(description="Plot a domain transfer heatmap.")
    parser.add_argument("--output", default=str(default_output), help="Output PNG path.")
    parser.add_argument("--csv", default=str(default_csv), help="Output CSV path.")
    parser.add_argument(
        "--checkpoint-paths",
        help="Output JSON path for selected checkpoint locations (default: <output>_checkpoint_paths.json).",
    )
    parser.add_argument("--dpi", type=int, default=220, help="Output DPI.")
    parser.add_argument("--max-step", type=int, help="Only consider checkpoints with step <= max-step.")
    parser.add_argument(
        "--consider-checkpoints-after",
        nargs=2,
        metavar=("RUN_DIR_NAME", "STEP"),
        help=(
            "Only for run dirs whose config key or basename matches RUN_DIR_NAME, "
            "keep checkpoints with numeric step > STEP."
        ),
    )
    parser.add_argument("--config", help="Path to a JSON config file.")
    parser.add_argument("--config-json", help="Inline JSON config string.")
    parser.add_argument(
        "--benchmark-domain-mapping",
        action="append",
        default=[],
        help=(
            "Explicit benchmark reassignment entries in benchmark:domain form "
            "(repeatable or comma-separated). Required for moved benchmarks."
        ),
    )
    parser.add_argument(
        "--best-in-domain",
        action="store_true",
        help=(
            "Select checkpoints using the in-domain score for conditions whose key matches a domain key "
            "(others still use the overall best)."
        ),
    )
    parser.add_argument(
        "--per-domain-best",
        action="append",
        default=[],
        help="Condition key(s) to select best checkpoint per domain (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--include-conditions",
        action="append",
        default=[],
        help="Condition key(s) to include (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--include-average",
        action="store_true",
        help="Add a column with the average across domains.",
    )
    parser.add_argument(
        "--average-over-benchmarks-individual",
        action="store_true",
        help=(
            "When computing averages across domains, weight each benchmark equally "
            "(instead of averaging per-domain numbers)."
        ),
    )
    parser.add_argument(
        "--use-absolute-numbers",
        action="store_true",
        help="Use absolute scores instead of deltas vs the base model in the heatmap/CSV.",
    )
    parser.add_argument(
        "--global_checkpoint",
        "--global-checkpoint",
        dest="global_checkpoint",
        help=(
            "Use the same checkpoint (name or step number) for all conditions/domains "
            "instead of selecting best checkpoints."
        ),
    )
    parser.add_argument(
        "--disable-across-conditions-intersection",
        action="store_true",
        help=(
            "Disable intersection preference during best-checkpoint selection. "
            "When set, each condition selects from the union of its available checkpoints."
        ),
    )
    parser.add_argument(
        "--disable-fairness-enforcement",
        action="store_true",
        help=(
            "Disable fairness enforcement across conditions. "
            "When set, each condition is reported independently and only shows N/A "
            "when its own run_dir is missing, rather than blanking out all conditions "
            "for a domain when any single condition is missing."
        ),
    )
    parser.add_argument(
        "--check-chart-qa-pro-folder",
        action="store_true",
        help=(
            "If set, and the run dir contains 'chart_ocr', also check a sibling run dir "
            "with 'chart_ocr' replaced by 'chartqa_pro'. For chartqa_pro/infovqa_val only, "
            "use metrics from that folder when the same checkpoint exists; otherwise fall back "
            "to the original run dir."
        ),
    )
    parser.add_argument(
        "--save-results-jsonls-path",
        help="If set, copy per-task sample JSONLs for selected checkpoints into this folder.",
    )
    parser.add_argument(
        "--save-results",
        action="store_true",
        help="Enable saving per-task sample JSONLs (requires --save-results-jsonls-path).",
    )
    parser.add_argument(
        "--save-all",
        action="append",
        default=[],
        help="Condition key(s) to copy entire run dirs (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--allow-partial-benchmarks-for-per-domain-best",
        action="store_true",
        help=(
            "For conditions listed in --per-domain-best, allow checkpoint selection even when "
            "some benchmarks are missing in a domain. Missing benchmarks are shown as '-' in "
            "full tables, and domain/category averages remain '-' unless all domain benchmarks exist."
        ),
    )
    return parser.parse_args()


def read_json(path: Path) -> Dict:
    with path.open("r", encoding="utf-8") as fh:
        content = fh.read()
    if not content.strip():
        raise RuntimeError(f"JSON file is empty: {path}")
    return json.loads(content)


def load_run_entries(run_dir: Path) -> Tuple[str, List[Dict]]:
    combined_path = run_dir / "combined_results.json"
    if combined_path.exists() and combined_path.stat().st_size > 0:
        data = read_json(combined_path)
        run_label = data.get("run_id") or run_dir.name
        entries = data.get("checkpoints", [])
        if not isinstance(entries, list):
            raise RuntimeError(f"Unexpected format in {combined_path}: 'checkpoints' should be a list.")
        return run_label, entries

    per_dir = run_dir / "per_checkpoint"
    if per_dir.exists():
        entries: List[Dict] = []
        for result_path in sorted(per_dir.glob("*_results.json")):
            checkpoint = result_path.name[:-len("_results.json")]
            result_data = read_json(result_path)
            metadata_path = per_dir / f"{checkpoint}_metadata.json"
            metadata = read_json(metadata_path) if metadata_path.exists() else {}
            entries.append({
                "checkpoint": checkpoint,
                "results": result_data,
                "metadata": metadata,
                "_source_path": result_path,
            })

        if not entries:
            raise RuntimeError(f"Found per_checkpoint directory in {run_dir} but no *_results.json files.")
        return run_dir.name, entries

    top_level_results = sorted(
        path for path in run_dir.glob("*_results.json")
        if path.name != "combined_results.json"
    )
    if top_level_results:
        entries = []
        for result_path in top_level_results:
            checkpoint = (
                result_path.name[:-len("_results.json")]
                if result_path.name.endswith("_results.json")
                else result_path.stem
            )
            result_data = read_json(result_path)
            metadata = result_data.get("metadata") if isinstance(result_data, dict) else {}
            entries.append({
                "checkpoint": checkpoint,
                "results": result_data,
                "metadata": metadata,
                "_source_path": result_path,
            })
        return run_dir.name, entries

    raise FileNotFoundError(
        f"No combined_results.json, per_checkpoint directory, or *_results.json files found in {run_dir}."
    )


def coerce_numeric(value: object) -> Optional[float]:
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def mean_value(values: List[float]) -> Optional[float]:
    return float(np.mean(values)) if values else None


def infer_step(checkpoint: str, metadata: Optional[Dict[str, object]]) -> Optional[int]:
    if isinstance(metadata, dict):
        raw_step = metadata.get("global_step")
        if isinstance(raw_step, (int, float)) and not math.isnan(raw_step):
            return int(raw_step)
        if isinstance(raw_step, str):
            try:
                return int(raw_step)
            except ValueError:
                pass

    if not checkpoint:
        return None

    for pattern in (r"global_step_(\d+)", r"step_(\d+)", r"checkpoint[-_](\d+)"):
        match = re.search(pattern, checkpoint)
        if match:
            return int(match.group(1))
    return None


def parse_consider_checkpoints_after_arg(
    raw_value: Optional[List[str]],
) -> Optional[Tuple[str, int]]:
    if raw_value is None:
        return None
    if len(raw_value) != 2:
        raise SystemExit(
            "--consider-checkpoints-after expects exactly two values: RUN_DIR_NAME STEP."
        )
    run_dir_name = raw_value[0].strip()
    if not run_dir_name:
        raise SystemExit("--consider-checkpoints-after RUN_DIR_NAME must be a non-empty string.")
    try:
        step = int(raw_value[1])
    except ValueError as exc:
        raise SystemExit("--consider-checkpoints-after STEP must be an integer.") from exc
    if step < 0:
        raise SystemExit("--consider-checkpoints-after STEP must be >= 0.")
    return run_dir_name, step


def get_consider_after_step_for_run_dir(
    run_dir: Optional[str],
    run_dir_key: Optional[str],
    rule: Optional[Tuple[str, int]],
) -> Optional[int]:
    if not rule:
        return None
    run_dir_name, threshold = rule
    if run_dir_key and run_dir_key == run_dir_name:
        return threshold
    if not run_dir:
        return None
    if Path(run_dir).name == run_dir_name:
        return threshold
    return None


def strip_metric_suffix(metric_key: Optional[str]) -> Optional[str]:
    if metric_key is None:
        return None
    return metric_key.split(",", 1)[0]


def canonical_task_name(task: str) -> str:
    base = task

    change_name = {
        "charxiv_val_reasoning": "charxiv_val_reasoning_reasoning",
        "mathvision_reason": "mathvision",
        "mathvision_reason_test_reasoning": "mathvision",
        "mathvision_reason_test": "mathvision",
        "mathvision_test_custom": "mathvision",
        "mathvision_test": "mathvision",
        "mathvision_test_reasoning": "mathvision",
        "mathvista_testmini_format_reasoning": "mathvista_testmini",
        "mathvista_testmini_format": "mathvista_testmini",
    }

    if base in change_name:
        base = change_name[base]

    if base.endswith("_zs"):
        qwen_idx = base.rfind("_qwen")
        if qwen_idx != -1:
            base = base[:qwen_idx]
    if base.endswith("-zs"):
        qwen_idx = base.rfind("-qwen")
        if qwen_idx != -1:
            base = base[:qwen_idx]

    if base.endswith("-cot"):
        base = base[: -len("-cot")]
    elif base.endswith("-reasoning"):
        base = base[: -len("-reasoning")]
    elif base.endswith("-direct-answer"):
        base = base[: -len("-direct-answer")]
    elif base.endswith("-qwen25vl-zs"):
        base = base[: -len("-qwen25vl-zs")]
    if base.endswith("_ours_sft"):
        base = base[: -len("_ours_sft")]

    if base.endswith("_cot"):
        base = base[: -len("_cot")]
    elif base.endswith("_reasoning"):
        base = base[: -len("_reasoning")]
    elif base.endswith("_reasoning_fixation"):
        base = base[: -len("_reasoning_fixation")]
    elif base.endswith("_reasoning_samplingq3"):
        base = base[: -len("_reasoning_samplingq3")]
    elif base.endswith("_direct_answer"):
        base = base[: -len("_direct_answer")]
    elif base.endswith("_qwen25vl_zs"):
        base = base[: -len("_qwen25vl_zs")]
    elif base.endswith("_qwen3vl_zs"):
        base = base[: -len("_qwen3vl_zs")]
    elif base.endswith("_qwen3vl_thinking_zs"):
        base = base[: -len("_qwen3vl_thinking_zs")]
    elif base.endswith("_qwen3_zs"):
        base = base[: -len("_qwen3_zs")]
    elif base.endswith("_qwen3_thinking_zs"):
        base = base[: -len("_qwen3_thinking_zs")]
    elif base.endswith("_mimo_sft_zs"):
        base = base[: -len("_mimo_sft_zs")]
    elif base.endswith("-mimo-sft-zs"):
        base = base[: -len("-mimo-sft-zs")]
    elif base.endswith("_molmo2_zs_noprompt"):
        base = base[: -len("_molmo2_zs_noprompt")]
    elif base.endswith("_mimo_rl"):
        base = base[: -len("_mimo_rl")]
    elif base.endswith("_gpt5nano_zs"):
        base = base[: -len("_gpt5nano_zs")]
    

    if base.endswith("_testmini"):
        base = base[: -len("_testmini")]
    if base.endswith("_test"):
        base = base[: -len("_test")]
    if base.endswith("_group_img"):
        base = base[: -len("_group_img")]
    
    return base


def parse_benchmark_domain_mapping(raw_entries: List[str]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for entry in raw_entries:
        for token in entry.split(","):
            token = token.strip()
            if not token:
                continue
            if ":" not in token:
                raise SystemExit(
                    f"Invalid --benchmark-domain-mapping entry '{token}'. Expected benchmark:domain."
                )
            benchmark_raw, target_raw = token.split(":", 1)
            benchmark = canonical_task_name(benchmark_raw.strip())
            target_domain = target_raw.strip()
            if not benchmark or not target_domain:
                raise SystemExit(
                    f"Invalid --benchmark-domain-mapping entry '{token}'. Expected benchmark:domain."
                )
            previous = mapping.get(benchmark)
            if previous is not None and previous != target_domain:
                raise SystemExit(
                    "Conflicting --benchmark-domain-mapping entries for "
                    f"'{benchmark}': '{previous}' vs '{target_domain}'."
                )
            mapping[benchmark] = target_domain
    return mapping


def build_default_task_home_domains() -> Dict[str, str]:
    homes: Dict[str, str] = {}
    raw_domains = DEFAULT_CONFIG.get("domains", [])
    if not isinstance(raw_domains, list):
        return homes
    for raw_domain in raw_domains:
        if not isinstance(raw_domain, dict):
            continue
        domain_key = str(raw_domain.get("key") or "").strip()
        if not domain_key:
            continue
        tasks = raw_domain.get("tasks")
        if not isinstance(tasks, list):
            continue
        for task in tasks:
            canonical = canonical_task_name(str(task))
            if canonical and canonical not in homes:
                homes[canonical] = domain_key
    return homes


def build_task_placements(
    domains: List[DomainConfig],
    benchmark_domain_mapping: Dict[str, str],
) -> Tuple[Dict[str, List[TaskPlacement]], bool]:
    domain_keys = {domain.key for domain in domains}
    declared_by_task: Dict[str, str] = {}
    for domain in domains:
        for task in domain.tasks:
            canonical = canonical_task_name(task)
            existing = declared_by_task.get(canonical)
            if existing is not None and existing != domain.key:
                raise SystemExit(
                    f"Benchmark '{canonical}' appears in multiple domains: '{existing}' and '{domain.key}'."
                )
            declared_by_task[canonical] = domain.key

    for task, target in benchmark_domain_mapping.items():
        if target not in domain_keys:
            raise SystemExit(
                f"--benchmark-domain-mapping target domain '{target}' is not in active config domains."
            )
        declared = declared_by_task.get(task)
        if declared is None:
            raise SystemExit(
                f"--benchmark-domain-mapping benchmark '{task}' is not present in active config tasks."
            )
        if declared != target:
            raise SystemExit(
                f"--benchmark-domain-mapping entry '{task}:{target}' does not match config placement "
                f"('{task}' is under '{declared}')."
            )

    default_home = build_default_task_home_domains()
    placements_by_domain: Dict[str, List[TaskPlacement]] = {}
    moved_found = False
    warned_non_moved: set[str] = set()

    for domain in domains:
        placements: List[TaskPlacement] = []
        seen: set[str] = set()
        for task in domain.tasks:
            canonical = canonical_task_name(task)
            if canonical in seen:
                continue
            seen.add(canonical)
            declared_domain = domain.key
            home_domain = default_home.get(canonical)
            is_moved = home_domain is not None and home_domain != declared_domain
            if is_moved:
                mapped_domain = benchmark_domain_mapping.get(canonical)
                if mapped_domain != declared_domain:
                    raise SystemExit(
                        f"Moved benchmark '{canonical}' requires --benchmark-domain-mapping "
                        f"'{canonical}:{declared_domain}'."
                    )
                source_domain = home_domain
                moved_found = True
            else:
                source_domain = declared_domain
                if canonical in benchmark_domain_mapping and canonical not in warned_non_moved:
                    print(
                        f"[warn] Mapping '{canonical}:{benchmark_domain_mapping[canonical]}' has no effect "
                        "(benchmark is not moved from canonical home domain)."
                    )
                    warned_non_moved.add(canonical)

            if source_domain not in domain_keys:
                raise SystemExit(
                    f"Benchmark '{canonical}' declared under '{declared_domain}' requires source domain "
                    f"'{source_domain}', but that domain is not present in active config."
                )
            placements.append(
                TaskPlacement(
                    task=canonical,
                    declared_domain=declared_domain,
                    source_domain=source_domain,
                    is_moved=is_moved,
                )
            )
        placements_by_domain[domain.key] = placements

    for domain in domains:
        for placement in placements_by_domain.get(domain.key, []):
            if placement.is_moved:
                print(
                    f"[info] Moved task '{placement.task}': source '{placement.source_domain}' -> "
                    f"declared '{placement.declared_domain}' (authorized by mapping)."
                )

    return placements_by_domain, moved_found


def select_metric_key(metrics: Dict[str, object]) -> Optional[str]:
    numeric_keys = []
    for key, value in metrics.items():
        if key == "alias" or "stderr" in key.lower():
            continue
        if coerce_numeric(value) is not None:
            numeric_keys.append(key)

    for candidate in METRIC_PRIORITY:
        if candidate in numeric_keys:
            return candidate
    return numeric_keys[0] if numeric_keys else None


def extract_results(result_obj: object, tasks: Iterable[str]) -> Optional[Dict[str, Dict[str, object]]]:
    if not isinstance(result_obj, dict):
        return None
    if "results" in result_obj and isinstance(result_obj["results"], dict):
        return result_obj["results"]
    canonical_targets = {canonical_task_name(task) for task in tasks}
    if any(canonical_task_name(task_key) in canonical_targets for task_key in result_obj):
        return result_obj
    return None


def lookup_metric_value(metrics: Dict[str, object], metric_key: Optional[str]) -> Optional[float]:
    if not metric_key:
        return None
    value = coerce_numeric(metrics.get(metric_key))
    if value is None and "," in metric_key:
        value = coerce_numeric(metrics.get(strip_metric_suffix(metric_key)))
    if value is None:
        alias_key = SAMPLE_METRIC_ALIASES.get(metric_key)
        if alias_key is None and "," in metric_key:
            alias_key = SAMPLE_METRIC_ALIASES.get(strip_metric_suffix(metric_key))
        if alias_key:
            value = coerce_numeric(metrics.get(alias_key))
            if value is None and "," in alias_key:
                value = coerce_numeric(metrics.get(strip_metric_suffix(alias_key)))
    return value


def extract_metric(metrics: object, override: Optional[str]) -> Optional[float]:
    if not isinstance(metrics, dict):
        return None
    if override:
        override_value = lookup_metric_value(metrics, override)
        if override_value is not None:
            return override_value
    metric_key = select_metric_key(metrics)
    if not metric_key:
        return None
    return lookup_metric_value(metrics, metric_key)


def build_canonical_task_list(tasks: Iterable[str]) -> List[str]:
    canonical_tasks: List[str] = []
    seen: set[str] = set()
    for task in tasks:
        canonical = canonical_task_name(task)
        if canonical not in seen:
            canonical_tasks.append(canonical)
            seen.add(canonical)
    return canonical_tasks


def compute_task_means_from_results(
    results: Dict[str, object],
    canonical_tasks: List[str],
    overrides_canonical: Dict[str, str],
) -> Dict[str, float]:
    canonical_values: Dict[str, List[float]] = {key: [] for key in canonical_tasks}
    for task_name, metrics in results.items():
        canonical = canonical_task_name(task_name)
        if canonical not in canonical_values:
            continue
        value = extract_metric(metrics, overrides_canonical.get(canonical))
        if value is not None:
            # Normalize mm_mt_bench from 1-10 scale to 0-1 scale.
            if canonical == "mm_mt_bench":
                value = (value - 1.0) / 9.0
            canonical_values[canonical].append(value)

    task_means: Dict[str, float] = {}
    for canonical in canonical_tasks:
        if canonical_values[canonical]:
            task_means[canonical] = float(np.mean(canonical_values[canonical]))
    return task_means


def load_chartqa_pro_folder_overrides(
    run_dir: Optional[str],
    run_dir_key: Optional[str],
    tasks: List[str],
    metric_overrides: Dict[str, str],
    max_step: Optional[int],
    enabled: bool,
    consider_checkpoints_after: Optional[Tuple[str, int]] = None,
) -> Dict[str, Dict[str, float]]:
    if not enabled or not run_dir:
        return {}

    canonical_tasks = set(build_canonical_task_list(tasks))
    target_tasks = sorted(CHART_QA_PRO_FOLDER_OVERRIDE_TASKS.intersection(canonical_tasks))
    if not target_tasks:
        return {}

    if "chart_ocr" not in run_dir:
        return {}

    chartqa_pro_run_dir = run_dir.replace("chart_ocr", "chartqa_pro")
    if chartqa_pro_run_dir == run_dir:
        return {}
    chartqa_pro_path = Path(chartqa_pro_run_dir)
    if not chartqa_pro_path.exists():
        print(f"[info] ChartQA-Pro override dir not found; using original metrics: {chartqa_pro_run_dir}")
        return {}

    try:
        _, entries = load_run_entries(chartqa_pro_path)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"[warn] Failed to load ChartQA-Pro override dir ({chartqa_pro_run_dir}): {exc}")
        return {}

    overrides_canonical = {
        canonical_task_name(task): metric
        for task, metric in metric_overrides.items()
    }
    consider_after_step = get_consider_after_step_for_run_dir(
        chartqa_pro_run_dir,
        run_dir_key,
        consider_checkpoints_after,
    )
    override_by_checkpoint: Dict[str, Dict[str, float]] = {}
    for entry in entries:
        checkpoint = entry.get("checkpoint") or "<unknown>"
        metadata = entry.get("metadata") or {}
        step = infer_step(checkpoint, metadata)
        if max_step is not None and step is not None and step > max_step:
            continue
        if consider_after_step is not None and step is not None and step <= consider_after_step:
            continue
        result_obj = entry.get("results") or {}
        results = extract_results(result_obj, target_tasks)
        if results is None:
            continue
        task_means = compute_task_means_from_results(results, target_tasks, overrides_canonical)
        if task_means:
            override_by_checkpoint[checkpoint] = task_means

    if override_by_checkpoint:
        print(
            f"[info] Loaded ChartQA-Pro overrides from {chartqa_pro_run_dir}: "
            f"{len(override_by_checkpoint)} checkpoint(s), tasks={', '.join(target_tasks)}"
        )
    else:
        print(
            f"[warn] ChartQA-Pro override dir has no usable checkpoints for tasks "
            f"{', '.join(target_tasks)}: {chartqa_pro_run_dir}"
        )
    return override_by_checkpoint


def format_checkpoint_ids(checkpoints: Iterable[str]) -> str:
    items = sorted({checkpoint for checkpoint in checkpoints if checkpoint})
    if not items:
        return "-"
    return ", ".join(items)


def format_checkpoint_missing_benchmarks(
    entries: List[Tuple[str, List[str]]],
) -> str:
    if not entries:
        return "-"
    grouped: Dict[Tuple[str, ...], List[str]] = {}
    for checkpoint, missing_tasks in entries:
        missing_key = tuple(sorted(dict.fromkeys(missing_tasks)))
        grouped.setdefault(missing_key, []).append(checkpoint)
    parts = []
    for missing_key in sorted(grouped.keys()):
        checkpoints = grouped[missing_key]
        missing_text = ", ".join(missing_key) if missing_key else "-"
        checkpoint_text = format_checkpoint_ids(checkpoints)
        parts.append(f"[{checkpoint_text}] -> [{missing_text}]")
    return "; ".join(parts)


def compute_domain_task_scores(
    run_dir: Optional[str],
    run_dir_key: Optional[str],
    tasks: List[str],
    metric_overrides: Dict[str, str],
    max_step: Optional[int],
    check_chart_qa_pro_folder: bool = False,
    allow_partial_benchmark_coverage: bool = False,
    consider_checkpoints_after: Optional[Tuple[str, int]] = None,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], Dict[str, Optional[int]]]:
    if not run_dir:
        return {}, {}, {}
    run_path = Path(run_dir)
    if not run_path.exists():
        print(f"[warn] Missing run dir: {run_dir}")
        return {}, {}, {}

    try:
        run_label, entries = load_run_entries(run_path)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"[warn] {exc}")
        return {}, {}, {}

    scores_by_checkpoint: Dict[str, float] = {}
    task_metrics_by_checkpoint: Dict[str, Dict[str, float]] = {}
    checkpoint_steps: Dict[str, Optional[int]] = {}
    canonical_tasks = build_canonical_task_list(tasks)

    overrides_canonical = {
        canonical_task_name(task): metric
        for task, metric in metric_overrides.items()
    }
    chartqa_pro_overrides = load_chartqa_pro_folder_overrides(
        run_dir,
        run_dir_key,
        tasks,
        metric_overrides,
        max_step,
        check_chart_qa_pro_folder,
        consider_checkpoints_after=consider_checkpoints_after,
    )
    consider_after_step = get_consider_after_step_for_run_dir(
        run_dir,
        run_dir_key,
        consider_checkpoints_after,
    )
    override_hit_checkpoints: set[str] = set()
    override_hit_tasks = 0
    if allow_partial_benchmark_coverage:
        print(
            f"[info] Partial benchmark coverage enabled for {run_label}: "
            f"checkpoint selection may use subsets of {len(canonical_tasks)} benchmarks."
        )
    else:
        print(
            f"[info] Strict benchmark coverage enabled for {run_label}: "
            f"requiring all {len(canonical_tasks)} benchmarks per checkpoint."
        )
    print(f"[info] Required benchmarks for {run_label}: {', '.join(canonical_tasks)}")
    total_entries = 0
    kept_entries = 0
    filtered_by_step: List[Tuple[str, Optional[int]]] = []
    filtered_by_consider_after: List[Tuple[str, Optional[int]]] = []
    filtered_missing_benchmarks: List[Tuple[str, List[str]]] = []
    filtered_missing_results_payload: List[str] = []
    kept_with_missing_benchmarks: List[Tuple[str, List[str]]] = []

    for entry in entries:
        total_entries += 1
        checkpoint = entry.get("checkpoint") or "<unknown>"
        metadata = entry.get("metadata") or {}
        step = infer_step(checkpoint, metadata)
        if max_step is not None and step is not None and step > max_step:
            filtered_by_step.append((checkpoint, step))
            continue
        if consider_after_step is not None and step is not None and step <= consider_after_step:
            filtered_by_consider_after.append((checkpoint, step))
            continue
        result_obj = entry.get("results") or {}
        results = extract_results(result_obj, tasks)
        if results is None:
            filtered_missing_results_payload.append(checkpoint)
            continue
        task_means = compute_task_means_from_results(results, canonical_tasks, overrides_canonical)
        override_metrics = chartqa_pro_overrides.get(checkpoint, {})
        if override_metrics:
            for task_name, override_value in override_metrics.items():
                task_means[task_name] = override_value
            override_hit_checkpoints.add(checkpoint)
            override_hit_tasks += len(override_metrics)

        missing_tasks = [canonical for canonical in canonical_tasks if canonical not in task_means]
        if missing_tasks:
            if allow_partial_benchmark_coverage:
                kept_with_missing_benchmarks.append((checkpoint, missing_tasks))
            else:
                filtered_missing_benchmarks.append((checkpoint, missing_tasks))
                continue

        domain_avg = mean_value(list(task_means.values()))
        if domain_avg is not None:
            kept_entries += 1
            scores_by_checkpoint[checkpoint] = domain_avg
            task_metrics_by_checkpoint[checkpoint] = task_means
            checkpoint_steps[checkpoint] = step

    if filtered_by_step:
        details = ", ".join(
            f"{checkpoint}(step={step if step is not None else 'n/a'})"
            for checkpoint, step in sorted(filtered_by_step, key=lambda item: (item[0], item[1] or -1))
        )
        print(
            f"[warn] {run_label}: excluded {len(filtered_by_step)} checkpoint(s) by --max-step={max_step}: "
            f"{details}"
        )
    if filtered_by_consider_after:
        details = ", ".join(
            f"{checkpoint}(step={step if step is not None else 'n/a'})"
            for checkpoint, step in sorted(filtered_by_consider_after, key=lambda item: (item[0], item[1] or -1))
        )
        print(
            f"[warn] {run_label}: excluded {len(filtered_by_consider_after)} checkpoint(s) by "
            f"--consider-checkpoints-after {consider_checkpoints_after[0]} {consider_after_step}: {details}"
        )
    if filtered_missing_results_payload:
        print(
            f"[warn] {run_label}: excluded {len(filtered_missing_results_payload)} checkpoint(s) "
            f"missing results payload: [{format_checkpoint_ids(filtered_missing_results_payload)}]"
        )
    if filtered_missing_benchmarks:
        print(
            f"[warn] {run_label}: excluded {len(filtered_missing_benchmarks)} checkpoint(s) "
            f"missing required benchmarks: {format_checkpoint_missing_benchmarks(filtered_missing_benchmarks)}"
        )
        print(f"[warn] {run_label}: required benchmarks=[{', '.join(canonical_tasks)}]")
    if kept_with_missing_benchmarks:
        print(
            f"[warn] {run_label}: kept {len(kept_with_missing_benchmarks)} checkpoint(s) with incomplete "
            f"benchmark coverage: {format_checkpoint_missing_benchmarks(kept_with_missing_benchmarks)}"
        )

    print(
        f"[info] Checkpoint coverage summary for {run_label}: "
        f"kept={kept_entries}/{total_entries}, "
        f"filtered_missing_benchmarks={len(filtered_missing_benchmarks)}, "
        f"filtered_missing_results={len(filtered_missing_results_payload)}, "
        f"filtered_by_step={len(filtered_by_step)}, "
        f"filtered_by_consider_after={len(filtered_by_consider_after)}, "
        f"kept_incomplete={len(kept_with_missing_benchmarks)}."
    )
    if override_hit_checkpoints:
        print(
            f"[info] {run_label}: applied ChartQA-Pro override metrics for "
            f"{len(override_hit_checkpoints)} checkpoint(s), {override_hit_tasks} task value(s)."
        )
    if not scores_by_checkpoint:
        print(f"[warn] {run_label}: no usable checkpoints after filtering.")
    return scores_by_checkpoint, task_metrics_by_checkpoint, checkpoint_steps


def sort_join_keys(join_keys: Iterable[str]) -> List[str]:
    def key_fn(value: str) -> Tuple[int, int, str]:
        if value.isdigit():
            return (0, int(value), value)
        return (1, 0, value)

    return sorted(join_keys, key=key_fn)


def build_source_join_lookup(
    source_domain: str,
    task_metrics_by_checkpoint: Dict[str, Dict[str, float]],
    checkpoint_steps: Dict[str, Optional[int]],
) -> Dict[str, str]:
    by_step: Dict[int, List[str]] = {}
    non_numeric: List[str] = []
    for checkpoint in sorted(task_metrics_by_checkpoint.keys()):
        step = checkpoint_steps.get(checkpoint)
        if step is None:
            step = infer_step(checkpoint, None)
        if step is None:
            non_numeric.append(checkpoint)
            continue
        by_step.setdefault(step, []).append(checkpoint)

    join_lookup: Dict[str, str] = {}
    for step, checkpoints in sorted(by_step.items()):
        chosen = sorted(checkpoints)[0]
        if len(checkpoints) > 1:
            print(
                f"[warn] Source domain '{source_domain}' has multiple checkpoints at step {step}; "
                f"using '{chosen}'."
            )
        join_lookup[str(step)] = chosen

    if not by_step:
        if len(non_numeric) == 1:
            join_lookup["singleton"] = non_numeric[0]
        elif len(non_numeric) > 1:
            print(
                f"[warn] Source domain '{source_domain}' has multiple non-numeric checkpoints and no "
                "numeric steps; skipping it for multi-source join."
            )
    return join_lookup


def assemble_domain_task_scores_from_sources(
    condition_label: str,
    domain_label: str,
    placements: List[TaskPlacement],
    source_task_metrics: Dict[str, Dict[str, Dict[str, float]]],
    source_checkpoint_steps: Dict[str, Dict[str, Optional[int]]],
) -> Tuple[
    Dict[str, float],
    Dict[str, Dict[str, float]],
    Dict[str, Optional[int]],
    Dict[str, DomainCheckpointContext],
]:
    if not placements:
        return {}, {}, {}, {}

    source_domains: List[str] = []
    seen_sources: set[str] = set()
    for placement in placements:
        if placement.source_domain not in seen_sources:
            source_domains.append(placement.source_domain)
            seen_sources.add(placement.source_domain)

    join_lookup_by_source: Dict[str, Dict[str, str]] = {}
    for source_domain in source_domains:
        join_lookup = build_source_join_lookup(
            source_domain,
            source_task_metrics.get(source_domain, {}),
            source_checkpoint_steps.get(source_domain, {}),
        )
        if not join_lookup:
            print(
                f"[warn] {condition_label} ({domain_label}): no usable checkpoints for source domain "
                f"'{source_domain}'."
            )
            return {}, {}, {}, {}
        join_lookup_by_source[source_domain] = join_lookup

    candidate_keys = set(join_lookup_by_source[source_domains[0]].keys())
    for source_domain in source_domains[1:]:
        candidate_keys &= set(join_lookup_by_source[source_domain].keys())

    if not candidate_keys:
        print(
            f"[warn] {condition_label} ({domain_label}): no common checkpoint join keys across "
            f"source domains {source_domains}."
        )
        return {}, {}, {}, {}

    scores_by_checkpoint: Dict[str, float] = {}
    task_metrics_by_checkpoint: Dict[str, Dict[str, float]] = {}
    checkpoint_steps: Dict[str, Optional[int]] = {}
    contexts_by_checkpoint: Dict[str, DomainCheckpointContext] = {}
    filtered_missing: List[str] = []
    filtered_missing_numeric: set[int] = set()
    filtered_missing_other: List[str] = []

    for join_key in sort_join_keys(candidate_keys):
        source_checkpoints: Dict[str, str] = {
            source_domain: join_lookup_by_source[source_domain][join_key]
            for source_domain in source_domains
        }
        task_values: Dict[str, float] = {}
        missing_tasks: List[str] = []
        for placement in placements:
            source_checkpoint = source_checkpoints[placement.source_domain]
            per_checkpoint = source_task_metrics.get(placement.source_domain, {})
            task_value = per_checkpoint.get(source_checkpoint, {}).get(placement.task)
            if task_value is None:
                missing_tasks.append(placement.task)
            else:
                task_values[placement.task] = task_value

        if missing_tasks:
            filtered_missing.append(join_key)
            if join_key.isdigit():
                filtered_missing_numeric.add(int(join_key))
            else:
                filtered_missing_other.append(join_key)
            continue

        domain_avg = mean_value(list(task_values.values()))
        if domain_avg is None:
            continue

        scores_by_checkpoint[join_key] = domain_avg
        task_metrics_by_checkpoint[join_key] = task_values
        checkpoint_steps[join_key] = int(join_key) if join_key.isdigit() else None
        contexts_by_checkpoint[join_key] = DomainCheckpointContext(
            mode="single_source" if len(source_domains) == 1 else "multi_source",
            join_key=join_key,
            source_checkpoints=source_checkpoints,
            task_sources={placement.task: placement.source_domain for placement in placements},
        )

    if filtered_missing:
        numeric_text = ", ".join(str(step) for step in sorted(filtered_missing_numeric))
        other_unique = sorted(set(filtered_missing_other))
        other_text = ", ".join(other_unique)
        text_parts = []
        if numeric_text:
            text_parts.append(f"steps [{numeric_text}]")
        if other_text:
            text_parts.append(f"join_keys [{other_text}]")
        detail = "; ".join(text_parts) if text_parts else "-"
        print(
            f"[warn] {condition_label} ({domain_label}): filtered for missing required benchmarks "
            f"({len(filtered_missing)}): {detail}"
        )

    if not scores_by_checkpoint:
        print(f"[warn] {condition_label} ({domain_label}): no assembled checkpoints after strict filtering.")

    return scores_by_checkpoint, task_metrics_by_checkpoint, checkpoint_steps, contexts_by_checkpoint


def find_raw_checkpoint_dir(
    run_dir: Path,
    checkpoint: Optional[str],
    step: Optional[int],
) -> Optional[Path]:
    raw_dir = run_dir / "raw"
    if not raw_dir.exists():
        return None
    candidates: List[Path] = []
    if checkpoint:
        candidates.append(raw_dir / checkpoint)
    if step is not None:
        for prefix in ("global_step_", "step_", "checkpoint-", "checkpoint_"):
            candidates.append(raw_dir / f"{prefix}{step}")
    for candidate in candidates:
        if candidate.exists():
            return candidate
    direct_jsonls = list(raw_dir.glob("*.jsonl"))
    if direct_jsonls:
        return raw_dir
    subdirs = [path for path in raw_dir.iterdir() if path.is_dir()]
    if len(subdirs) == 1:
        return subdirs[0]
    return None


def find_task_jsonl_files(step_dir: Path) -> List[Tuple[Path, str]]:
    direct_files = list(step_dir.glob("*.jsonl"))
    files = direct_files if direct_files else list(step_dir.rglob("*.jsonl"))
    if not files:
        return []
    sample_files: List[Tuple[Path, str]] = []
    other_files: List[Tuple[Path, str]] = []
    for path in files:
        stem = path.stem
        if "samples_" in stem:
            task_part = stem.split("samples_", 1)[1]
            sample_files.append((path, task_part))
        else:
            other_files.append((path, stem))
    return sample_files if sample_files else other_files


def pick_task_jsonl(task: str, candidates: List[Tuple[Path, str]]) -> Optional[Path]:
    target = canonical_task_name(task)
    matches: List[Tuple[Path, str]] = []
    for path, task_part in candidates:
        if canonical_task_name(task_part) == target:
            matches.append((path, task_part))
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0][0]

    def score(item: Tuple[Path, str]) -> Tuple[int, int, str]:
        _, task_part = item
        if task_part == task:
            rank = 0
        elif task_part == target:
            rank = 1
        elif task_part.startswith(task):
            rank = 2
        elif task in task_part:
            rank = 3
        else:
            rank = 4
        return (rank, len(task_part), task_part)

    best = min(matches, key=score)
    return best[0]


def save_selected_jsonls(
    save_root: Path,
    condition_list: List[Condition],
    domains: List[DomainConfig],
    selected_checkpoints: Dict[str, Dict[str, Optional[str]]],
    checkpoint_steps_by_condition: Dict[str, Dict[str, Dict[str, Optional[int]]]],
    base_key: Optional[str],
    save_all_keys: Optional[set[str]],
    checkpoint_context_by_condition: Optional[
        Dict[str, Dict[str, Dict[str, DomainCheckpointContext]]]
    ] = None,
    domain_lookup: Optional[Dict[str, DomainConfig]] = None,
) -> None:
    if save_root.exists() and not save_root.is_dir():
        raise SystemExit(f"--save-results-jsonls-path must be a directory: {save_root}")
    save_root.mkdir(parents=True, exist_ok=True)
    condition_keys = [condition.key for condition in condition_list]
    if base_key and base_key not in condition_keys:
        condition_keys.insert(0, base_key)
    extra_keys = set(selected_checkpoints.keys())
    if save_all_keys:
        extra_keys |= set(save_all_keys)
    for key in extra_keys:
        if key not in condition_keys:
            condition_keys.append(key)
    for condition_key in condition_keys:
        if condition_key == base_key or (save_all_keys and condition_key in save_all_keys):
            base_root = save_root / condition_key
            base_root.mkdir(parents=True, exist_ok=True)
        candidate_cache: Dict[Tuple[str, str], List[Tuple[Path, str]]] = {}
        for domain in domains:
            run_dir = domain.run_dirs.get(condition_key)
            if not run_dir:
                continue
            checkpoint = selected_checkpoints.get(condition_key, {}).get(domain.key)
            if condition_key == base_key or (save_all_keys and condition_key in save_all_keys):
                run_path = Path(run_dir)
                if not run_path.exists():
                    print(f"[warn] Missing run dir: {run_dir}")
                    continue
                dest_dir = base_root / domain.key
                dest_dir.mkdir(parents=True, exist_ok=True)
                for item in run_path.iterdir():
                    dest_path = dest_dir / item.name
                    if item.is_dir():
                        shutil.copytree(item, dest_path, dirs_exist_ok=True)
                    else:
                        shutil.copy2(item, dest_path)
                print(f"[info] Copied base contents from {run_path} -> {dest_dir}")
                continue
            if not checkpoint:
                continue
            dest_dir = save_root / condition_key / domain.key
            dest_dir.mkdir(parents=True, exist_ok=True)
            context = None
            if checkpoint_context_by_condition:
                context = (
                    checkpoint_context_by_condition.get(condition_key, {})
                    .get(domain.key, {})
                    .get(checkpoint)
                )

            if context is None:
                run_path = Path(run_dir)
                if not run_path.exists():
                    print(f"[warn] Missing run dir: {run_dir}")
                    continue
                step = checkpoint_steps_by_condition.get(condition_key, {}).get(domain.key, {}).get(checkpoint)
                step_dir = find_raw_checkpoint_dir(run_path, checkpoint, step)
                if not step_dir:
                    print(f"[warn] Missing raw dir for {condition_key}/{domain.key} at {checkpoint}.")
                    continue
                candidates = find_task_jsonl_files(step_dir)
                if not candidates:
                    print(f"[warn] No JSONL files found in {step_dir}.")
                    continue
                for task in domain.tasks:
                    match = pick_task_jsonl(task, candidates)
                    if not match:
                        print(f"[warn] Missing JSONL for {condition_key}/{domain.key} task {task}.")
                        continue
                    dest_path = dest_dir / match.name
                    shutil.copy2(match, dest_path)
                    print(f"[info] Copied {match} -> {dest_path}")
                continue

            for task in domain.tasks:
                canonical_task = canonical_task_name(task)
                source_domain = context.task_sources.get(canonical_task, domain.key)
                source_checkpoint = context.source_checkpoints.get(source_domain)
                if not source_checkpoint:
                    print(
                        f"[warn] Missing source checkpoint for {condition_key}/{domain.key} task {task} "
                        f"(source domain {source_domain})."
                    )
                    continue
                source_domain_cfg = domain_lookup.get(source_domain) if domain_lookup else None
                source_run_dir = source_domain_cfg.run_dirs.get(condition_key) if source_domain_cfg else None
                if not source_run_dir:
                    print(
                        f"[warn] Missing source run dir for {condition_key}/{domain.key} task {task} "
                        f"(source domain {source_domain})."
                    )
                    continue
                source_run_path = Path(source_run_dir)
                if not source_run_path.exists():
                    print(f"[warn] Missing run dir: {source_run_dir}")
                    continue
                step = infer_step(source_checkpoint, None)
                step_dir = find_raw_checkpoint_dir(source_run_path, source_checkpoint, step)
                if not step_dir:
                    print(
                        f"[warn] Missing raw dir for {condition_key}/{domain.key} task {task} "
                        f"at source checkpoint {source_checkpoint} ({source_domain})."
                    )
                    continue
                cache_key = (str(step_dir), source_checkpoint)
                if cache_key not in candidate_cache:
                    candidate_cache[cache_key] = find_task_jsonl_files(step_dir)
                candidates = candidate_cache[cache_key]
                if not candidates:
                    print(f"[warn] No JSONL files found in {step_dir}.")
                    continue
                match = pick_task_jsonl(task, candidates)
                if not match:
                    print(
                        f"[warn] Missing JSONL for {condition_key}/{domain.key} task {task} "
                        f"from source {source_domain}."
                    )
                    continue
                dest_path = dest_dir / match.name
                shutil.copy2(match, dest_path)
                print(f"[info] Copied {match} -> {dest_path}")


def extract_model_name(result_data: object) -> Optional[str]:
    if not isinstance(result_data, dict):
        return None
    model_name = result_data.get("model_name")
    if isinstance(model_name, str) and model_name:
        return model_name
    metadata = result_data.get("metadata")
    if isinstance(metadata, dict):
        model_name = metadata.get("model_name")
        if isinstance(model_name, str) and model_name:
            return model_name
    return None


def pick_results_file(files: List[Path]) -> Optional[Path]:
    if not files:
        return None
    ranked = []
    for path in files:
        name = path.name
        if name.endswith("_results.json"):
            rank = 0
        elif name.endswith("results.json"):
            rank = 1
        else:
            rank = 2
        ranked.append((rank, name, path))
    ranked.sort()
    return ranked[0][2]


def resolve_checkpoint_path(
    run_dir: Optional[str],
    checkpoint: Optional[str],
    step: Optional[int],
) -> Tuple[Optional[str], Optional[str]]:
    if not run_dir or not checkpoint:
        return None, None
    run_path = Path(run_dir)
    if not run_path.exists():
        return None, None
    raw_dir = find_raw_checkpoint_dir(run_path, checkpoint, step)
    if raw_dir:
        return str(raw_dir), "raw"
    candidate = run_path / checkpoint
    if candidate.exists():
        return str(candidate), "checkpoint_dir"
    per_checkpoint = run_path / "per_checkpoint" / f"{checkpoint}_results.json"
    if per_checkpoint.exists():
        return str(per_checkpoint), "per_checkpoint_results"
    top_level = run_path / f"{checkpoint}_results.json"
    if top_level.exists():
        return str(top_level), "results_file"
    combined = run_path / "combined_results.json"
    if combined.exists():
        return str(combined), "combined_results"
    return None, None


def resolve_model_name(
    run_dir: Optional[str],
    checkpoint: Optional[str],
    step: Optional[int],
) -> Tuple[Optional[str], Optional[str]]:
    if not run_dir or not checkpoint:
        return None, None
    run_path = Path(run_dir)
    if not run_path.exists():
        return None, None
    raw_dir = find_raw_checkpoint_dir(run_path, checkpoint, step)
    if raw_dir:
        candidate = pick_results_file(sorted(raw_dir.glob("*_results.json")))
        if candidate and candidate.exists():
            model_name = extract_model_name(read_json(candidate))
            if model_name:
                return model_name, str(candidate)
    per_checkpoint = run_path / "per_checkpoint" / f"{checkpoint}_results.json"
    if per_checkpoint.exists():
        model_name = extract_model_name(read_json(per_checkpoint))
        if model_name:
            return model_name, str(per_checkpoint)
    top_level = run_path / f"{checkpoint}_results.json"
    if top_level.exists():
        model_name = extract_model_name(read_json(top_level))
        if model_name:
            return model_name, str(top_level)
    combined = run_path / "combined_results.json"
    if combined.exists():
        model_name = extract_model_name(read_json(combined))
        if model_name:
            return model_name, str(combined)
    return None, None


def write_checkpoint_paths(
    output_path: Path,
    condition_list: List[Condition],
    domains: List[DomainConfig],
    selected_checkpoints: Dict[str, Dict[str, Optional[str]]],
    checkpoint_steps_by_condition: Dict[str, Dict[str, Dict[str, Optional[int]]]],
    checkpoint_context_by_condition: Optional[
        Dict[str, Dict[str, Dict[str, DomainCheckpointContext]]]
    ] = None,
    domain_lookup: Optional[Dict[str, DomainConfig]] = None,
) -> None:
    payload = {"conditions": []}
    for condition in condition_list:
        domain_entries = []
        for domain in domains:
            checkpoint = selected_checkpoints.get(condition.key, {}).get(domain.key)
            step = checkpoint_steps_by_condition.get(condition.key, {}).get(domain.key, {}).get(checkpoint)
            run_dir = domain.run_dirs.get(condition.key)
            context = None
            if checkpoint_context_by_condition:
                context = (
                    checkpoint_context_by_condition.get(condition.key, {})
                    .get(domain.key, {})
                    .get(checkpoint)
                )
            if context and context.mode == "multi_source":
                source_entries = {}
                for source_domain, source_checkpoint in sorted(context.source_checkpoints.items()):
                    source_cfg = domain_lookup.get(source_domain) if domain_lookup else None
                    source_run_dir = source_cfg.run_dirs.get(condition.key) if source_cfg else None
                    source_step = infer_step(source_checkpoint, None)
                    source_path, source_path_kind = resolve_checkpoint_path(
                        source_run_dir,
                        source_checkpoint,
                        source_step,
                    )
                    source_model, source_model_source = resolve_model_name(
                        source_run_dir,
                        source_checkpoint,
                        source_step,
                    )
                    source_entries[source_domain] = {
                        "run_dir": source_run_dir,
                        "checkpoint": source_checkpoint,
                        "step": source_step,
                        "path": source_path,
                        "path_kind": source_path_kind,
                        "model_name": source_model,
                        "model_name_source": source_model_source,
                    }

                domain_entries.append(
                    {
                        "key": domain.key,
                        "label": domain.label,
                        "run_dir": run_dir,
                        "checkpoint": checkpoint,
                        "step": step,
                        "path": None,
                        "path_kind": "multi_source",
                        "model_name": None,
                        "model_name_source": None,
                        "source_checkpoints": source_entries,
                        "task_sources": context.task_sources,
                    }
                )
                continue

            if context and context.source_checkpoints:
                source_domain = next(iter(context.source_checkpoints))
                source_checkpoint = context.source_checkpoints[source_domain]
                source_cfg = domain_lookup.get(source_domain) if domain_lookup else None
                source_run_dir = source_cfg.run_dirs.get(condition.key) if source_cfg else run_dir
                source_step = infer_step(source_checkpoint, None)
                path, path_kind = resolve_checkpoint_path(source_run_dir, source_checkpoint, source_step)
                model_name, model_name_source = resolve_model_name(source_run_dir, source_checkpoint, source_step)
                domain_entries.append(
                    {
                        "key": domain.key,
                        "label": domain.label,
                        "run_dir": run_dir,
                        "checkpoint": checkpoint,
                        "step": step,
                        "path": path,
                        "path_kind": path_kind,
                        "model_name": model_name,
                        "model_name_source": model_name_source,
                        "source_domain": source_domain,
                        "source_checkpoint": source_checkpoint,
                        "task_sources": context.task_sources,
                    }
                )
                continue

            path, path_kind = resolve_checkpoint_path(run_dir, checkpoint, step)
            model_name, model_name_source = resolve_model_name(run_dir, checkpoint, step)
            domain_entries.append(
                {
                    "key": domain.key,
                    "label": domain.label,
                    "run_dir": run_dir,
                    "checkpoint": checkpoint,
                    "step": step,
                    "path": path,
                    "path_kind": path_kind,
                    "model_name": model_name,
                    "model_name_source": model_name_source,
                }
            )
        payload["conditions"].append(
            {
                "key": condition.key,
                "label": condition.label,
                "domains": domain_entries,
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def select_best_checkpoint(
    domain_scores: Dict[str, Dict[str, float]],
    prefer_intersection: bool = True,
) -> Tuple[Optional[str], Optional[float], Dict[str, Optional[float]]]:
    available = {domain: scores for domain, scores in domain_scores.items() if scores}
    if not available:
        return None, None, {}

    checkpoint_sets = [set(scores.keys()) for scores in available.values()]
    if prefer_intersection:
        candidate = set.intersection(*checkpoint_sets) if checkpoint_sets else set()
        if not candidate:
            candidate = set().union(*checkpoint_sets)
    else:
        candidate = set().union(*checkpoint_sets)

    best_checkpoint = None
    best_avg = None
    best_domains = -1
    for checkpoint in sorted(candidate):
        values = [scores[checkpoint] for scores in available.values() if checkpoint in scores]
        if not values:
            continue
        avg = float(np.mean(values))
        if best_avg is None or avg > best_avg or (math.isclose(avg, best_avg) and len(values) > best_domains):
            best_checkpoint = checkpoint
            best_avg = avg
            best_domains = len(values)

    selected_scores = {
        domain: scores.get(best_checkpoint) for domain, scores in available.items()
    }
    return best_checkpoint, best_avg, selected_scores


def select_best_checkpoint_by_task_average(
    domain_scores: Dict[str, Dict[str, float]],
    task_metrics_by_domain: Dict[str, Dict[str, Dict[str, float]]],
    prefer_intersection: bool = True,
) -> Tuple[Optional[str], Optional[float], Dict[str, Optional[float]]]:
    available = {domain: scores for domain, scores in domain_scores.items() if scores}
    if not available:
        return None, None, {}

    checkpoint_sets = [set(scores.keys()) for scores in available.values()]
    if prefer_intersection:
        candidate = set.intersection(*checkpoint_sets) if checkpoint_sets else set()
        if not candidate:
            candidate = set().union(*checkpoint_sets)
    else:
        candidate = set().union(*checkpoint_sets)

    best_checkpoint = None
    best_avg = None
    best_tasks = -1
    for checkpoint in sorted(candidate):
        task_values: List[float] = []
        for per_checkpoint in task_metrics_by_domain.values():
            tasks = per_checkpoint.get(checkpoint)
            if tasks:
                task_values.extend(tasks.values())
        if not task_values:
            continue
        avg = float(np.mean(task_values))
        if best_avg is None or avg > best_avg or (math.isclose(avg, best_avg) and len(task_values) > best_tasks):
            best_checkpoint = checkpoint
            best_avg = avg
            best_tasks = len(task_values)

    selected_scores = {
        domain: scores.get(best_checkpoint) for domain, scores in available.items()
    }
    return best_checkpoint, best_avg, selected_scores


def build_heatmap_matrix(
    selected_scores: Dict[str, Dict[str, Optional[float]]],
    base_scores: Dict[str, Optional[float]],
    row_keys: List[str],
    col_keys: List[str],
    include_average: bool = False,
    use_absolute_numbers: bool = False,
    average_over_benchmarks_individual: bool = False,
    overall_averages: Optional[Dict[str, Optional[float]]] = None,
    base_overall: Optional[float] = None,
) -> Tuple[np.ndarray, List[List[str]]]:
    matrix = np.full((len(row_keys), len(col_keys)), np.nan)
    labels: List[List[str]] = [["" for _ in col_keys] for _ in row_keys]
    avg_col = np.full((len(row_keys), 1), np.nan) if include_average else None

    for i, row_key in enumerate(row_keys):
        for j, col_key in enumerate(col_keys):
            score = selected_scores.get(row_key, {}).get(col_key)
            base = base_scores.get(col_key)
            if score is None or (not use_absolute_numbers and base is None):
                labels[i][j] = "N/A"
                continue
            if use_absolute_numbers:
                value = score * SCORE_SCALE
                matrix[i, j] = value
                labels[i][j] = f"{value:.1f}"
            else:
                delta = (score - base) * SCORE_SCALE
                matrix[i, j] = delta
                labels[i][j] = f"{delta:+.1f}"
        if include_average and avg_col is not None:
            if average_over_benchmarks_individual:
                overall_value = overall_averages.get(row_key) if overall_averages else None
                if use_absolute_numbers:
                    avg_value = overall_value
                else:
                    avg_value = None
                    if overall_value is not None and base_overall is not None:
                        avg_value = overall_value - base_overall
                if avg_value is None:
                    labels[i].append("N/A")
                else:
                    scaled = avg_value * SCORE_SCALE
                    avg_col[i, 0] = scaled
                    labels[i].append(f"{scaled:.1f}" if use_absolute_numbers else f"{scaled:+.1f}")
            else:
                values = []
                for col_key in col_keys:
                    score = selected_scores.get(row_key, {}).get(col_key)
                    base = base_scores.get(col_key)
                    if score is None or (not use_absolute_numbers and base is None):
                        continue
                    values.append(score if use_absolute_numbers else score - base)
                if values:
                    avg_value = float(np.mean(values)) * SCORE_SCALE
                    avg_col[i, 0] = avg_value
                    labels[i].append(f"{avg_value:.1f}" if use_absolute_numbers else f"{avg_value:+.1f}")
                else:
                    labels[i].append("N/A")
    if include_average and avg_col is not None:
        matrix = np.hstack([matrix, avg_col])
    return matrix, labels


def save_csv(
    path: Path,
    row_labels: List[str],
    col_labels: List[str],
    data: np.ndarray,
    labels: List[List[str]],
) -> None:
    lines = [",".join(["Training Domain"] + col_labels)]
    for i, row_label in enumerate(row_labels):
        row_cells = [labels[i][j] if not np.isnan(data[i, j]) else "N/A" for j in range(len(col_labels))]
        lines.append(",".join([row_label] + row_cells))
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_heatmap(
    output_path: Path,
    row_labels: List[str],
    col_labels: List[str],
    data: np.ndarray,
    labels: List[List[str]],
    dpi: int,
    title: str,
    use_absolute_numbers: bool = False,
    average_over_benchmarks_individual: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(1.35 * len(col_labels) + 2, 0.65 * len(row_labels) + 2))
    if use_absolute_numbers:
        cmap = plt.cm.viridis.copy()
        finite = data[np.isfinite(data)]
        if finite.size:
            vmin = float(np.min(finite))
            vmax = float(np.max(finite))
            if math.isclose(vmin, vmax):
                vmin = max(0.0, vmin - 1.0)
                vmax = vmin + 1.0
        else:
            vmin, vmax = 0.0, 1.0
        norm = Normalize(vmin=vmin, vmax=vmax)
        text_threshold = vmin + 0.6 * (vmax - vmin)
    else:
        max_abs = float(np.nanmax(np.abs(data))) if np.isfinite(data).any() else 1.0
        vmax = max_abs if max_abs > 0 else 1.0
        vmin = -vmax
        cmap = plt.cm.coolwarm.copy()
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)
        text_threshold = 0.45 * max_abs
    cmap.set_bad(color="#d9d9d9")
    masked = np.ma.masked_invalid(data)
    im = ax.imshow(masked, cmap=cmap, norm=norm)

    ax.set_xticks(range(len(col_labels)))
    ax.set_yticks(range(len(row_labels)))
    ax.set_xticklabels(col_labels, rotation=25, ha="right")
    ax.set_yticklabels(row_labels)
    ax.set_xlabel("Evaluation Domain")
    ax.set_ylabel("Training Data Domain")
    ax.set_title(title)

    for i in range(len(row_labels)):
        for j in range(len(col_labels)):
            value = data[i, j]
            label = labels[i][j]
            if np.isnan(value):
                color = "#555555"
            else:
                if use_absolute_numbers:
                    color = "white" if value >= text_threshold else "black"
                else:
                    color = "white" if abs(value) >= text_threshold else "black"
            ax.text(j, i, label, ha="center", va="center", fontsize=9, color=color)

    cbar = fig.colorbar(im, ax=ax)
    if average_over_benchmarks_individual:
        cbar.set_label("Benchmark Average")
    else:
        cbar.set_label("Score (x100)" if use_absolute_numbers else "Absolute change vs base (points)")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi, facecolor="white")
    plt.close(fig)


def build_domain_task_order(domains: List[DomainConfig]) -> Dict[str, List[str]]:
    domain_task_order: Dict[str, List[str]] = {}
    for domain in domains:
        order: List[str] = []
        seen: set[str] = set()
        for task in domain.tasks:
            canonical = canonical_task_name(task)
            if canonical not in seen:
                order.append(canonical)
                seen.add(canonical)
        domain_task_order[domain.key] = order
    return domain_task_order


def pick_checkpoint_for_domain(
    domain_scores: Dict[str, Dict[str, float]],
    checkpoint_steps: Dict[str, Dict[str, Optional[int]]],
    domain_key: str,
    global_checkpoint: str,
) -> Optional[str]:
    if not global_checkpoint:
        return None
    step = None
    stripped = global_checkpoint.strip()
    if stripped.isdigit():
        step = int(stripped)

    scores = domain_scores.get(domain_key, {})
    steps = checkpoint_steps.get(domain_key, {})

    if step is not None:
        matches = [ckpt for ckpt, ckpt_step in steps.items() if ckpt_step == step]
        if matches:
            return sorted(matches)[0]
        for ckpt in sorted(scores.keys()):
            if infer_step(ckpt, None) == step:
                return ckpt

    if stripped in scores:
        return stripped
    return None


def collect_selected_task_metrics(
    condition_list: List[Condition],
    domains: List[DomainConfig],
    task_metrics_by_condition: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    selected_checkpoints: Dict[str, Dict[str, Optional[str]]],
) -> Dict[str, Dict[str, Dict[str, float]]]:
    selected_task_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}
    for condition in condition_list:
        per_domain: Dict[str, Dict[str, float]] = {}
        for domain in domains:
            checkpoint = selected_checkpoints.get(condition.key, {}).get(domain.key)
            if not checkpoint:
                per_domain[domain.key] = {}
                continue
            per_checkpoint = task_metrics_by_condition.get(condition.key, {}).get(domain.key, {})
            per_domain[domain.key] = per_checkpoint.get(checkpoint, {})
        selected_task_metrics[condition.key] = per_domain
    return selected_task_metrics


def suppress_incomplete_domain_scores(
    condition_list: List[Condition],
    domains: List[DomainConfig],
    domain_task_order: Dict[str, List[str]],
    selected_task_metrics: Dict[str, Dict[str, Dict[str, float]]],
    selected_scores: Dict[str, Dict[str, Optional[float]]],
    condition_keys: set[str],
) -> Dict[str, Dict[str, List[str]]]:
    incomplete: Dict[str, Dict[str, List[str]]] = {}
    if not condition_keys:
        return incomplete

    for condition in condition_list:
        if condition.key not in condition_keys:
            continue
        for domain in domains:
            task_values = selected_task_metrics.get(condition.key, {}).get(domain.key, {})
            required_tasks = domain_task_order.get(domain.key, [])
            missing = [task for task in required_tasks if task_values.get(task) is None]
            if not missing:
                continue
            incomplete.setdefault(condition.key, {})[domain.key] = missing
            if condition.key in selected_scores:
                selected_scores[condition.key][domain.key] = None
    return incomplete


def enforce_fair_domain_tasks(
    condition_list: List[Condition],
    domains: List[DomainConfig],
    domain_task_order: Dict[str, List[str]],
    selected_task_metrics: Dict[str, Dict[str, Dict[str, float]]],
    selected_scores: Optional[Dict[str, Dict[str, Optional[float]]]] = None,
) -> Dict[str, Dict[str, set[str]]]:
    unfair_details: Dict[str, Dict[str, set[str]]] = {}
    for domain in domains:
        task_order = domain_task_order.get(domain.key, [])
        per_condition_sets: List[set[str]] = []
        per_condition_map: Dict[str, set[str]] = {}
        for condition in condition_list:
            task_values = selected_task_metrics.get(condition.key, {}).get(domain.key, {})
            present = {task for task in task_order if task_values.get(task) is not None}
            per_condition_sets.append(present)
            per_condition_map[condition.key] = present
        if not per_condition_sets:
            continue
        first = per_condition_sets[0]
        if any(task_set != first for task_set in per_condition_sets[1:]):
            unfair_details[domain.key] = per_condition_map
            for condition in condition_list:
                selected_task_metrics.get(condition.key, {})[domain.key] = {}
                if selected_scores is not None:
                    if condition.key in selected_scores:
                        selected_scores[condition.key][domain.key] = None
    return unfair_details


def compute_domain_and_overall_averages(
    condition_list: List[Condition],
    domains: List[DomainConfig],
    domain_task_order: Dict[str, List[str]],
    selected_task_metrics: Dict[str, Dict[str, Dict[str, float]]],
    require_complete_domain_average_keys: Optional[set[str]] = None,
) -> Tuple[Dict[str, Dict[str, Optional[float]]], Dict[str, Optional[float]]]:
    domain_averages: Dict[str, Dict[str, Optional[float]]] = {}
    overall_averages: Dict[str, Optional[float]] = {}
    common_tasks: List[Tuple[str, str]] = []
    inconsistent_missing = False
    strict_keys = require_complete_domain_average_keys or set()
    for domain in domains:
        for task in domain_task_order.get(domain.key, []):
            presence = []
            for condition in condition_list:
                value = selected_task_metrics.get(condition.key, {}).get(domain.key, {}).get(task)
                presence.append(value is not None)
            if any(presence) and not all(presence):
                inconsistent_missing = True
            elif all(presence):
                common_tasks.append((domain.key, task))
    for condition in condition_list:
        require_complete_domain_average = condition.key in strict_keys
        per_domain: Dict[str, Optional[float]] = {}
        missing_any = False
        overall_values: List[float] = []
        for domain in domains:
            domain_values: List[float] = []
            missing_in_domain = False
            for task in domain_task_order.get(domain.key, []):
                value = selected_task_metrics.get(condition.key, {}).get(domain.key, {}).get(task)
                if value is None:
                    missing_any = True
                    missing_in_domain = True
                else:
                    domain_values.append(value)
                    overall_values.append(value)
            if require_complete_domain_average and missing_in_domain:
                per_domain[domain.key] = None
            else:
                per_domain[domain.key] = mean_value(domain_values)
        if inconsistent_missing:
            overall_averages[condition.key] = mean_value(overall_values) if overall_values and not missing_any else None
        else:
            common_values: List[float] = []
            for domain_key, task in common_tasks:
                value = selected_task_metrics.get(condition.key, {}).get(domain_key, {}).get(task)
                if value is not None:
                    common_values.append(value)
            overall_averages[condition.key] = mean_value(common_values) if common_values else None
        domain_averages[condition.key] = per_domain
    return domain_averages, overall_averages


def report_filtered_checkpoint_steps(
    condition_list: List[Condition],
    domains: List[DomainConfig],
    domain_scores_by_condition: Dict[str, Dict[str, Dict[str, float]]],
    checkpoint_steps_by_condition: Dict[str, Dict[str, Dict[str, Optional[int]]]],
    base_key: str,
) -> None:
    label_by_key = {condition.key: condition.label for condition in condition_list}
    non_base_conditions = [condition for condition in condition_list if condition.key != base_key]
    if not non_base_conditions:
        return

    print("[info] Checkpoint step filtering summary (excluding base condition):")
    steps_by_condition: Dict[str, set[int]] = {}
    for condition in non_base_conditions:
        numeric_steps: set[int] = set()
        for domain in domains:
            checkpoints = domain_scores_by_condition.get(condition.key, {}).get(domain.key, {})
            checkpoint_steps = checkpoint_steps_by_condition.get(condition.key, {}).get(domain.key, {})
            for checkpoint in checkpoints:
                step = checkpoint_steps.get(checkpoint)
                if step is None:
                    step = infer_step(checkpoint, None)
                if step is not None:
                    numeric_steps.add(step)
        steps_by_condition[condition.key] = numeric_steps

    all_steps = sorted({step for steps in steps_by_condition.values() for step in steps})
    if not all_steps:
        print("[info] No numeric checkpoint steps found.")
        return

    all_steps_text = ", ".join(str(step) for step in all_steps)
    print(f"[info] All steps considered = [{all_steps_text}]")
    for condition in non_base_conditions:
        present_steps = steps_by_condition.get(condition.key, set())
        filtered_steps = sorted(step for step in all_steps if step not in present_steps)
        label = label_by_key.get(condition.key, condition.key)
        if not filtered_steps:
            print(f"[info]   {label}: no filtered steps.")
            continue
        filtered_text = ", ".join(str(step) for step in filtered_steps)
        print(f"[warn]   {label}: filtered out from consideration -> [{filtered_text}]")


def summarize_items(items: Iterable[str], limit: int = 8) -> str:
    unique = sorted({item for item in items if item})
    if not unique:
        return "-"
    if len(unique) <= limit:
        return ", ".join(unique)
    return ", ".join(unique[:limit]) + f", +{len(unique) - limit} more"


def report_na_domain_reasons(
    conditions: List[Condition],
    domains: List[DomainConfig],
    selected_scores: Dict[str, Dict[str, Optional[float]]],
    base_scores: Dict[str, Optional[float]],
    selected_checkpoints: Dict[str, Dict[str, Optional[str]]],
    domain_scores_by_condition: Dict[str, Dict[str, Dict[str, float]]],
    task_metrics_by_condition: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    incomplete_by_condition: Dict[str, Dict[str, List[str]]],
    unfair_details: Dict[str, Dict[str, set[str]]],
    use_absolute_numbers: bool,
    global_checkpoint: Optional[str] = None,
    base_key: str = "base",
) -> None:
    domain_by_key = {domain.key: domain for domain in domains}

    def missing_score_reason(condition_key: str, domain_key: str) -> str:
        unfair_domain = unfair_details.get(domain_key, {})
        if condition_key in unfair_domain:
            per_condition_present = unfair_domain
            union_tasks: set[str] = set()
            for tasks in per_condition_present.values():
                union_tasks |= tasks
            present = per_condition_present.get(condition_key, set())
            missing = sorted(union_tasks - present)
            return (
                "Fairness enforcement suppressed this domain because compared conditions do not share the same "
                f"benchmark set here (present={len(present)}/{len(union_tasks)}, "
                f"missing=[{summarize_items(missing)}])."
            )

        missing_tasks = incomplete_by_condition.get(condition_key, {}).get(domain_key)
        if missing_tasks:
            checkpoint = selected_checkpoints.get(condition_key, {}).get(domain_key)
            checkpoint_text = checkpoint if checkpoint else "-"
            return (
                f"Selected checkpoint '{checkpoint_text}' is missing required benchmark(s) "
                f"[{summarize_items(missing_tasks)}], so this domain score is intentionally disabled."
            )

        checkpoint = selected_checkpoints.get(condition_key, {}).get(domain_key)
        domain_scores = domain_scores_by_condition.get(condition_key, {}).get(domain_key, {})
        per_checkpoint_metrics = task_metrics_by_condition.get(condition_key, {}).get(domain_key, {})
        run_dir = domain_by_key.get(domain_key).run_dirs.get(condition_key) if domain_key in domain_by_key else None

        if not checkpoint:
            if not run_dir:
                return (
                    "No run directory is configured for this condition/domain "
                    "(config has missing or empty run_dirs entry)."
                )
            run_path = Path(run_dir)
            if not run_path.exists():
                return f"Configured run directory does not exist on disk: {run_dir}."
            if global_checkpoint and domain_scores:
                return (
                    f"Global checkpoint '{global_checkpoint}' was requested, but this domain only has "
                    f"[{summarize_items(domain_scores.keys())}] after filtering and no name/step match."
                )
            if not domain_scores:
                return (
                    "No usable checkpoints remained after filtering for this domain "
                    "(missing required benchmarks/results payload, max-step filtering, or empty inputs)."
                )
            return (
                "No checkpoint was selected for this domain despite available checkpoints "
                f"[{summarize_items(domain_scores.keys())}]."
            )

        if checkpoint not in domain_scores:
            if not domain_scores:
                return (
                    f"Selected checkpoint '{checkpoint}' is unavailable because this domain has no usable "
                    "checkpoints after filtering."
                )
            return (
                f"Selected checkpoint '{checkpoint}' is not available in this domain; available checkpoints are "
                f"[{summarize_items(domain_scores.keys())}]."
            )

        if checkpoint not in per_checkpoint_metrics:
            return f"Checkpoint '{checkpoint}' has no task metrics payload for this domain."

        return (
            f"Score from checkpoint '{checkpoint}' was suppressed by a post-selection consistency rule."
        )

    na_entries: List[Tuple[str, str, str]] = []
    for condition in conditions:
        if condition.key == base_key:
            continue
        for domain in domains:
            score = selected_scores.get(condition.key, {}).get(domain.key)
            base = base_scores.get(domain.key)
            is_na = score is None or (not use_absolute_numbers and base is None)
            if not is_na:
                continue
            if score is None:
                reason = missing_score_reason(condition.key, domain.key)
            else:
                base_reason = missing_score_reason(base_key, domain.key)
                reason = (
                    "Delta mode requires a base score for this domain, but the base condition is N/A. "
                    f"Base reason: {base_reason}"
                )
            na_entries.append((condition.label, domain.label, reason))

    if not na_entries:
        return

    print("[info] Detailed reasons for N/A evaluation-domain entries:")
    for condition_label, domain_label, reason in na_entries:
        print(f"[info]   {condition_label} | {domain_label}: {reason}")


def format_value(value: Optional[float]) -> str:
    return "-" if value is None else f"{value * SCORE_SCALE:.1f}"


def format_delta(value: Optional[float]) -> str:
    return "-" if value is None else f"{value * SCORE_SCALE:+.1f}"


def format_value_with_delta(value: Optional[float], base_value: Optional[float]) -> str:
    if value is None or base_value is None:
        return "-"
    delta = value - base_value
    return f"{value * SCORE_SCALE:.1f} ({delta * SCORE_SCALE:+.1f})"


def write_markdown_table_full(
    output_path: Path,
    condition_list: List[Condition],
    domains: List[DomainConfig],
    domain_task_order: Dict[str, List[str]],
    selected_task_metrics: Dict[str, Dict[str, Dict[str, float]]],
    domain_averages: Dict[str, Dict[str, Optional[float]]],
    overall_averages: Dict[str, Optional[float]],
) -> None:
    headers = ["Model"]
    for domain in domains:
        for task_name in domain_task_order.get(domain.key, []):
            headers.append(f"{domain.label}: {task_name}")
        headers.append(f"{domain.label} Avg")
    headers.append("Overall Avg")

    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for condition in condition_list:
        row_values = [condition.label]
        for domain in domains:
            for task_name in domain_task_order.get(domain.key, []):
                value = selected_task_metrics.get(condition.key, {}).get(domain.key, {}).get(task_name)
                row_values.append(format_value(value))
            domain_avg = domain_averages.get(condition.key, {}).get(domain.key)
            row_values.append(format_value(domain_avg))
        row_values.append(format_value(overall_averages.get(condition.key)))
        lines.append("| " + " | ".join(row_values) + " |")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv_table_full(
    output_path: Path,
    condition_list: List[Condition],
    domains: List[DomainConfig],
    domain_task_order: Dict[str, List[str]],
    selected_task_metrics: Dict[str, Dict[str, Dict[str, float]]],
    domain_averages: Dict[str, Dict[str, Optional[float]]],
    overall_averages: Dict[str, Optional[float]],
) -> None:
    headers = ["Model"]
    for domain in domains:
        for task_name in domain_task_order.get(domain.key, []):
            headers.append(f"{domain.label}: {task_name}")
        headers.append(f"{domain.label} Avg")
    headers.append("Overall Avg")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for condition in condition_list:
            row_values = [condition.label]
            for domain in domains:
                for task_name in domain_task_order.get(domain.key, []):
                    value = selected_task_metrics.get(condition.key, {}).get(domain.key, {}).get(task_name)
                    row_values.append(format_value(value))
                domain_avg = domain_averages.get(condition.key, {}).get(domain.key)
                row_values.append(format_value(domain_avg))
            row_values.append(format_value(overall_averages.get(condition.key)))
            writer.writerow(row_values)


def write_markdown_table_full_delta(
    output_path: Path,
    condition_list: List[Condition],
    domains: List[DomainConfig],
    domain_task_order: Dict[str, List[str]],
    selected_task_metrics: Dict[str, Dict[str, Dict[str, float]]],
    domain_averages: Dict[str, Dict[str, Optional[float]]],
    overall_averages: Dict[str, Optional[float]],
    base_key: str,
) -> None:
    headers = ["Model"]
    for domain in domains:
        for task_name in domain_task_order.get(domain.key, []):
            headers.append(f"{domain.label}: {task_name}")
        headers.append(f"{domain.label} Avg")
    headers.append("Overall Avg")

    base_task_metrics = selected_task_metrics.get(base_key, {})
    base_domain_avgs = domain_averages.get(base_key, {})
    base_overall = overall_averages.get(base_key)

    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for condition in condition_list:
        row_values = [condition.label]
        for domain in domains:
            for task_name in domain_task_order.get(domain.key, []):
                value = selected_task_metrics.get(condition.key, {}).get(domain.key, {}).get(task_name)
                base_value = base_task_metrics.get(domain.key, {}).get(task_name)
                delta = None if value is None or base_value is None else value - base_value
                row_values.append(format_delta(delta))
            domain_avg = domain_averages.get(condition.key, {}).get(domain.key)
            base_domain_avg = base_domain_avgs.get(domain.key)
            delta = None if domain_avg is None or base_domain_avg is None else domain_avg - base_domain_avg
            row_values.append(format_delta(delta))

        overall_avg = overall_averages.get(condition.key)
        delta = None if overall_avg is None or base_overall is None else overall_avg - base_overall
        row_values.append(format_delta(delta))
        lines.append("| " + " | ".join(row_values) + " |")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv_table_full_delta(
    output_path: Path,
    condition_list: List[Condition],
    domains: List[DomainConfig],
    domain_task_order: Dict[str, List[str]],
    selected_task_metrics: Dict[str, Dict[str, Dict[str, float]]],
    domain_averages: Dict[str, Dict[str, Optional[float]]],
    overall_averages: Dict[str, Optional[float]],
    base_key: str,
) -> None:
    headers = ["Model"]
    for domain in domains:
        for task_name in domain_task_order.get(domain.key, []):
            headers.append(f"{domain.label}: {task_name}")
        headers.append(f"{domain.label} Avg")
    headers.append("Overall Avg")

    base_task_metrics = selected_task_metrics.get(base_key, {})
    base_domain_avgs = domain_averages.get(base_key, {})
    base_overall = overall_averages.get(base_key)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for condition in condition_list:
            row_values = [condition.label]
            for domain in domains:
                for task_name in domain_task_order.get(domain.key, []):
                    value = selected_task_metrics.get(condition.key, {}).get(domain.key, {}).get(task_name)
                    base_value = base_task_metrics.get(domain.key, {}).get(task_name)
                    delta = None if value is None or base_value is None else value - base_value
                    row_values.append(format_delta(delta))
                domain_avg = domain_averages.get(condition.key, {}).get(domain.key)
                base_domain_avg = base_domain_avgs.get(domain.key)
                delta = None if domain_avg is None or base_domain_avg is None else domain_avg - base_domain_avg
                row_values.append(format_delta(delta))
            overall_avg = overall_averages.get(condition.key)
            delta = None if overall_avg is None or base_overall is None else overall_avg - base_overall
            row_values.append(format_delta(delta))
            writer.writerow(row_values)


def write_markdown_table_domain_summary(
    output_path: Path,
    condition_list: List[Condition],
    domains: List[DomainConfig],
    domain_averages: Dict[str, Dict[str, Optional[float]]],
    overall_averages: Dict[str, Optional[float]],
    base_key: str,
) -> None:
    headers = ["Model"]
    for domain in domains:
        headers.append(f"{domain.label} Avg")
    headers.append("Overall Avg")

    base_domain_avgs = domain_averages.get(base_key, {})
    base_overall = overall_averages.get(base_key)

    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")

    for condition in condition_list:
        row_values = [condition.label]
        for domain in domains:
            value = domain_averages.get(condition.key, {}).get(domain.key)
            base_value = base_domain_avgs.get(domain.key)
            row_values.append(format_value_with_delta(value, base_value))
        row_values.append(format_value_with_delta(overall_averages.get(condition.key), base_overall))
        lines.append("| " + " | ".join(row_values) + " |")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv_table_domain_summary(
    output_path: Path,
    condition_list: List[Condition],
    domains: List[DomainConfig],
    domain_averages: Dict[str, Dict[str, Optional[float]]],
    overall_averages: Dict[str, Optional[float]],
    base_key: str,
) -> None:
    headers = ["Model"]
    for domain in domains:
        headers.append(f"{domain.label} Avg")
    headers.append("Overall Avg")

    base_domain_avgs = domain_averages.get(base_key, {})
    base_overall = overall_averages.get(base_key)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for condition in condition_list:
            row_values = [condition.label]
            for domain in domains:
                value = domain_averages.get(condition.key, {}).get(domain.key)
                base_value = base_domain_avgs.get(domain.key)
                row_values.append(format_value_with_delta(value, base_value))
            row_values.append(format_value_with_delta(overall_averages.get(condition.key), base_overall))
            writer.writerow(row_values)


def parse_conditions(raw_conditions: object) -> List[Condition]:
    if not isinstance(raw_conditions, list):
        raise ValueError("conditions must be a list")
    conditions: List[Condition] = []
    for entry in raw_conditions:
        if isinstance(entry, str):
            conditions.append(Condition(entry, entry))
        elif isinstance(entry, dict):
            key = entry.get("key")
            if not key:
                raise ValueError("Condition entries must include a 'key'.")
            label = entry.get("label") or key
            conditions.append(Condition(str(key), str(label)))
        else:
            raise ValueError("Condition entries must be strings or objects.")
    return conditions


def normalize_run_dirs(raw_run_dirs: object) -> Dict[str, Optional[str]]:
    if not isinstance(raw_run_dirs, dict):
        return {}
    normalized: Dict[str, Optional[str]] = {}
    for key, value in raw_run_dirs.items():
        if value is None:
            normalized[str(key)] = None
        elif isinstance(value, str):
            trimmed = value.strip()
            normalized[str(key)] = trimmed if trimmed else None
        else:
            normalized[str(key)] = None
    return normalized


def parse_domains(raw_domains: object) -> List[DomainConfig]:
    if not isinstance(raw_domains, list):
        raise ValueError("domains must be a list")
    domains: List[DomainConfig] = []
    for entry in raw_domains:
        if not isinstance(entry, dict):
            raise ValueError("Domain entries must be objects.")
        key = entry.get("key")
        if not key:
            raise ValueError("Domain entries must include a 'key'.")
        label = entry.get("label") or key
        tasks = entry.get("tasks")
        if not isinstance(tasks, list) or not tasks:
            raise ValueError(f"Domain '{key}' must include a non-empty task list.")
        metric_overrides = entry.get("metric_overrides")
        if metric_overrides is None:
            metric_overrides = {}
        if not isinstance(metric_overrides, dict):
            raise ValueError(f"Domain '{key}' metric_overrides must be a dict.")
        run_dirs = normalize_run_dirs(entry.get("run_dirs"))
        domains.append(
            DomainConfig(
                key=str(key),
                label=str(label),
                tasks=[str(task) for task in tasks],
                run_dirs=run_dirs,
                metric_overrides={str(k): str(v) for k, v in metric_overrides.items()},
            )
        )
    return domains


def load_config(args: argparse.Namespace) -> Tuple[str, str, str, List[Condition], List[DomainConfig]]:
    if args.config and args.config_json:
        raise SystemExit("Use only one of --config or --config-json.")

    user_config = None
    if args.config_json:
        user_config = json.loads(args.config_json)
    elif args.config:
        user_config = read_json(Path(args.config))

    config = DEFAULT_CONFIG.copy()
    if user_config is not None:
        if not isinstance(user_config, dict):
            raise SystemExit("Config must be a JSON object.")
        config.update(user_config)

    title = str(config.get("title") or "Domain Transfer (absolute vs base, x100)")
    base_key = str(config.get("base_key") or "base")
    base_label = str(config.get("base_label") or "Base")
    conditions = parse_conditions(config.get("conditions") or [])
    domains = parse_domains(config.get("domains") or [])

    if not domains:
        raise SystemExit("No domains configured. Provide --config or --config-json.")
    if not conditions:
        raise SystemExit("No conditions configured. Provide --config or --config-json.")

    return title, base_key, base_label, conditions, domains


def build_source_task_requirements(
    domains: List[DomainConfig],
    placements_by_domain: Dict[str, List[TaskPlacement]],
) -> Dict[str, List[str]]:
    ordered: Dict[str, List[str]] = {}
    seen: Dict[str, set[str]] = {}
    for domain in domains:
        for placement in placements_by_domain.get(domain.key, []):
            source_domain = placement.source_domain
            if source_domain not in ordered:
                ordered[source_domain] = []
                seen[source_domain] = set()
            if placement.task not in seen[source_domain]:
                ordered[source_domain].append(placement.task)
                seen[source_domain].add(placement.task)
    return ordered


def compute_moved_aware_scores_for_condition(
    condition: Condition,
    domains: List[DomainConfig],
    domain_lookup: Dict[str, DomainConfig],
    placements_by_domain: Dict[str, List[TaskPlacement]],
    max_step: Optional[int],
    check_chart_qa_pro_folder: bool = False,
    allow_partial_benchmark_coverage: bool = False,
    consider_checkpoints_after: Optional[Tuple[str, int]] = None,
) -> Tuple[
    Dict[str, Dict[str, float]],
    Dict[str, Dict[str, Dict[str, float]]],
    Dict[str, Dict[str, Optional[int]]],
    Dict[str, Dict[str, DomainCheckpointContext]],
]:
    source_task_requirements = build_source_task_requirements(domains, placements_by_domain)
    source_task_metrics: Dict[str, Dict[str, Dict[str, float]]] = {}
    source_steps: Dict[str, Dict[str, Optional[int]]] = {}

    for source_domain, tasks in source_task_requirements.items():
        source_cfg = domain_lookup.get(source_domain)
        source_run_dir = source_cfg.run_dirs.get(condition.key) if source_cfg else None
        _, task_metrics, checkpoint_steps = compute_domain_task_scores(
            source_run_dir,
            condition.key,
            tasks,
            source_cfg.metric_overrides if source_cfg else {},
            max_step,
            check_chart_qa_pro_folder=check_chart_qa_pro_folder,
            allow_partial_benchmark_coverage=allow_partial_benchmark_coverage,
            consider_checkpoints_after=consider_checkpoints_after,
        )
        source_task_metrics[source_domain] = task_metrics
        source_steps[source_domain] = checkpoint_steps

    per_domain_scores: Dict[str, Dict[str, float]] = {}
    per_domain_tasks: Dict[str, Dict[str, Dict[str, float]]] = {}
    per_domain_steps: Dict[str, Dict[str, Optional[int]]] = {}
    per_domain_contexts: Dict[str, Dict[str, DomainCheckpointContext]] = {}
    for domain in domains:
        placements = placements_by_domain.get(domain.key, [])
        scores, task_metrics, checkpoint_steps, contexts = assemble_domain_task_scores_from_sources(
            condition.label,
            domain.label,
            placements,
            source_task_metrics,
            source_steps,
        )
        per_domain_scores[domain.key] = scores
        per_domain_tasks[domain.key] = task_metrics
        per_domain_steps[domain.key] = checkpoint_steps
        per_domain_contexts[domain.key] = contexts
    return per_domain_scores, per_domain_tasks, per_domain_steps, per_domain_contexts


def main() -> None:
    args = parse_args()
    consider_checkpoints_after = parse_consider_checkpoints_after_arg(args.consider_checkpoints_after)
    if consider_checkpoints_after:
        run_dir_name, threshold = consider_checkpoints_after
        print(
            f"[info] Applying scoped checkpoint filter: run_dir key or basename '{run_dir_name}' "
            f"keeps numeric steps > {threshold}."
        )
    title, base_key, base_label, conditions, domains = load_config(args)
    domain_lookup = {domain.key: domain for domain in domains}
    benchmark_domain_mapping = parse_benchmark_domain_mapping(args.benchmark_domain_mapping or [])
    task_placements_by_domain, has_moved_tasks = build_task_placements(domains, benchmark_domain_mapping)

    include_condition_keys = {
        key.strip()
        for entry in (args.include_conditions or [])
        for key in entry.split(",")
        if key.strip()
    }
    if include_condition_keys:
        conditions = [condition for condition in conditions if condition.key in include_condition_keys]
        if not conditions:
            raise SystemExit("No conditions matched --include-conditions.")

    condition_list = [Condition(base_key, base_label)] + conditions
    per_domain_best_keys = {
        key.strip()
        for entry in (args.per_domain_best or [])
        for key in entry.split(",")
        if key.strip()
    }
    save_all_keys = {
        key.strip()
        for entry in (args.save_all or [])
        for key in entry.split(",")
        if key.strip()
    }
    unknown_keys = per_domain_best_keys - {condition.key for condition in condition_list}
    if unknown_keys:
        print(f"[warn] Unknown --per-domain-best key(s): {', '.join(sorted(unknown_keys))}")
        per_domain_best_keys -= unknown_keys
    run_dir_keys = {key for domain in domains for key in domain.run_dirs}
    unknown_save_all = save_all_keys - run_dir_keys
    if unknown_save_all:
        print(f"[warn] Unknown --save-all key(s): {', '.join(sorted(unknown_save_all))}")

    domain_scores_by_condition: Dict[str, Dict[str, Dict[str, float]]] = {}
    task_metrics_by_condition: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    checkpoint_steps_by_condition: Dict[str, Dict[str, Dict[str, Optional[int]]]] = {}
    checkpoint_context_by_condition: Dict[str, Dict[str, Dict[str, DomainCheckpointContext]]] = {}
    for condition in condition_list:
        allow_partial_for_condition = (
            args.allow_partial_benchmarks_for_per_domain_best
            and condition.key in per_domain_best_keys
        )
        if has_moved_tasks:
            (
                per_domain_scores,
                per_domain_tasks,
                per_domain_steps,
                per_domain_contexts,
            ) = compute_moved_aware_scores_for_condition(
                condition,
                domains,
                domain_lookup,
                task_placements_by_domain,
                args.max_step,
                check_chart_qa_pro_folder=args.check_chart_qa_pro_folder,
                allow_partial_benchmark_coverage=allow_partial_for_condition,
                consider_checkpoints_after=consider_checkpoints_after,
            )
            checkpoint_context_by_condition[condition.key] = per_domain_contexts
        else:
            per_domain_scores = {}
            per_domain_tasks = {}
            per_domain_steps = {}
            per_domain_contexts: Dict[str, Dict[str, DomainCheckpointContext]] = {}
            for domain in domains:
                run_dir = domain.run_dirs.get(condition.key)
                scores, task_metrics, checkpoint_steps = compute_domain_task_scores(
                    run_dir,
                    condition.key,
                    domain.tasks,
                    domain.metric_overrides,
                    args.max_step,
                    check_chart_qa_pro_folder=args.check_chart_qa_pro_folder,
                    allow_partial_benchmark_coverage=allow_partial_for_condition,
                    consider_checkpoints_after=consider_checkpoints_after,
                )
                per_domain_scores[domain.key] = scores
                per_domain_tasks[domain.key] = task_metrics
                per_domain_steps[domain.key] = checkpoint_steps
                per_domain_contexts[domain.key] = {}
            checkpoint_context_by_condition[condition.key] = per_domain_contexts

        domain_scores_by_condition[condition.key] = per_domain_scores
        task_metrics_by_condition[condition.key] = per_domain_tasks
        checkpoint_steps_by_condition[condition.key] = per_domain_steps

    report_filtered_checkpoint_steps(
        condition_list,
        domains,
        domain_scores_by_condition,
        checkpoint_steps_by_condition,
        base_key,
    )

    selected_scores: Dict[str, Dict[str, Optional[float]]] = {}
    selected_checkpoints: Dict[str, Dict[str, Optional[str]]] = {}
    prefer_intersection = not args.disable_across_conditions_intersection
    if not prefer_intersection:
        print("[info] Using union-only checkpoint candidates (intersection preference disabled).")
    if args.global_checkpoint:
        global_checkpoint = args.global_checkpoint.strip()
        print(f"[info] Using global checkpoint selection: {global_checkpoint}")
        for condition in condition_list:
            selected_checkpoints[condition.key] = {}
            per_domain_scores: Dict[str, Optional[float]] = {}
            for domain in domains:
                ckpt = pick_checkpoint_for_domain(
                    domain_scores_by_condition[condition.key],
                    checkpoint_steps_by_condition[condition.key],
                    domain.key,
                    global_checkpoint,
                )
                if ckpt:
                    per_domain_scores[domain.key] = (
                        domain_scores_by_condition[condition.key].get(domain.key, {}).get(ckpt)
                    )
                    selected_checkpoints[condition.key][domain.key] = ckpt
                    print(f"[info] {condition.label} ({domain.label}): {ckpt}")
                else:
                    per_domain_scores[domain.key] = None
                    selected_checkpoints[condition.key][domain.key] = None
                    print(f"[warn] {condition.label} ({domain.label}): checkpoint not found.")
            selected_scores[condition.key] = per_domain_scores
    else:
        for condition in condition_list:
            selected_checkpoints[condition.key] = {}
            if condition.key == base_key or condition.key in per_domain_best_keys:
                per_domain_scores = {}
                for domain in domains:
                    domain_scores = domain_scores_by_condition[condition.key].get(domain.key, {})
                    best_ckpt, best_avg, scores_at_best = select_best_checkpoint(
                        {domain.key: domain_scores},
                        prefer_intersection=prefer_intersection,
                    )
                    per_domain_scores[domain.key] = scores_at_best.get(domain.key)
                    selected_checkpoints[condition.key][domain.key] = best_ckpt
                    if best_ckpt:
                        avg_text = f"{best_avg:.4f}" if best_avg is not None else "n/a"
                        print(f"[info] {condition.label} ({domain.label}): {best_ckpt} (avg={avg_text})")
                    else:
                        print(f"[warn] {condition.label} ({domain.label}): no checkpoints found.")
                selected_scores[condition.key] = per_domain_scores
            elif args.best_in_domain and condition.key in domain_lookup:
                in_domain = domain_lookup[condition.key]
                domain_scores = domain_scores_by_condition[condition.key].get(in_domain.key, {})
                best_ckpt, best_avg, _ = select_best_checkpoint(
                    {in_domain.key: domain_scores},
                    prefer_intersection=prefer_intersection,
                )
                per_domain_scores = {}
                for domain in domains:
                    per_domain_scores[domain.key] = (
                        domain_scores_by_condition[condition.key].get(domain.key, {}).get(best_ckpt)
                    )
                    selected_checkpoints[condition.key][domain.key] = best_ckpt
                selected_scores[condition.key] = per_domain_scores
                if best_ckpt:
                    avg_text = f"{best_avg:.4f}" if best_avg is not None else "n/a"
                    print(f"[info] {condition.label} (in-domain: {in_domain.label}): {best_ckpt} (avg={avg_text})")
                else:
                    print(f"[warn] {condition.label} (in-domain: {in_domain.label}): no checkpoints found.")
            else:
                if args.average_over_benchmarks_individual:
                    best_ckpt, best_avg, scores_at_best = select_best_checkpoint_by_task_average(
                        domain_scores_by_condition[condition.key],
                        task_metrics_by_condition[condition.key],
                        prefer_intersection=prefer_intersection,
                    )
                else:
                    best_ckpt, best_avg, scores_at_best = select_best_checkpoint(
                        domain_scores_by_condition[condition.key],
                        prefer_intersection=prefer_intersection,
                    )
                selected_scores[condition.key] = scores_at_best
                if best_ckpt:
                    avg_text = f"{best_avg:.4f}" if best_avg is not None else "n/a"
                    print(f"[info] {condition.label}: {best_ckpt} (avg={avg_text})")
                else:
                    print(f"[warn] {condition.label}: no checkpoints found.")
                for domain in domains:
                    selected_checkpoints[condition.key][domain.key] = best_ckpt

    base_scores = selected_scores.get(base_key, {})
    if args.save_results:
        if not args.save_results_jsonls_path:
            raise SystemExit("--save-results requires --save-results-jsonls-path.")
        save_selected_jsonls(
            Path(args.save_results_jsonls_path),
            condition_list,
            domains,
            selected_checkpoints,
            checkpoint_steps_by_condition,
            base_key,
            save_all_keys,
            checkpoint_context_by_condition=checkpoint_context_by_condition,
            domain_lookup=domain_lookup,
        )
    elif args.save_results_jsonls_path:
        print("[warn] --save-results-jsonls-path set without --save-results; skipping JSONL copy.")
    domain_task_order = build_domain_task_order(domains)
    selected_task_metrics = collect_selected_task_metrics(
        condition_list,
        domains,
        task_metrics_by_condition,
        selected_checkpoints,
    )
    partial_per_domain_best_keys = (
        per_domain_best_keys if args.allow_partial_benchmarks_for_per_domain_best else set()
    )
    incomplete_by_condition = suppress_incomplete_domain_scores(
        condition_list,
        domains,
        domain_task_order,
        selected_task_metrics,
        selected_scores,
        partial_per_domain_best_keys,
    )
    if incomplete_by_condition:
        for condition in condition_list:
            domain_missing = incomplete_by_condition.get(condition.key, {})
            if not domain_missing:
                continue
            for domain in domains:
                missing = domain_missing.get(domain.key)
                if not missing:
                    continue
                print(
                    f"[info] {condition.label} ({domain.label}): domain/category average disabled "
                    f"because checkpoint is missing benchmarks [{', '.join(missing)}]."
                )

    fairness_conditions = [condition for condition in conditions if condition.key not in partial_per_domain_best_keys]
    skipped_fairness = [condition.label for condition in conditions if condition.key in partial_per_domain_best_keys]
    if skipped_fairness and not args.disable_fairness_enforcement:
        print(
            "[info] Fairness enforcement excludes partial-coverage per-domain-best condition(s): "
            + ", ".join(skipped_fairness)
        )
    if args.disable_fairness_enforcement:
        unfair_details = {}
    else:
        unfair_details = enforce_fair_domain_tasks(
            fairness_conditions,
            domains,
            domain_task_order,
            selected_task_metrics,
            selected_scores,
        )
    if unfair_details:
        def format_task_list(items: List[str], limit: int = 6) -> str:
            if not items:
                return "-"
            if len(items) <= limit:
                return ", ".join(items)
            return ", ".join(items[:limit]) + f", +{len(items) - limit} more"

        labels = [domain_lookup[key].label if key in domain_lookup else key for key in sorted(unfair_details)]
        print(
            "[warn] Dropping domains with mismatched benchmarks across included conditions: "
            + ", ".join(labels)
        )
        for domain_key in sorted(unfair_details):
            domain_label = domain_lookup[domain_key].label if domain_key in domain_lookup else domain_key
            per_condition = unfair_details[domain_key]
            union_tasks: set[str] = set()
            for tasks in per_condition.values():
                union_tasks |= tasks
            print(f"[warn] Domain {domain_label}:")
            for condition in fairness_conditions:
                present = per_condition.get(condition.key, set())
                missing = sorted(union_tasks - present)
                present_list = sorted(present)
                checkpoint = selected_checkpoints.get(condition.key, {}).get(domain_key)
                checkpoint_text = checkpoint if checkpoint else "-"
                per_checkpoint_metrics = (
                    task_metrics_by_condition.get(condition.key, {})
                    .get(domain_key, {})
                )
                reason = "-"
                if not checkpoint:
                    reason = "no checkpoint selected"
                elif checkpoint not in per_checkpoint_metrics:
                    reason = f"checkpoint '{checkpoint}' not found in this domain run"
                elif missing:
                    reason = f"checkpoint '{checkpoint}' missing {len(missing)} required benchmark(s)"
                print(
                    f"[warn]   {condition.label}: "
                    f"{len(present)}/{len(union_tasks)} benchmarks present. "
                    f"Missing: {format_task_list(missing)}. "
                    f"Present: {format_task_list(present_list)}. "
                    f"Checkpoint: {checkpoint_text}. Reason: {reason}"
                )
    domain_averages, overall_averages = compute_domain_and_overall_averages(
        condition_list,
        domains,
        domain_task_order,
        selected_task_metrics,
        require_complete_domain_average_keys=partial_per_domain_best_keys,
    )

    row_keys = [condition.key for condition in conditions]
    row_labels = [condition.label for condition in conditions]
    col_keys = [domain.key for domain in domains]
    col_labels = [domain.label for domain in domains]
    if args.include_average:
        col_labels.append("Benchmark Average" if args.average_over_benchmarks_individual else "Average")

    data, labels = build_heatmap_matrix(
        selected_scores,
        base_scores,
        row_keys,
        col_keys,
        include_average=args.include_average,
        use_absolute_numbers=args.use_absolute_numbers,
        average_over_benchmarks_individual=args.average_over_benchmarks_individual,
        overall_averages=overall_averages,
        base_overall=overall_averages.get(base_key),
    )

    output_path = Path(args.output)
    plot_heatmap(
        output_path,
        row_labels,
        col_labels,
        data,
        labels,
        args.dpi,
        title,
        use_absolute_numbers=args.use_absolute_numbers,
        average_over_benchmarks_individual=args.average_over_benchmarks_individual,
    )

    csv_path = Path(args.csv)
    save_csv(csv_path, row_labels, col_labels, data, labels)
    output_base = output_path
    if output_path.suffix:
        output_base = output_path.with_suffix("")
    checkpoint_paths_path = (
        Path(args.checkpoint_paths)
        if args.checkpoint_paths
        else output_base.with_name(f"{output_base.name}_checkpoint_paths.json")
    )
    table_full_path = output_base.with_name(f"{output_base.name}_table_full.md")
    table_full_delta_path = output_base.with_name(f"{output_base.name}_table_full_delta.md")
    table_domain_path = output_base.with_name(f"{output_base.name}_table_domain.md")
    table_full_csv_path = output_base.with_name(f"{output_base.name}_table_full.csv")
    table_full_delta_csv_path = output_base.with_name(f"{output_base.name}_table_full_delta.csv")
    table_domain_csv_path = output_base.with_name(f"{output_base.name}_table_domain.csv")
    write_markdown_table_full(
        table_full_path,
        condition_list,
        domains,
        domain_task_order,
        selected_task_metrics,
        domain_averages,
        overall_averages,
    )
    write_markdown_table_full_delta(
        table_full_delta_path,
        condition_list,
        domains,
        domain_task_order,
        selected_task_metrics,
        domain_averages,
        overall_averages,
        base_key,
    )
    write_markdown_table_domain_summary(
        table_domain_path,
        condition_list,
        domains,
        domain_averages,
        overall_averages,
        base_key,
    )
    write_csv_table_full(
        table_full_csv_path,
        condition_list,
        domains,
        domain_task_order,
        selected_task_metrics,
        domain_averages,
        overall_averages,
    )
    write_csv_table_full_delta(
        table_full_delta_csv_path,
        condition_list,
        domains,
        domain_task_order,
        selected_task_metrics,
        domain_averages,
        overall_averages,
        base_key,
    )
    write_csv_table_domain_summary(
        table_domain_csv_path,
        condition_list,
        domains,
        domain_averages,
        overall_averages,
        base_key,
    )
    write_checkpoint_paths(
        checkpoint_paths_path,
        condition_list,
        domains,
        selected_checkpoints,
        checkpoint_steps_by_condition,
        checkpoint_context_by_condition=checkpoint_context_by_condition,
        domain_lookup=domain_lookup,
    )
    print(f"[info] Saved plot to {output_path}")
    print(f"[info] Saved CSV to {csv_path}")
    print(f"[info] Saved markdown table to {table_full_path}")
    print(f"[info] Saved markdown delta table to {table_full_delta_path}")
    print(f"[info] Saved markdown domain table to {table_domain_path}")
    print(f"[info] Saved CSV table to {table_full_csv_path}")
    print(f"[info] Saved CSV delta table to {table_full_delta_csv_path}")
    print(f"[info] Saved CSV domain table to {table_domain_csv_path}")
    print(f"[info] Saved checkpoint paths to {checkpoint_paths_path}")
    report_na_domain_reasons(
        conditions,
        domains,
        selected_scores,
        base_scores,
        selected_checkpoints,
        domain_scores_by_condition,
        task_metrics_by_condition,
        incomplete_by_condition,
        unfair_details,
        args.use_absolute_numbers,
        global_checkpoint=args.global_checkpoint,
        base_key=base_key,
    )


if __name__ == "__main__":
    main()

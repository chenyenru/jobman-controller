import json
import os
import re
import tarfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from datasets import Dataset, IterableDataset
from huggingface_hub import snapshot_download
from PIL import Image as PILImage

from lmms_eval.filters.extraction import RegexFilter
from lmms_eval.tasks._task_utils.answer_extraction import extract_final_answer
REF_L4_REPO = "JierunChen/Ref-L4"
_REF_L4_ROOT: Optional[Path] = None
_REF_L4_IMAGES_DIR: Optional[Path] = None


class BboxJsonFilter(RegexFilter):
    def __init__(
        self,
        regex_pattern: str = r'(?s)<answer>.*?(\[\s*\{[\s\S]*?"bbox_2d"[\s\S]*?\}\s*\]).*?</answer>|(?s)</think>.*?(\[\s*\{[\s\S]*?"bbox_2d"[\s\S]*?\}\s*\])|(?s)(\[\s*\{[\s\S]*?"bbox_2d"[\s\S]*?\}\s*\])',
        group_select: int = 0,
        fallback: str = "[invalid]",
    ) -> None:
        super().__init__(regex_pattern=regex_pattern, group_select=group_select, fallback=fallback)


def _resolve_ref_l4_root() -> Path:
    global _REF_L4_ROOT
    if _REF_L4_ROOT is not None:
        return _REF_L4_ROOT
    env_root = os.getenv("REF_L4_ROOT")
    if env_root:
        root_path = Path(os.path.expanduser(env_root))
        if root_path.exists():
            _REF_L4_ROOT = root_path
            return _REF_L4_ROOT
    _REF_L4_ROOT = Path(snapshot_download(repo_id=REF_L4_REPO, repo_type="dataset"))
    return _REF_L4_ROOT


def _is_within_directory(directory: Path, target: Path) -> bool:
    try:
        target.relative_to(directory)
        return True
    except ValueError:
        return False


def _safe_extract_tar(tar_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar.getmembers():
            member_path = dest_dir / member.name
            if not _is_within_directory(dest_dir.resolve(), member_path.resolve()):
                raise RuntimeError(f"Blocked unsafe tar path: {member.name}")
        tar.extractall(dest_dir)


def _resolve_images_dir() -> Path:
    global _REF_L4_IMAGES_DIR
    if _REF_L4_IMAGES_DIR is not None:
        return _REF_L4_IMAGES_DIR
    env_dir = os.getenv("REF_L4_IMAGES_DIR")
    if env_dir:
        env_path = Path(os.path.expanduser(env_dir))
        if env_path.is_dir():
            _REF_L4_IMAGES_DIR = env_path
            return _REF_L4_IMAGES_DIR

    root = _resolve_ref_l4_root()
    images_dir = root / "images"
    if images_dir.is_dir():
        _REF_L4_IMAGES_DIR = images_dir
        return _REF_L4_IMAGES_DIR

    tar_path = root / "images.tar.gz"
    if not tar_path.is_file():
        raise FileNotFoundError(f"Missing images.tar.gz under {root}")

    _safe_extract_tar(tar_path, images_dir)
    _REF_L4_IMAGES_DIR = images_dir
    return _REF_L4_IMAGES_DIR


def _clip_and_sort_bbox(bbox: List[float], width: Optional[float] = None, height: Optional[float] = None) -> List[float]:
    x1, y1, x2, y2 = bbox
    if width is not None and height is not None:
        x1, x2 = sorted([max(0.0, min(width, x1)), max(0.0, min(width, x2))])
        y1, y2 = sorted([max(0.0, min(height, y1)), max(0.0, min(height, y2))])
    else:
        x1, x2 = sorted([max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))])
        y1, y2 = sorted([max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))])
    return [x1, y1, x2, y2]


def _compute_iou(box_a: List[float], box_b: List[float]) -> float:
    if not box_a or not box_b:
        return 0.0
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, xa2 - xa1) * max(0.0, ya2 - ya1)
    area_b = max(0.0, xb2 - xb1) * max(0.0, yb2 - yb1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def _extract_bbox_from_obj(obj: Any) -> Optional[List[float]]:
    if isinstance(obj, dict):
        if "bbox_2d" in obj and isinstance(obj["bbox_2d"], (list, tuple)) and len(obj["bbox_2d"]) >= 4:
            try:
                return [float(v) for v in obj["bbox_2d"][:4]]
            except (TypeError, ValueError):
                return None
        for value in obj.values():
            candidate = _extract_bbox_from_obj(value)
            if candidate is not None:
                return candidate
    if isinstance(obj, list):
        for item in obj:
            candidate = _extract_bbox_from_obj(item)
            if candidate is not None:
                return candidate
    return None


def _parse_pred_bbox(text: Any) -> Optional[List[float]]:
    if not isinstance(text, str):
        return None

    coords: Optional[List[float]] = None
    try:
        loaded = json.loads(text)
        coords = _extract_bbox_from_obj(loaded)
    except Exception:
        coords = None

    if coords is None:
        json_blocks = re.findall(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", text, flags=re.IGNORECASE)
        for block in reversed(json_blocks):
            try:
                loaded = json.loads(block)
                coords = _extract_bbox_from_obj(loaded)
            except Exception:
                coords = None
            if coords is not None:
                break

    if coords is None:
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
        if len(nums) >= 4:
            coords = [float(v) for v in nums[-4:]]

    if coords is None:
        return None

    try:
        return [float(v) for v in coords[:4]]
    except (TypeError, ValueError):
        return None


def _coerce_response_text(value: Any) -> str:
    while isinstance(value, (list, tuple)):
        if not value:
            return ""
        value = value[0]
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def _scale_pred_bbox(bbox: List[float], width: float, height: float, pred_format: str) -> Optional[List[float]]:
    pred_format = (pred_format or "abs_pixel").lower()
    if pred_format == "abs_pixel":
        return _clip_and_sort_bbox(bbox, width, height)
    if pred_format == "relative_1000":
        scaled = [bbox[0] * width / 1000.0, bbox[1] * height / 1000.0, bbox[2] * width / 1000.0, bbox[3] * height / 1000.0]
        return _clip_and_sort_bbox(scaled, width, height)
    if pred_format == "relative_1":
        scaled = [bbox[0] * width, bbox[1] * height, bbox[2] * width, bbox[3] * height]
        return _clip_and_sort_bbox(scaled, width, height)
    return _clip_and_sort_bbox(bbox, width, height)


def _bbox_xywh_to_xyxy(bbox: Iterable[float]) -> List[float]:
    x, y, w, h = bbox
    return [x, y, x + w, y + h]


def _ref_l4_process_docs(dataset, pred_bbox_format: str = "abs_pixel") -> Dataset:
    rows: List[Dict[str, Any]] = []
    for sample in dataset:
        bbox = sample.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        # Ref-L4 bbox format: [x, y, w, h]
        bbox_xyxy = _bbox_xywh_to_xyxy([float(v) for v in bbox])
        rows.append(
            {
                "file_name": sample["file_name"],
                "width": float(sample["width"]),
                "height": float(sample["height"]),
                "caption": sample.get("caption", ""),
                "bbox": bbox_xyxy,
                "ann_id": sample.get("bbox_id") or sample.get("id"),
                "pred_bbox_format": pred_bbox_format,
            }
        )

    if isinstance(dataset, IterableDataset):
        return Dataset.from_list(rows)
    return Dataset.from_list(rows)


def ref_l4_process_docs(dataset: Dataset) -> Dataset:
    return _ref_l4_process_docs(dataset, pred_bbox_format="abs_pixel")


def ref_l4_process_docs_rel1000(dataset: Dataset) -> Dataset:
    return _ref_l4_process_docs(dataset, pred_bbox_format="relative_1000")


def ref_l4_doc_to_visual(doc: Dict[str, Any]):
    images_dir = _resolve_images_dir()
    image_path = images_dir / doc["file_name"]
    if not image_path.is_file():
        tar_path = _resolve_ref_l4_root() / "images.tar.gz"
        marker_path = images_dir / ".ref_l4_extracted"
        if tar_path.is_file() and not marker_path.exists():
            _safe_extract_tar(tar_path, images_dir)
            marker_path.touch()
        if not image_path.is_file():
            raise FileNotFoundError(f"Image not found: {image_path}")
    with PILImage.open(image_path) as img:
        return [img.convert("RGB")]


def ref_l4_doc_to_text(doc: Dict[str, Any], lmms_eval_specific_kwargs: Optional[Dict[str, Any]] = None) -> str:
    pre = ""
    post = ""
    if lmms_eval_specific_kwargs:
        pre = lmms_eval_specific_kwargs.get("pre_prompt", "")
        post = lmms_eval_specific_kwargs.get("post_prompt", "")

    caption = doc.get("caption", "").strip()
    if pre and not pre.endswith((" ", "\n", "\t")):
        pre = pre + " "
    if post and not post.startswith((" ", "\n", "\t")):
        post = " " + post
    return f"{pre}Caption: {caption}{post}"


def ref_l4_doc_to_text_rel1000(doc: Dict[str, Any], lmms_eval_specific_kwargs: Optional[Dict[str, Any]] = None) -> str:
    pre = ""
    post = ""
    if lmms_eval_specific_kwargs:
        pre = lmms_eval_specific_kwargs.get("pre_prompt", "")
        post = lmms_eval_specific_kwargs.get("post_prompt", "")

    caption = doc.get("caption", "").strip()
    if pre and not pre.endswith((" ", "\n", "\t")):
        pre = pre + " "
    if post and not post.startswith((" ", "\n", "\t")):
        post = " " + post
    return f"{pre}Caption: {caption}{post}"


def ref_l4_doc_to_target(doc: Dict[str, Any]) -> str:
    bbox = _clip_and_sort_bbox(doc["bbox"], doc["width"], doc["height"])
    label = doc.get("caption") or "object"
    return json.dumps([{"bbox_2d": bbox, "label": label}])


def ref_l4_process_results(doc: Dict[str, Any], results: List[str]) -> Dict[str, float]:
    pred_text = results[0] if isinstance(results, (list, tuple)) else results
    pred_text = _coerce_response_text(pred_text)
    pred_text = extract_final_answer(pred_text)
    gt_bbox = _clip_and_sort_bbox(doc["bbox"], doc["width"], doc["height"])
    pred_bbox = _parse_pred_bbox(pred_text)
    pred_format = doc.get("pred_bbox_format", "abs_pixel")
    pred_bbox = _scale_pred_bbox(pred_bbox, doc["width"], doc["height"], pred_format) if pred_bbox else None

    iou = _compute_iou(pred_bbox, gt_bbox) if pred_bbox else 0.0
    acc05 = 1.0 if iou >= 0.5 else 0.0
    acc075 = 1.0 if iou >= 0.75 else 0.0
    return {"ref_l4_iou": iou, "ref_l4_acc@0.5": acc05, "ref_l4_acc@0.75": acc075}


def ref_l4_mean(values: List[float]) -> float:
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else 0.0

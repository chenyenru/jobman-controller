import json
import re
from typing import Any, List, Optional

from datasets import Dataset
from loguru import logger as eval_logger
from lmms_eval.tasks._task_utils.answer_extraction import extract_final_answer

REC_METRICS = ["IoU", "ACC@0.1", "ACC@0.3", "ACC@0.5", "ACC@0.7", "ACC@0.9", "Center_ACC"]


def screenspot_rec_doc_to_visual(doc):
    # Image is presented as is
    image = doc["image"].convert("RGB")
    return [image.convert("RGB")]


def _image_size_text(doc: dict) -> str:
    image = doc.get("image")
    if hasattr(image, "size"):
        width, height = image.size
        return f"Image size: width {width} px, height {height} px.\n"
    return ""


def screenspot_rec_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    size_text = _image_size_text(doc)
    return (
        f"{size_text}"
        "Output the bounding box in a JSON array format with one box only: "
        '[{"bbox_2d": [x_min, y_min, x_max, y_max], "label": "<class name>"}]. '
        "Use absolute pixel coordinates (origin at top-left; x_min,y_min upper-left, x_max,y_max lower-right). "
        "Return only the JSON array, nothing else. Provide the box for the command: "
        + doc["instruction"]
    )


def screenspot_rec_doc_to_text_rel1000(doc, lmms_eval_specific_kwargs=None):
    size_text = _image_size_text(doc)
    return (
        f"{size_text}"
        "Output the bounding box in a JSON array format with one box only: "
        '[{"bbox_2d": [x_min, y_min, x_max, y_max], "label": "<class name>"}]. '
        "Use coordinates scaled to 1000 (range 0-1000) relative to the image "
        "(origin at top-left; x_min,y_min upper-left, x_max,y_max lower-right). "
        "Return only the JSON array, nothing else. Provide the box for the command: "
        + doc["instruction"]
    )


def screenspot_rec_doc_to_text_cot(doc, lmms_eval_specific_kwargs=None):
    prompt = screenspot_rec_doc_to_text(doc)
    return f"{prompt}\nThink step by step. Return only the JSON array, nothing else."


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


def parse_float_sequence_within(input_str: str) -> Optional[List[float]]:
    pattern = r"\[\s*(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?)\s*\]"
    match = re.search(pattern, input_str)
    if match:
        return [float(match.group(i)) for i in range(1, 5)]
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
        coords = parse_float_sequence_within(text)

    if coords is None:
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
        if len(nums) >= 4:
            coords = [float(v) for v in nums[:4]]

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


def _normalize_bbox(bbox: List[float], width: Optional[int], height: Optional[int], fmt: str) -> List[float]:
    x1, y1, x2, y2 = bbox
    fmt = (fmt or "normalized").lower()
    if fmt == "abs_pixel":
        if not width or not height:
            return [0.0, 0.0, 0.0, 0.0]
        x1, x2 = sorted([max(0.0, min(width, x1)), max(0.0, min(width, x2))])
        y1, y2 = sorted([max(0.0, min(height, y1)), max(0.0, min(height, y2))])
        return [x1 / width, y1 / height, x2 / width, y2 / height]
    if fmt == "relative_1000":
        x1, x2 = sorted([max(0.0, min(1000.0, x1)), max(0.0, min(1000.0, x2))])
        y1, y2 = sorted([max(0.0, min(1000.0, y1)), max(0.0, min(1000.0, y2))])
        return [x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0]
    x1, x2 = sorted([max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))])
    y1, y2 = sorted([max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))])
    return [x1, y1, x2, y2]


def _annotate_bbox_format(dataset: Dataset, pred_format: str, gt_format: str) -> Dataset:
    def _add(doc):
        if "pred_bbox_format" not in doc:
            doc["pred_bbox_format"] = pred_format
        if "gt_bbox_format" not in doc:
            doc["gt_bbox_format"] = gt_format
        return doc

    try:
        return dataset.map(_add)
    except Exception:
        return dataset


def screenspot_rec_process_docs_abs(dataset: Dataset) -> Dataset:
    return _annotate_bbox_format(dataset, "abs_pixel", "normalized")


def screenspot_rec_process_docs_rel1000(dataset: Dataset) -> Dataset:
    return _annotate_bbox_format(dataset, "relative_1000", "normalized")


def screenspot_rec_process_result(doc, result):
    """
    Args:
        doc: a instance of the eval dataset
        results: [pred]
    Returns:
        a dictionary with key: metric name, value: metric value
    """
    pred_text = result[0] if len(result) > 0 else ""
    pred_bbox = _parse_pred_bbox(pred_text)
    image = doc.get("image")
    width = height = None
    if hasattr(image, "size"):
        width, height = image.size
    pred_format = doc.get("pred_bbox_format", "normalized")
    gt_format = doc.get("gt_bbox_format", "normalized")
    if pred_bbox is None:
        pred = [0.0, 0.0, 0.0, 0.0]
    else:
        pred = _normalize_bbox(pred_bbox, width, height, pred_format)
    gt_bbox = doc.get("bbox") or [0.0, 0.0, 0.0, 0.0]
    gt_bbox = _normalize_bbox([float(v) for v in gt_bbox], width, height, gt_format)
    ann_id = doc["file_name"]
    correct = compute_center_accuracy(gt_bbox, pred)
    data_dict = {
        "instruction": doc["instruction"],
        "pred": pred,
        "ann_id": ann_id,
        "bbox": gt_bbox,
        "data_type": doc["data_type"],
        "data_source": doc["data_source"],
        "correct": correct,
    }
    return {f"screenspot_{metric}": data_dict for metric in REC_METRICS}


def screenspot_rec_process_result_qwen25vl_zs(doc, result):
    pred_text = result[0] if len(result) > 0 else ""
    pred_text = _coerce_response_text(pred_text)

    # Prefer raw JSON responses first, then fallback to legacy answer-tag extraction.
    if _parse_pred_bbox(pred_text) is not None:
        return screenspot_rec_process_result(doc, [pred_text])

    fallback_text = extract_final_answer(pred_text)
    return screenspot_rec_process_result(doc, [fallback_text])


def compute_iou(box1, box2):
    """
    Compute the Intersection over Union (IoU) of two bounding boxes.

    Parameters:
    - box1 (list of float): Bounding box [x_min, y_min, x_max, y_max].
    - box2 (list of float): Bounding box [x_min, y_min, x_max, y_max].

    Returns:
    - float: IoU of box1 and box2.
    """
    # Determine the coordinates of the intersection rectangle
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])

    # Compute the area of intersection
    intersection_area = max(0, x_right - x_left) * max(0, y_bottom - y_top)

    # Compute the area of both bounding boxes
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])

    # Compute the area of the union
    union_area = box1_area + box2_area - intersection_area

    # Compute the Intersection over Union
    iou = intersection_area / union_area

    return iou


def compute_accuracy(box1, box2, threshold=0.5):
    """
    Compute the accuracy of two bounding boxes based on a specified threshold.

    Parameters:
    - box1 (list of float): Bounding box [x_min, y_min, x_max, y_max].
    - box2 (list of float): Bounding box [x_min, y_min, x_max, y_max].
    - threshold (float): Threshold for the IoU to consider the prediction correct.

    Returns:
    - float: Accuracy of the prediction based on the IoU threshold.
    """
    iou = compute_iou(box1, box2)
    return iou >= threshold


def compute_center_accuracy(box1, box2):
    """
    Compute if the center point of box 2 is within box 1.

    Parameters:
    - box1 (list of float): Bounding box [x_min, y_min, x_max, y_max].
    - box2 (list of float): Bounding box [x_min, y_min, x_max, y_max].

    Returns:
    - bool: True if the center point of box 2 is within box 1, False otherwise.
    """
    # Compute the center point of box 2
    center_x = (box2[0] + box2[2]) / 2
    center_y = (box2[1] + box2[3]) / 2

    # Check if the center point is within box 1
    return box1[0] <= center_x <= box1[2] and box1[1] <= center_y <= box1[3]


def screenspot_rec_aggregation_result(results, metric):
    """
    Aggregate the results of the screenspot evaluation task using the specified metric.

    Args:
    - results (list of dict): List of result dictionaries.
    - metric (str): Metric to use for aggregation.

    Returns:
    - dict: Dictionary containing the aggregated results for the specified metric.
    """
    scorers = {
        "IoU": compute_iou,
        "ACC@0.1": lambda x, y: compute_accuracy(x, y, 0.1),
        "ACC@0.3": lambda x, y: compute_accuracy(x, y, 0.3),
        "ACC@0.5": lambda x, y: compute_accuracy(x, y, 0.5),
        "ACC@0.7": lambda x, y: compute_accuracy(x, y, 0.7),
        "ACC@0.9": lambda x, y: compute_accuracy(x, y, 0.9),
        "Center_ACC": compute_center_accuracy,
    }
    results_dict = {
        metric: [],
        metric + "-mobile_text": [],
        metric + "-mobile_icon": [],
        metric + "-web_text": [],
        metric + "-web_icon": [],
        metric + "-desktop_text": [],
        metric + "-desktop_icon": [],
    }
    for result in results:
        # Extract the ground truth and predicted bounding boxes
        gt = result["bbox"]
        pred = result["pred"]

        # Compute the specified metric between the ground truth and predicted bounding boxes
        score = scorers[metric](gt, pred)

        results_dict[metric].append(score)
        if result["data_type"] == "text":
            if "ios" in result["data_source"] or "android" in result["data_source"]:
                results_dict[metric + "-mobile_text"].append(score)
            elif "macos" in result["data_source"] or "windows" in result["data_source"]:
                results_dict[metric + "-desktop_text"].append(score)
            else:
                results_dict[metric + "-web_text"].append(score)
        else:
            if "ios" in result["data_source"] or "android" in result["data_source"]:
                results_dict[metric + "-mobile_icon"].append(score)
            elif "macos" in result["data_source"] or "windows" in result["data_source"]:
                results_dict[metric + "-desktop_icon"].append(score)
            else:
                results_dict[metric + "-web_icon"].append(score)

    for key in results_dict:
        if len(results_dict[key]) == 0:
            results_dict[key] = 0
        else:
            results_dict[key] = sum(results_dict[key]) / len(results_dict[key])

        print(f"{key}: {results_dict[key]:0.4f}")
    return results_dict[metric]


def screenspot_rec_iou(results):
    return screenspot_rec_aggregation_result(results, "IoU")


def screenspot_rec_acc01(results):
    return screenspot_rec_aggregation_result(results, "ACC@0.1")


def screenspot_rec_acc03(results):
    return screenspot_rec_aggregation_result(results, "ACC@0.3")


def screenspot_rec_acc05(results):
    return screenspot_rec_aggregation_result(results, "ACC@0.5")


def screenspot_rec_acc07(results):
    return screenspot_rec_aggregation_result(results, "ACC@0.7")


def screenspot_rec_acc09(results):
    return screenspot_rec_aggregation_result(results, "ACC@0.9")


def screenspot_rec_center_acc(results):
    return screenspot_rec_aggregation_result(results, "Center_ACC")

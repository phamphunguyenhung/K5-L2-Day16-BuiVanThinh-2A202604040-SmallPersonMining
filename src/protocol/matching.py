# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A03-A04
# @created: 2026-11-30
# @expires: never
"""Matching engine and height-bin evaluation for Protocol V2."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

HEIGHT_BINS: tuple[tuple[str, float, float], ...] = (
    ("ultra_tiny", 0.0, 8.0),
    ("tiny", 8.0, 16.0),
    ("small", 16.0, 24.0),
    ("upper_small", 24.0, 32.0),
    ("medium", 32.0, 64.0),
    ("large", 64.0, math.inf),
)

SMALL_PERSON_MAX_HEIGHT = 32.0


@dataclass(frozen=True)
class MatchPair:
    """A single 1-to-1 GT-to-prediction match."""

    gt_idx: int
    pred_idx: int
    iou: float


@dataclass
class MatchResult:
    """Result of matching GT boxes against predicted boxes."""

    matches: list[MatchPair] = field(default_factory=list)
    unmatched_gt_indices: list[int] = field(default_factory=list)
    unmatched_pred_indices: list[int] = field(default_factory=list)
    filtered_pred_indices: list[int] = field(default_factory=list)

    @property
    def tp(self) -> int:
        return len(self.matches)

    @property
    def fn(self) -> int:
        return len(self.unmatched_gt_indices)

    @property
    def fp(self) -> int:
        return len(self.unmatched_pred_indices)


@dataclass
class HeightBinStats:
    """Per-height-bin GT, TP, and FN counts."""

    total: int = 0
    tp: int = 0
    fn: int = 0

    @property
    def fn_rate(self) -> float:
        return (self.fn / self.total) if self.total > 0 else 0.0

    @property
    def recall(self) -> float:
        return (self.tp / self.total) if self.total > 0 else 0.0


@dataclass
class ImageMatchingEvaluation:
    """Complete matching evaluation for one image."""

    policy: str
    total_valid_gt: int
    total_valid_preds: int
    tp: int
    fp: int
    fn: int
    small_total: int
    small_tp: int
    small_fn: int
    ignored_crowd_count: int
    invalid_gt_bbox_count: int
    invalid_pred_bbox_count: int
    bin_stats: dict[str, HeightBinStats]
    match_result: MatchResult
    matched_gt_indices: set[int]
    unmatched_small_gt_indices: list[int]

    @property
    def small_recall(self) -> float:
        return (self.small_tp / self.small_total) if self.small_total > 0 else 0.0

    @property
    def small_fn_rate(self) -> float:
        return (self.small_fn / self.small_total) if self.small_total > 0 else 0.0


def _is_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def is_valid_bbox_xywh(bbox: Sequence[Any]) -> bool:
    """Return True if bbox is a 4-element finite [x, y, w, h] with w > 0 and h > 0."""
    if not isinstance(bbox, (Sequence, np.ndarray)) or len(bbox) != 4:
        return False
    if not all(_is_finite_number(v) for v in bbox):
        return False
    _, _, w, h = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    return w > 0.0 and h > 0.0


def xywh_to_xyxy(bbox: Sequence[float]) -> tuple[float, float, float, float]:
    """Convert [x, y, w, h] to [x1, y1, x2, y2]."""
    x, y, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    return (x, y, x + w, y + h)


def compute_iou_xyxy(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection over Union for two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = (float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3]))
    bx1, by1, bx2, by2 = (float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3]))

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0

    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def compute_iou_xywh(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection over Union for two [x, y, w, h] boxes."""
    if not (is_valid_bbox_xywh(box_a) and is_valid_bbox_xywh(box_b)):
        return 0.0
    return compute_iou_xyxy(xywh_to_xyxy(box_a), xywh_to_xyxy(box_b))


def classify_height_bin(height: float) -> str:
    """Classify a positive bbox height into one of the 6 non-overlapping bins."""
    if not _is_finite_number(height) or float(height) <= 0.0:
        raise ValueError(f"Height must be finite and > 0, got {height!r}")
    h = float(height)
    for name, lo, hi in HEIGHT_BINS:
        if lo <= h < hi:
            return name
    return HEIGHT_BINS[-1][0]


def _extract_pred_bbox_and_conf(pred: Any) -> tuple[Sequence[float] | None, float]:
    """Normalize prediction object to (xywh_bbox, conf)."""
    if isinstance(pred, dict):
        if "bbox" in pred:
            bbox = pred["bbox"]
        elif "bbox_xywh" in pred:
            bbox = pred["bbox_xywh"]
        elif "bbox_xyxy" in pred:
            x1, y1, x2, y2 = pred["bbox_xyxy"]
            bbox = [float(x1), float(y1), float(x2) - float(x1), float(y2) - float(y1)]
        else:
            bbox = None
        conf = float(pred.get("conf", pred.get("score", 1.0)))
        return bbox, conf
    if isinstance(pred, (tuple, list)) and len(pred) == 2 and isinstance(pred[0], (tuple, list, np.ndarray)):
        return pred[0], float(pred[1])
    return None, 0.0


def _extract_gt_bbox(gt: Any) -> Sequence[float] | None:
    if isinstance(gt, dict):
        if "bbox" in gt:
            return gt["bbox"]
        if "bbox_xywh" in gt:
            return gt["bbox_xywh"]
        if "bbox_xyxy" in gt:
            x1, y1, x2, y2 = gt["bbox_xyxy"]
            return [float(x1), float(y1), float(x2) - float(x1), float(y2) - float(y1)]
        return None
    if isinstance(gt, (tuple, list, np.ndarray)) and len(gt) == 4:
        return gt
    return None


def _prepare_matching_inputs(
    gt_boxes: Sequence[Sequence[float]],
    pred_boxes: Sequence[Any],
    conf_thresh: float,
) -> tuple[list[tuple[int, Sequence[float]]], list[tuple[int, Sequence[float], float]], list[int]]:
    valid_gts: list[tuple[int, Sequence[float]]] = []
    for idx, box in enumerate(gt_boxes):
        if is_valid_bbox_xywh(box):
            valid_gts.append((idx, box))

    eligible_preds: list[tuple[int, Sequence[float], float]] = []
    filtered_preds: list[int] = []
    for idx, pred in enumerate(pred_boxes):
        bbox, conf = _extract_pred_bbox_and_conf(pred)
        if bbox is None or not is_valid_bbox_xywh(bbox) or not _is_finite_number(conf):
            filtered_preds.append(idx)
            continue
        if conf + 1e-12 < conf_thresh:
            filtered_preds.append(idx)
            continue
        eligible_preds.append((idx, bbox, float(conf)))

    return valid_gts, eligible_preds, filtered_preds


def match_greedy_conf(
    gt_boxes: Sequence[Sequence[float]],
    pred_boxes: Sequence[Any],
    iou_thresh: float = 0.50,
    conf_thresh: float = 0.30,
) -> MatchResult:
    """Match predictions to GT boxes greedily by descending confidence."""
    valid_gts, eligible_preds, filtered_preds = _prepare_matching_inputs(
        gt_boxes, pred_boxes, conf_thresh
    )
    # Sort descending by confidence; tie-break by original prediction index ascending
    sorted_preds = sorted(eligible_preds, key=lambda item: (-item[2], item[0]))

    matched_gt_set: set[int] = set()
    matched_pred_set: set[int] = set()
    matches: list[MatchPair] = []

    for pred_idx, pred_box, _ in sorted_preds:
        best_gt_idx = -1
        best_iou = -1.0
        for gt_idx, gt_box in valid_gts:
            if gt_idx in matched_gt_set:
                continue
            iou = compute_iou_xywh(gt_box, pred_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        if best_gt_idx >= 0 and best_iou + 1e-12 >= iou_thresh:
            matched_gt_set.add(best_gt_idx)
            matched_pred_set.add(pred_idx)
            matches.append(MatchPair(gt_idx=best_gt_idx, pred_idx=pred_idx, iou=best_iou))

    unmatched_gt = [gt_idx for gt_idx, _ in valid_gts if gt_idx not in matched_gt_set]
    unmatched_pred = [pred_idx for pred_idx, _, _ in eligible_preds if pred_idx not in matched_pred_set]

    return MatchResult(
        matches=matches,
        unmatched_gt_indices=unmatched_gt,
        unmatched_pred_indices=unmatched_pred,
        filtered_pred_indices=filtered_preds,
    )


def match_hungarian(
    gt_boxes: Sequence[Sequence[float]],
    pred_boxes: Sequence[Any],
    iou_thresh: float = 0.50,
    conf_thresh: float = 0.30,
) -> MatchResult:
    """Match predictions to GT boxes via Hungarian (linear_sum_assignment) maximizing IoU."""
    valid_gts, eligible_preds, filtered_preds = _prepare_matching_inputs(
        gt_boxes, pred_boxes, conf_thresh
    )
    if not valid_gts or not eligible_preds:
        return MatchResult(
            matches=[],
            unmatched_gt_indices=[gt_idx for gt_idx, _ in valid_gts],
            unmatched_pred_indices=[pred_idx for pred_idx, _, _ in eligible_preds],
            filtered_pred_indices=filtered_preds,
        )

    iou_matrix = np.zeros((len(valid_gts), len(eligible_preds)), dtype=np.float64)
    for r, (_, gt_box) in enumerate(valid_gts):
        for c, (_, pred_box, _) in enumerate(eligible_preds):
            iou_matrix[r, c] = compute_iou_xywh(gt_box, pred_box)

    row_ind, col_ind = linear_sum_assignment(-iou_matrix)
    matched_gt_set: set[int] = set()
    matched_pred_set: set[int] = set()
    matches: list[MatchPair] = []

    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        iou = float(iou_matrix[r, c])
        if iou + 1e-12 >= iou_thresh:
            gt_idx = valid_gts[r][0]
            pred_idx = eligible_preds[c][0]
            matched_gt_set.add(gt_idx)
            matched_pred_set.add(pred_idx)
            matches.append(MatchPair(gt_idx=gt_idx, pred_idx=pred_idx, iou=iou))

    unmatched_gt = [gt_idx for gt_idx, _ in valid_gts if gt_idx not in matched_gt_set]
    unmatched_pred = [pred_idx for pred_idx, _, _ in eligible_preds if pred_idx not in matched_pred_set]

    return MatchResult(
        matches=matches,
        unmatched_gt_indices=unmatched_gt,
        unmatched_pred_indices=unmatched_pred,
        filtered_pred_indices=filtered_preds,
    )


def evaluate_image_matching(
    gt_annotations: Sequence[Any],
    pred_detections: Sequence[Any],
    conf_thresh: float = 0.30,
    iou_thresh: float = 0.50,
    policy: str = "greedy_conf",
    person_category_id: int | None = None,
) -> ImageMatchingEvaluation:
    """Evaluate matching on one image.

    CRITICAL PROTOCOL RULE:
    Matches ALL valid person annotations (iscrowd == 0, valid bbox) BEFORE filtering
    for small persons (0 < h < 32 px), preventing cross-scale prediction reuse.
    """
    valid_gt_boxes: list[Sequence[float]] = []
    valid_gt_heights: list[float] = []
    ignored_crowd_count = 0
    invalid_gt_bbox_count = 0

    for ann in gt_annotations:
        if isinstance(ann, dict):
            if person_category_id is not None and ann.get("category_id") != person_category_id:
                continue
            if int(ann.get("iscrowd", 0)) == 1:
                ignored_crowd_count += 1
                continue
        bbox = _extract_gt_bbox(ann)
        if bbox is None or not is_valid_bbox_xywh(bbox):
            invalid_gt_bbox_count += 1
            continue
        valid_gt_boxes.append(bbox)
        valid_gt_heights.append(float(bbox[3]))

    valid_preds: list[Any] = []
    invalid_pred_bbox_count = 0
    for pred in pred_detections:
        bbox, conf = _extract_pred_bbox_and_conf(pred)
        if bbox is None or not is_valid_bbox_xywh(bbox) or not _is_finite_number(conf):
            invalid_pred_bbox_count += 1
            continue
        valid_preds.append({"bbox": bbox, "conf": float(conf)})

    if policy == "greedy_conf":
        match_result = match_greedy_conf(
            valid_gt_boxes, valid_preds, iou_thresh=iou_thresh, conf_thresh=conf_thresh
        )
    elif policy == "hungarian":
        match_result = match_hungarian(
            valid_gt_boxes, valid_preds, iou_thresh=iou_thresh, conf_thresh=conf_thresh
        )
    else:
        raise ValueError(f"Unsupported matching policy: {policy!r}")

    matched_gt_indices = {m.gt_idx for m in match_result.matches}
    bin_stats: dict[str, HeightBinStats] = {name: HeightBinStats() for name, _, _ in HEIGHT_BINS}

    small_total = 0
    small_tp = 0
    small_fn = 0
    unmatched_small_gt_indices: list[int] = []

    for gt_idx, h in enumerate(valid_gt_heights):
        bin_name = classify_height_bin(h)
        bin_stats[bin_name].total += 1
        is_matched = gt_idx in matched_gt_indices
        if is_matched:
            bin_stats[bin_name].tp += 1
        else:
            bin_stats[bin_name].fn += 1

        if 0.0 < h < SMALL_PERSON_MAX_HEIGHT:
            small_total += 1
            if is_matched:
                small_tp += 1
            else:
                small_fn += 1
                unmatched_small_gt_indices.append(gt_idx)

    return ImageMatchingEvaluation(
        policy=policy,
        total_valid_gt=len(valid_gt_boxes),
        total_valid_preds=len(valid_preds),
        tp=match_result.tp,
        fp=match_result.fp,
        fn=match_result.fn,
        small_total=small_total,
        small_tp=small_tp,
        small_fn=small_fn,
        ignored_crowd_count=ignored_crowd_count,
        invalid_gt_bbox_count=invalid_gt_bbox_count,
        invalid_pred_bbox_count=invalid_pred_bbox_count,
        bin_stats=bin_stats,
        match_result=match_result,
        matched_gt_indices=matched_gt_indices,
        unmatched_small_gt_indices=unmatched_small_gt_indices,
    )

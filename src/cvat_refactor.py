# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A02
# @created: 2026-11-30
# @expires: never

"""Refactored CVAT 1.1 XML generation with SAHI IoA fragment suppression and exclusive GT accounting."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET
from xml.dom import minidom

from src.cvat_export import coco_xywh_to_cvat_xyxy
from src.protocol.matching import (
    SMALL_PERSON_MAX_HEIGHT,
    compute_iou_xywh,
    is_valid_bbox_xywh,
    match_greedy_conf,
    xywh_to_xyxy,
)

DEFAULT_BASELINE_CSV = Path("artifacts/v2_thinh_baseline_locked.csv")
DEFAULT_PROPOSED_CSV = Path("artifacts/v2_thinh_proposed_locked.csv")
DEFAULT_POOL_PREDS_JSON = Path("artifacts/v2_thinh_pool_preds.json")
DEFAULT_COCO_GT_JSON = Path(
    r"C:\Users\ppnh1\Downloads\DeA_data_coco200_dongnguoi\labels_pool_LOCKED\instances_pool.json"
)
DEFAULT_MANIFEST_CSV = Path("artifacts/thinh_v2_manifest.csv")
DEFAULT_OUTPUT_DIR = Path("artifacts/cvat_refactored")

CONF_THRESHOLD = 0.30
IOU_THRESHOLD = 0.50
IOA_THRESHOLD = 0.50

TASK_B_LABELS = [{"name": "YOLO_PERSON", "color": "#3b82f6"}]
TASK_C_LABELS = [{"name": "SAHI_PERSON", "color": "#f59e0b"}]
TASK_D_LABELS = [{"name": "MISSED_SMALL_PERSON", "color": "#ef4444"}]
TASK_E_LABELS = [
    {"name": "DETECTED_PERSON", "color": "#22c55e"},
    {"name": "RECOVERED_SMALL_PERSON", "color": "#3b82f6"},
    {"name": "UNRECOVERED_SMALL_PERSON", "color": "#ef4444"},
    {"name": "AUXILIARY_FALSE_POSITIVE", "color": "#f59e0b"},
]

TASK_B_ATTRIBUTES = [
    {"name": "confidence", "input_type": "text", "default_value": "0.0"},
    {"name": "height_px", "input_type": "text", "default_value": "0.0"},
]

TASK_C_ATTRIBUTES = [
    {"name": "confidence", "input_type": "text", "default_value": "0.0"},
    {"name": "height_px", "input_type": "text", "default_value": "0.0"},
]

TASK_D_ATTRIBUTES = [
    {"name": "height_px", "input_type": "text", "default_value": "0.0"},
    {"name": "source_annotation_id", "input_type": "text", "default_value": ""},
    {"name": "recovery_status", "input_type": "text", "default_value": "UNRECOVERED"},
    {"name": "review_status", "input_type": "text", "default_value": "PENDING"},
]

TASK_E_ATTRIBUTES = [
    {"name": "confidence", "input_type": "text", "default_value": "0.0"},
    {"name": "height_px", "input_type": "text", "default_value": "0.0"},
    {"name": "matched_iou", "input_type": "text", "default_value": "0.0"},
    {"name": "source_annotation_id", "input_type": "text", "default_value": ""},
    {"name": "review_status", "input_type": "text", "default_value": "CONFIRMED"},
]


@dataclass
class ImageClassificationResult:
    """Per-image refactored annotations and accounting counts."""

    image_id: int
    file_name: str
    width: int
    height: int
    share_allowed: str
    in_baseline: bool
    in_proposed: bool
    yolo_boxes: list[dict[str, Any]]
    raw_sahi_count: int
    intra_suppressed_count: int
    yolo_suppressed_count: int
    cleaned_sahi_boxes: list[dict[str, Any]]
    fn_review_boxes: list[dict[str, Any]]
    final_qc_boxes: list[dict[str, Any]]
    gt_noncrowd_count: int
    gt_crowd_count: int
    small_gt_count: int
    detected_person_count: int
    total_small_fn: int
    recovered_small_fn: int
    unrecovered_small_fn: int
    auxiliary_fp_total: int
    auxiliary_fp_crowd_ambiguous: int
    auxiliary_fp_unmatched: int
    min_small_height_px: float | None


def compute_ioa_smaller_xywh(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Compute Intersection over Area of the smaller box: inter / min(area_a, area_b)."""
    if not (is_valid_bbox_xywh(box_a) and is_valid_bbox_xywh(box_b)):
        return 0.0
    ax1, ay1, ax2, ay2 = xywh_to_xyxy(box_a)
    bx1, by1, bx2, by2 = xywh_to_xyxy(box_b)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    smaller_area = min(area_a, area_b)
    if smaller_area <= 0.0:
        return 0.0
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    return inter / smaller_area


def suppress_sahi_fragments(
    aux_detections: Sequence[Mapping[str, Any]],
    yolo_detections: Sequence[Mapping[str, Any]],
    conf_thresh: float = CONF_THRESHOLD,
    iou_thresh: float = IOU_THRESHOLD,
    ioa_thresh: float = IOA_THRESHOLD,
) -> tuple[list[dict[str, Any]], int, int]:
    """Filter SAHI detections, apply intra-SAHI IoU+IoA NMS, and remove boxes covered by YOLO.

    Returns:
        (cleaned_sahi_boxes, intra_suppressed_count, yolo_suppressed_count)
    """
    eligible_aux = [
        dict(det)
        for det in aux_detections
        if float(det.get("conf", 0.0)) >= conf_thresh and is_valid_bbox_xywh(det.get("bbox", []))
    ]
    eligible_aux.sort(key=lambda d: -float(d["conf"]))

    intra_kept: list[dict[str, Any]] = []
    intra_suppressed = 0
    for cand in eligible_aux:
        cand_box = cand["bbox"]
        suppressed = any(
            compute_iou_xywh(cand_box, kept["bbox"]) >= iou_thresh
            or compute_ioa_smaller_xywh(cand_box, kept["bbox"]) >= ioa_thresh
            for kept in intra_kept
        )
        if suppressed:
            intra_suppressed += 1
        else:
            intra_kept.append(cand)

    eligible_yolo = [
        det
        for det in yolo_detections
        if float(det.get("conf", 0.0)) >= conf_thresh and is_valid_bbox_xywh(det.get("bbox", []))
    ]

    cleaned_sahi: list[dict[str, Any]] = []
    yolo_suppressed = 0
    for cand in intra_kept:
        cand_box = cand["bbox"]
        covered_by_yolo = any(
            compute_iou_xywh(cand_box, ydet["bbox"]) >= iou_thresh
            or compute_ioa_smaller_xywh(cand_box, ydet["bbox"]) >= ioa_thresh
            for ydet in eligible_yolo
        )
        if covered_by_yolo:
            yolo_suppressed += 1
        else:
            cleaned_sahi.append(cand)

    return cleaned_sahi, intra_suppressed, yolo_suppressed


def classify_image_annotations(
    image_id: int,
    file_name: str,
    width: int,
    height: int,
    gt_person_anns: Sequence[Mapping[str, Any]],
    yolo_detections: Sequence[Mapping[str, Any]],
    aux_detections: Sequence[Mapping[str, Any]],
    share_allowed: str = "unknown",
    in_baseline: bool = False,
    in_proposed: bool = False,
    conf_thresh: float = CONF_THRESHOLD,
    iou_thresh: float = IOU_THRESHOLD,
    ioa_thresh: float = IOA_THRESHOLD,
) -> ImageClassificationResult:
    """Run SAHI fragment suppression and exclusive 4-class GT/prediction classification for one image."""
    eligible_yolo = sorted(
        [
            dict(d)
            for d in yolo_detections
            if float(d.get("conf", 0.0)) >= conf_thresh and is_valid_bbox_xywh(d.get("bbox", []))
        ],
        key=lambda d: -float(d["conf"]),
    )
    raw_sahi_count = sum(
        1
        for d in aux_detections
        if float(d.get("conf", 0.0)) >= conf_thresh and is_valid_bbox_xywh(d.get("bbox", []))
    )
    cleaned_sahi, intra_suppressed, yolo_suppressed = suppress_sahi_fragments(
        aux_detections=aux_detections,
        yolo_detections=eligible_yolo,
        conf_thresh=conf_thresh,
        iou_thresh=iou_thresh,
        ioa_thresh=ioa_thresh,
    )

    gt_noncrowd = [
        ann
        for ann in gt_person_anns
        if int(ann.get("iscrowd", 0)) == 0 and is_valid_bbox_xywh(ann.get("bbox", []))
    ]
    gt_crowd = [
        ann
        for ann in gt_person_anns
        if int(ann.get("iscrowd", 0)) == 1 and is_valid_bbox_xywh(ann.get("bbox", []))
    ]

    gt_boxes = [ann["bbox"] for ann in gt_noncrowd]
    yolo_match = match_greedy_conf(
        gt_boxes, eligible_yolo, iou_thresh=iou_thresh, conf_thresh=conf_thresh
    )
    yolo_match_by_gt = {m.gt_idx: m for m in yolo_match.matches}

    unmatched_gt_indices = [idx for idx in range(len(gt_noncrowd)) if idx not in yolo_match_by_gt]
    unmatched_gt_boxes = [gt_boxes[idx] for idx in unmatched_gt_indices]
    sahi_match = match_greedy_conf(
        unmatched_gt_boxes, cleaned_sahi, iou_thresh=iou_thresh, conf_thresh=conf_thresh
    )
    sahi_match_by_gt = {
        unmatched_gt_indices[m.gt_idx]: m for m in sahi_match.matches
    }
    matched_sahi_pred_indices = {m.pred_idx for m in sahi_match.matches}

    yolo_cvat_boxes = [
        {
            "label": "YOLO_PERSON",
            "bbox": det["bbox"],
            "confidence": round(float(det["conf"]), 4),
            "height_px": round(float(det["bbox"][3]), 2),
        }
        for det in eligible_yolo
    ]
    sahi_cvat_boxes = [
        {
            "label": "SAHI_PERSON",
            "bbox": det["bbox"],
            "confidence": round(float(det["conf"]), 4),
            "height_px": round(float(det["bbox"][3]), 2),
        }
        for det in cleaned_sahi
    ]

    fn_review_boxes: list[dict[str, Any]] = []
    final_qc_boxes: list[dict[str, Any]] = []

    small_gt_count = 0
    detected_person_count = 0
    recovered_small_fn = 0
    unrecovered_small_fn = 0
    min_small_h: float | None = None

    for gt_idx, ann in enumerate(gt_noncrowd):
        bbox = ann["bbox"]
        h_px = float(bbox[3])
        ann_id = str(ann.get("id", gt_idx))
        is_small = 0.0 < h_px < SMALL_PERSON_MAX_HEIGHT
        if is_small:
            small_gt_count += 1
            if min_small_h is None or h_px < min_small_h:
                min_small_h = h_px

        if gt_idx in yolo_match_by_gt:
            m = yolo_match_by_gt[gt_idx]
            det = eligible_yolo[m.pred_idx]
            detected_person_count += 1
            final_qc_boxes.append(
                {
                    "label": "DETECTED_PERSON",
                    "bbox": bbox,
                    "confidence": round(float(det["conf"]), 4),
                    "height_px": round(h_px, 2),
                    "matched_iou": round(float(m.iou), 4),
                    "source_annotation_id": ann_id,
                    "review_status": "YOLO_MATCHED",
                }
            )
            continue

        if is_small:
            if gt_idx in sahi_match_by_gt:
                m = sahi_match_by_gt[gt_idx]
                det = cleaned_sahi[m.pred_idx]
                recovered_small_fn += 1
                final_qc_boxes.append(
                    {
                        "label": "RECOVERED_SMALL_PERSON",
                        "bbox": bbox,
                        "confidence": round(float(det["conf"]), 4),
                        "height_px": round(h_px, 2),
                        "matched_iou": round(float(m.iou), 4),
                        "source_annotation_id": ann_id,
                        "review_status": "SAHI_RECOVERED",
                    }
                )
                fn_review_boxes.append(
                    {
                        "label": "MISSED_SMALL_PERSON",
                        "bbox": bbox,
                        "height_px": round(h_px, 2),
                        "source_annotation_id": ann_id,
                        "recovery_status": "RECOVERED",
                        "review_status": "PENDING",
                    }
                )
            else:
                unrecovered_small_fn += 1
                final_qc_boxes.append(
                    {
                        "label": "UNRECOVERED_SMALL_PERSON",
                        "bbox": bbox,
                        "confidence": 0.0,
                        "height_px": round(h_px, 2),
                        "matched_iou": 0.0,
                        "source_annotation_id": ann_id,
                        "review_status": "MISSED_BY_BOTH",
                    }
                )
                fn_review_boxes.append(
                    {
                        "label": "MISSED_SMALL_PERSON",
                        "bbox": bbox,
                        "height_px": round(h_px, 2),
                        "source_annotation_id": ann_id,
                        "recovery_status": "UNRECOVERED",
                        "review_status": "PENDING",
                    }
                )

    aux_fp_crowd = 0
    aux_fp_unmatched = 0
    for pred_idx, det in enumerate(cleaned_sahi):
        if pred_idx in matched_sahi_pred_indices:
            continue
        pbox = det["bbox"]
        overlaps_noncrowd = any(
            compute_iou_xywh(pbox, g["bbox"]) >= iou_thresh
            or compute_ioa_smaller_xywh(pbox, g["bbox"]) >= ioa_thresh
            for g in gt_noncrowd
        )
        if overlaps_noncrowd:
            continue

        overlaps_crowd = any(
            compute_iou_xywh(pbox, c["bbox"]) >= iou_thresh
            or compute_ioa_smaller_xywh(pbox, c["bbox"]) >= ioa_thresh
            for c in gt_crowd
        )
        if overlaps_crowd:
            aux_fp_crowd += 1
            fp_status = "CROWD_AMBIGUOUS"
        else:
            aux_fp_unmatched += 1
            fp_status = "UNMATCHED_FP"

        final_qc_boxes.append(
            {
                "label": "AUXILIARY_FALSE_POSITIVE",
                "bbox": pbox,
                "confidence": round(float(det["conf"]), 4),
                "height_px": round(float(pbox[3]), 2),
                "matched_iou": 0.0,
                "source_annotation_id": f"sahi_{image_id}_{pred_idx}",
                "review_status": fp_status,
            }
        )

    total_small_fn = recovered_small_fn + unrecovered_small_fn
    return ImageClassificationResult(
        image_id=image_id,
        file_name=file_name,
        width=width,
        height=height,
        share_allowed=share_allowed,
        in_baseline=in_baseline,
        in_proposed=in_proposed,
        yolo_boxes=yolo_cvat_boxes,
        raw_sahi_count=raw_sahi_count,
        intra_suppressed_count=intra_suppressed,
        yolo_suppressed_count=yolo_suppressed,
        cleaned_sahi_boxes=sahi_cvat_boxes,
        fn_review_boxes=fn_review_boxes,
        final_qc_boxes=final_qc_boxes,
        gt_noncrowd_count=len(gt_noncrowd),
        gt_crowd_count=len(gt_crowd),
        small_gt_count=small_gt_count,
        detected_person_count=detected_person_count,
        total_small_fn=total_small_fn,
        recovered_small_fn=recovered_small_fn,
        unrecovered_small_fn=unrecovered_small_fn,
        auxiliary_fp_total=aux_fp_crowd + aux_fp_unmatched,
        auxiliary_fp_crowd_ambiguous=aux_fp_crowd,
        auxiliary_fp_unmatched=aux_fp_unmatched,
        min_small_height_px=round(min_small_h, 2) if min_small_h is not None else None,
    )


def write_cvat_xml(
    images_info: Sequence[Mapping[str, Any]],
    annotations_by_image: Mapping[int, Sequence[Mapping[str, Any]]],
    labels_spec: Sequence[Mapping[str, str]],
    attributes_spec: Sequence[Mapping[str, str]],
    output_xml_path: str | Path,
    task_name: str,
) -> Path:
    """Write a CVAT for Images 1.1 XML file with custom labels and minimal attributes."""
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"

    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "name").text = task_name
    ET.SubElement(task, "size").text = str(len(images_info))
    ET.SubElement(task, "mode").text = "annotation"
    ET.SubElement(task, "overlap").text = "0"

    labels_el = ET.SubElement(task, "labels")
    for lbl in labels_spec:
        label_el = ET.SubElement(labels_el, "label")
        ET.SubElement(label_el, "name").text = lbl["name"]
        ET.SubElement(label_el, "color").text = lbl["color"]
        ET.SubElement(label_el, "type").text = "rectangle"
        attrs_el = ET.SubElement(label_el, "attributes")
        for attr in attributes_spec:
            attr_el = ET.SubElement(attrs_el, "attribute")
            ET.SubElement(attr_el, "name").text = attr["name"]
            ET.SubElement(attr_el, "mutable").text = "False"
            ET.SubElement(attr_el, "input_type").text = attr["input_type"]
            ET.SubElement(attr_el, "default_value").text = attr["default_value"]
            ET.SubElement(attr_el, "values").text = ""

    allowed_labels = {lbl["name"] for lbl in labels_spec}
    for img_info in images_info:
        img_id = int(img_info["id"])
        img_name = str(img_info["file_name"])
        img_w = int(img_info["width"])
        img_h = int(img_info["height"])

        img_el = ET.SubElement(
            root,
            "image",
            {
                "id": str(img_id),
                "name": img_name,
                "width": str(img_w),
                "height": str(img_h),
            },
        )
        for ann in annotations_by_image.get(img_id, ()):
            label_name = str(ann["label"])
            if label_name not in allowed_labels:
                raise ValueError(f"Label '{label_name}' not in allowed labels {sorted(allowed_labels)}")
            xtl, ytl, xbr, ybr = coco_xywh_to_cvat_xyxy(ann["bbox"], img_w, img_h)
            box_el = ET.SubElement(
                img_el,
                "box",
                {
                    "label": label_name,
                    "source": "manual",
                    "occluded": "0",
                    "xtl": f"{xtl:.2f}",
                    "ytl": f"{ytl:.2f}",
                    "xbr": f"{xbr:.2f}",
                    "ybr": f"{ybr:.2f}",
                    "z_order": "0",
                },
            )
            for attr in attributes_spec:
                aname = attr["name"]
                attr_el = ET.SubElement(box_el, "attribute", {"name": aname})
                attr_el.text = str(ann.get(aname, attr["default_value"]))

    raw_bytes = ET.tostring(root, encoding="utf-8")
    pretty_xml = minidom.parseString(raw_bytes).toprettyxml(indent="  ", encoding="utf-8")
    out_path = Path(output_xml_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(pretty_xml)
    return out_path


def select_demo_shortlist(
    results: Sequence[ImageClassificationResult],
    target_count: int = 10,
) -> list[dict[str, Any]]:
    """Select 10 representative frames prioritizing share_allowed=yes."""
    selected: list[dict[str, Any]] = []
    used_ids: set[int] = set()

    def _share_rank(r: ImageClassificationResult) -> int:
        return 0 if r.share_allowed == "yes" else 1

    def _pick(
        category: str,
        candidates: Sequence[ImageClassificationResult],
        count: int,
    ) -> None:
        picked = 0
        for r in candidates:
            if r.image_id in used_ids:
                continue
            used_ids.add(r.image_id)
            selected.append(
                {
                    "image_id": r.image_id,
                    "file_name": r.file_name,
                    "share_allowed": r.share_allowed,
                    "category": category,
                    "in_baseline": r.in_baseline,
                    "in_proposed": r.in_proposed,
                    "gt_noncrowd_count": r.gt_noncrowd_count,
                    "gt_crowd_count": r.gt_crowd_count,
                    "small_gt_count": r.small_gt_count,
                    "detected_person_count": r.detected_person_count,
                    "recovered_small_fn": r.recovered_small_fn,
                    "unrecovered_small_fn": r.unrecovered_small_fn,
                    "auxiliary_fp_crowd_ambiguous": r.auxiliary_fp_crowd_ambiguous,
                    "auxiliary_fp_unmatched": r.auxiliary_fp_unmatched,
                    "min_small_height_px": r.min_small_height_px,
                }
            )
            picked += 1
            if picked >= count:
                break

    # 1. 2 SAHI recovered clearly (high recovered_small_fn, low unmatched FP)
    _pick(
        "sahi_recovered_clear",
        sorted(
            [r for r in results if r.recovered_small_fn >= 2],
            key=lambda r: (_share_rank(r), r.auxiliary_fp_unmatched, -r.recovered_small_fn, r.image_id),
        ),
        2,
    )
    # 2. 2 crowded scenes
    _pick(
        "crowded_scene",
        sorted(
            [r for r in results if r.gt_noncrowd_count >= 8 or r.gt_crowd_count > 0],
            key=lambda r: (_share_rank(r), -(r.gt_noncrowd_count + r.gt_crowd_count * 5), r.image_id),
        ),
        2,
    )
    # 3. 2 distant small persons
    _pick(
        "distant_small_persons",
        sorted(
            [r for r in results if r.small_gt_count >= 2 and r.min_small_height_px is not None],
            key=lambda r: (_share_rank(r), r.min_small_height_px or 999.0, -r.small_gt_count, r.image_id),
        ),
        2,
    )
    # 4. 2 auxiliary FP frames
    _pick(
        "auxiliary_fp",
        sorted(
            [r for r in results if r.auxiliary_fp_unmatched >= 1],
            key=lambda r: (_share_rank(r), -r.auxiliary_fp_unmatched, r.image_id),
        ),
        2,
    )
    # 5. 2 both YOLO + SAHI missed
    _pick(
        "both_missed",
        sorted(
            [r for r in results if r.unrecovered_small_fn >= 2],
            key=lambda r: (_share_rank(r), -r.unrecovered_small_fn, r.image_id),
        ),
        2,
    )

    if len(selected) < target_count:
        _pick(
            "additional_representative",
            sorted(results, key=lambda r: (_share_rank(r), -r.total_small_fn, r.image_id)),
            target_count - len(selected),
        )

    return selected[:target_count]


def run_cvat_refactor(
    baseline_csv: Path = DEFAULT_BASELINE_CSV,
    proposed_csv: Path = DEFAULT_PROPOSED_CSV,
    pool_preds_json: Path = DEFAULT_POOL_PREDS_JSON,
    coco_gt_json: Path = DEFAULT_COCO_GT_JSON,
    manifest_csv: Path = DEFAULT_MANIFEST_CSV,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Execute the full refactored CVAT export and return the accounting summary."""
    with baseline_csv.open("r", encoding="utf-8") as f:
        baseline_ids = {int(row["image_id"]) for row in csv.DictReader(f)}
    with proposed_csv.open("r", encoding="utf-8") as f:
        proposed_ids = {int(row["image_id"]) for row in csv.DictReader(f)}
    union_ids = sorted(baseline_ids | proposed_ids)

    share_map: dict[int, str] = {}
    if manifest_csv.exists():
        with manifest_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                item_id = int(str(row["source_item_id"]).split(".")[0])
                share_map[item_id] = str(row["share_allowed"]).strip()

    preds_payload = json.loads(pool_preds_json.read_text(encoding="utf-8"))
    preds_by_id = {int(item["image_id"]): item for item in preds_payload["images"]}

    coco_payload = json.loads(coco_gt_json.read_text(encoding="utf-8"))
    coco_images_by_id = {int(img["id"]): img for img in coco_payload["images"]}
    gt_person_by_img: dict[int, list[dict[str, Any]]] = {img_id: [] for img_id in union_ids}
    for ann in coco_payload["annotations"]:
        img_id = int(ann["image_id"])
        if img_id in gt_person_by_img and int(ann["category_id"]) == 1:
            gt_person_by_img[img_id].append(ann)

    results: list[ImageClassificationResult] = []
    images_info: list[dict[str, Any]] = []
    task_b_anns: dict[int, list[dict[str, Any]]] = {}
    task_c_anns: dict[int, list[dict[str, Any]]] = {}
    task_d_anns: dict[int, list[dict[str, Any]]] = {}
    task_e_anns: dict[int, list[dict[str, Any]]] = {}

    for img_id in union_ids:
        pred_entry = preds_by_id[img_id]
        coco_img = coco_images_by_id[img_id]
        width = int(pred_entry.get("width", coco_img["width"]))
        height = int(pred_entry.get("height", coco_img["height"]))
        file_name = str(pred_entry.get("file_name", coco_img["file_name"]))

        res = classify_image_annotations(
            image_id=img_id,
            file_name=file_name,
            width=width,
            height=height,
            gt_person_anns=gt_person_by_img[img_id],
            yolo_detections=pred_entry.get("yolo_detections", []),
            aux_detections=pred_entry.get("aux_detections", []),
            share_allowed=share_map.get(img_id, "unknown"),
            in_baseline=img_id in baseline_ids,
            in_proposed=img_id in proposed_ids,
        )
        results.append(res)
        images_info.append({"id": img_id, "file_name": file_name, "width": width, "height": height})
        task_b_anns[img_id] = res.yolo_boxes
        task_c_anns[img_id] = res.cleaned_sahi_boxes
        task_d_anns[img_id] = res.fn_review_boxes
        task_e_anns[img_id] = res.final_qc_boxes

    output_dir.mkdir(parents=True, exist_ok=True)
    write_cvat_xml(
        images_info, task_b_anns, TASK_B_LABELS, TASK_B_ATTRIBUTES,
        output_dir / "task_b_yolo_baseline.xml", "T048-DAY16-B-YOLO-BASELINE",
    )
    write_cvat_xml(
        images_info, task_c_anns, TASK_C_LABELS, TASK_C_ATTRIBUTES,
        output_dir / "task_c_sahi_detection.xml", "T048-DAY16-C-SAHI-DETECTION",
    )
    write_cvat_xml(
        images_info, task_d_anns, TASK_D_LABELS, TASK_D_ATTRIBUTES,
        output_dir / "task_d_fn_review.xml", "T048-DAY16-D-FN-REVIEW",
    )
    write_cvat_xml(
        images_info, task_e_anns, TASK_E_LABELS, TASK_E_ATTRIBUTES,
        output_dir / "task_e_final_qc_demo.xml", "T048-DAY16-E-FINAL-QC-DEMO",
    )

    shortlist = select_demo_shortlist(results, target_count=10)
    shortlist_ids = {item["image_id"] for item in shortlist}
    shortlist_images_info = [img for img in images_info if img["id"] in shortlist_ids]
    shortlist_anns = {img_id: task_e_anns[img_id] for img_id in shortlist_ids}
    write_cvat_xml(
        shortlist_images_info, shortlist_anns, TASK_E_LABELS, TASK_E_ATTRIBUTES,
        output_dir / "task_f_demo_shortlist.xml", "T048-DAY16-F-DEMO-SHORTLIST",
    )

    (output_dir / "demo_shortlist.json").write_text(
        json.dumps(
            {
                "_meta": {
                    "status": "ACTIVE_SSOT",
                    "ttl": "14d",
                    "owner": "A02",
                    "created": "2026-11-30",
                    "expires": "2026-12-14",
                },
                "count": len(shortlist),
                "frames": shortlist,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    total_small_fn = sum(r.total_small_fn for r in results)
    recovered_small_fn = sum(r.recovered_small_fn for r in results)
    unrecovered_small_fn = sum(r.unrecovered_small_fn for r in results)
    if total_small_fn != recovered_small_fn + unrecovered_small_fn:
        raise AssertionError(
            f"Accounting invariant violated: {total_small_fn} != {recovered_small_fn} + {unrecovered_small_fn}"
        )

    summary = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "14d",
            "owner": "A02",
            "created": "2026-11-30",
            "expires": "2026-12-14",
        },
        "thresholds": {
            "conf_threshold": CONF_THRESHOLD,
            "iou_threshold": IOU_THRESHOLD,
            "ioa_threshold": IOA_THRESHOLD,
            "small_person_max_height_px": SMALL_PERSON_MAX_HEIGHT,
        },
        "frame_counts": {
            "baseline_frames": len(baseline_ids),
            "proposed_frames": len(proposed_ids),
            "union_frames": len(union_ids),
            "share_allowed_yes": sum(1 for r in results if r.share_allowed == "yes"),
            "share_allowed_review": sum(1 for r in results if r.share_allowed == "review"),
        },
        "sahi_suppression": {
            "raw_sahi_boxes_ge_030": sum(r.raw_sahi_count for r in results),
            "intra_sahi_suppressed": sum(r.intra_suppressed_count for r in results),
            "yolo_overlap_suppressed": sum(r.yolo_suppressed_count for r in results),
            "cleaned_sahi_boxes": sum(len(r.cleaned_sahi_boxes) for r in results),
            "yolo_boxes": sum(len(r.yolo_boxes) for r in results),
        },
        "gt_accounting": {
            "total_gt_person_noncrowd": sum(r.gt_noncrowd_count for r in results),
            "total_gt_person_crowd": sum(r.gt_crowd_count for r in results),
            "total_small_gt_person": sum(r.small_gt_count for r in results),
            "detected_person": sum(r.detected_person_count for r in results),
            "total_small_fn": total_small_fn,
            "recovered_small_fn": recovered_small_fn,
            "unrecovered_small_fn": unrecovered_small_fn,
            "invariant_holds": total_small_fn == (recovered_small_fn + unrecovered_small_fn),
        },
        "auxiliary_fp_accounting": {
            "auxiliary_false_positive_total": sum(r.auxiliary_fp_total for r in results),
            "crowd_ambiguous": sum(r.auxiliary_fp_crowd_ambiguous for r in results),
            "unmatched_fp": sum(r.auxiliary_fp_unmatched for r in results),
        },
    }
    (output_dir / "accounting_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate refactored CVAT 1.1 XMLs and accounting.")
    parser.add_argument("--baseline-csv", type=Path, default=DEFAULT_BASELINE_CSV)
    parser.add_argument("--proposed-csv", type=Path, default=DEFAULT_PROPOSED_CSV)
    parser.add_argument("--pool-preds-json", type=Path, default=DEFAULT_POOL_PREDS_JSON)
    parser.add_argument("--coco-gt-json", type=Path, default=DEFAULT_COCO_GT_JSON)
    parser.add_argument("--manifest-csv", type=Path, default=DEFAULT_MANIFEST_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    summary = run_cvat_refactor(
        baseline_csv=args.baseline_csv,
        proposed_csv=args.proposed_csv,
        pool_preds_json=args.pool_preds_json,
        coco_gt_json=args.coco_gt_json,
        manifest_csv=args.manifest_csv,
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

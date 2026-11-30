# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A07
# @created: 2026-11-30
# @expires: never
"""Locked-list verification against private POOL ground truth (Day 16 Lab A).

Reads:
  - artifacts/selection_hashes.json
  - artifacts/baseline_locked.csv
  - artifacts/proposed_locked.csv
  - artifacts/pool_yolo_preds.json
  - artifacts/pool_sahi_480.json
  - private_gt/annotations_pool.json

Outputs:
  - evidence/selected.csv
  - artifacts/pool_verification_details.json
  - reports/verification_summary.json
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

HASHES_PATH = ROOT / "artifacts" / "selection_hashes.json"
BASELINE_CSV = ROOT / "artifacts" / "baseline_locked.csv"
PROPOSED_CSV = ROOT / "artifacts" / "proposed_locked.csv"
YOLO_PREDS_PATH = ROOT / "artifacts" / "pool_yolo_preds.json"
SAHI_PREDS_PATH = ROOT / "artifacts" / "pool_sahi_480.json"
PRIVATE_GT_PATH = ROOT / "private_gt" / "annotations_pool.json"

EVIDENCE_CSV = ROOT / "evidence" / "selected.csv"
DETAILS_JSON = ROOT / "artifacts" / "pool_verification_details.json"
SUMMARY_JSON = ROOT / "reports" / "verification_summary.json"

CONF_THRESH = 0.30
IOU_THRESH = 0.50
SMALL_HEIGHT_MAX = 32.0
REFERENCE_DOC = "reports/EXPERIMENT_RESULTS.md"


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_locked_hashes() -> dict[str, str]:
    """Verify SHA-256 of locked selection CSVs against selection_hashes.json."""
    if not HASHES_PATH.exists():
        raise FileNotFoundError(f"Missing selection hashes file: {HASHES_PATH}")
    hashes_data = json.loads(HASHES_PATH.read_text(encoding="utf-8"))
    expected_map: dict[str, str] = hashes_data.get("hashes", {})

    verified: dict[str, str] = {}
    for rel_path in ("artifacts/baseline_locked.csv", "artifacts/proposed_locked.csv"):
        if rel_path not in expected_map:
            raise KeyError(f"Expected hash entry missing for {rel_path} in {HASHES_PATH}")
        actual = sha256_file(ROOT / rel_path)
        expected = expected_map[rel_path]
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {rel_path}! Expected {expected}, got {actual}. "
                "Locked selection list may have been tampered with."
            )
        verified[rel_path] = actual
    return verified


def load_locked_csv(path: Path) -> list[dict[str, Any]]:
    """Load locked selection CSV rows."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "rank": int(row["rank"]),
                    "sample_id": row["sample_id"].strip(),
                    "image_id": int(row["image_id"]),
                }
            )
    if len(rows) != 30:
        raise ValueError(f"Expected 30 rows in {path}, got {len(rows)}")
    return rows


def compute_iou_xyxy(box_a: list[float], box_b: list[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def greedy_match_1to1(
    gt_boxes_xyxy: list[list[float]],
    preds: list[dict[str, Any]],
    iou_thresh: float = IOU_THRESH,
) -> dict[int, float]:
    """Greedy 1-to-1 matching sorted by prediction confidence descending.

    Returns mapping {gt_idx: matched_iou} for matched GT boxes.
    """
    sorted_preds = sorted(preds, key=lambda d: float(d["confidence"]), reverse=True)
    matched: dict[int, float] = {}

    for pred in sorted_preds:
        p_box = [float(v) for v in pred["bbox_xyxy"]]
        best_iou = 0.0
        best_gt_idx = -1
        for idx, g_box in enumerate(gt_boxes_xyxy):
            if idx in matched:
                continue
            iou = compute_iou_xyxy(p_box, g_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = idx
        if best_gt_idx >= 0 and best_iou >= iou_thresh:
            matched[best_gt_idx] = best_iou

    return matched


def main() -> None:
    verified_hashes = verify_locked_hashes()
    print("[OK] SHA-256 verified for baseline_locked.csv and proposed_locked.csv")

    baseline_rows = load_locked_csv(BASELINE_CSV)
    proposed_rows = load_locked_csv(PROPOSED_CSV)

    baseline_ids = {r["image_id"] for r in baseline_rows}
    proposed_ids = {r["image_id"] for r in proposed_rows}
    union_ids = sorted(baseline_ids | proposed_ids)

    yolo_raw = json.loads(YOLO_PREDS_PATH.read_text(encoding="utf-8"))
    yolo_by_id: dict[int, dict[str, Any]] = {
        int(img["image_id"]): img for img in yolo_raw["images"]
    }

    sahi_raw = json.loads(SAHI_PREDS_PATH.read_text(encoding="utf-8"))
    sahi_by_id: dict[int, dict[str, Any]] = {
        int(img["image_id"]): img for img in sahi_raw["images"]
    }

    gt_raw = json.loads(PRIVATE_GT_PATH.read_text(encoding="utf-8"))
    gt_images_by_id: dict[int, dict[str, Any]] = {
        int(img["id"]): img for img in gt_raw["images"]
    }
    gt_anns_by_image: dict[int, list[dict[str, Any]]] = {iid: [] for iid in union_ids}
    for ann in gt_raw["annotations"]:
        iid = int(ann["image_id"])
        if iid not in gt_anns_by_image:
            continue
        if int(ann.get("category_id", -1)) == 1 and int(ann.get("iscrowd", 0)) == 0:
            gt_anns_by_image[iid].append(ann)

    details_by_id: dict[int, dict[str, Any]] = {}
    details_list: list[dict[str, Any]] = []

    for iid in union_ids:
        img_info = gt_images_by_id[iid]
        gt_anns = gt_anns_by_image[iid]
        gt_boxes_xyxy = [
            [
                float(ann["bbox"][0]),
                float(ann["bbox"][1]),
                float(ann["bbox"][0]) + float(ann["bbox"][2]),
                float(ann["bbox"][1]) + float(ann["bbox"][3]),
            ]
            for ann in gt_anns
        ]

        yolo_entry = yolo_by_id[iid]
        yolo_dets = [
            d for d in yolo_entry.get("detections", []) if float(d["confidence"]) >= CONF_THRESH
        ]
        sahi_entry = sahi_by_id[iid]
        sahi_count = len(sahi_entry.get("sahi_detections", []))

        matched_map = greedy_match_1to1(gt_boxes_xyxy, yolo_dets, iou_thresh=IOU_THRESH)

        missed_small: list[dict[str, Any]] = []
        for idx, ann in enumerate(gt_anns):
            bbox_xywh = [float(v) for v in ann["bbox"]]
            h_px = bbox_xywh[3]
            if 0.0 < h_px < SMALL_HEIGHT_MAX and idx not in matched_map:
                # Compute max IoU against any conf>=0.30 pred for diagnostic transparency
                g_box = gt_boxes_xyxy[idx]
                best_any_iou = 0.0
                for pred in yolo_dets:
                    iou_val = compute_iou_xyxy([float(v) for v in pred["bbox_xyxy"]], g_box)
                    if iou_val > best_any_iou:
                        best_any_iou = iou_val
                missed_small.append(
                    {
                        "annotation_id": int(ann["id"]),
                        "bbox_xywh": [round(v, 3) for v in bbox_xywh],
                        "height_px": round(h_px, 3),
                        "matched_iou": round(best_any_iou, 6) if best_any_iou > 0.0 else 0.0,
                    }
                )

        is_verified = len(missed_small) >= 1
        sample_id = f"{iid:012d}"
        rec = {
            "image_id": iid,
            "sample_id": sample_id,
            "file_name": img_info["file_name"],
            "width": int(img_info["width"]),
            "height": int(img_info["height"]),
            "in_baseline": iid in baseline_ids,
            "in_proposed": iid in proposed_ids,
            "verified": is_verified,
            "missed_small_count": len(missed_small),
            "gt_persons": len(gt_anns),
            "yolo_persons": len(yolo_dets),
            "sahi_persons": sahi_count,
            "missed_small_persons": missed_small,
        }
        details_by_id[iid] = rec
        details_list.append(rec)

    # Write evidence/selected.csv
    EVIDENCE_CSV.parent.mkdir(parents=True, exist_ok=True)
    with EVIDENCE_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "rank", "sample_id", "verified", "reference"])
        for row in baseline_rows:
            v = details_by_id[row["image_id"]]["verified"]
            writer.writerow(
                ["baseline", row["rank"], row["sample_id"], "true" if v else "false", REFERENCE_DOC]
            )
        for row in proposed_rows:
            v = details_by_id[row["image_id"]]["verified"]
            writer.writerow(
                ["proposed", row["rank"], row["sample_id"], "true" if v else "false", REFERENCE_DOC]
            )

    # Write artifacts/pool_verification_details.json
    details_payload = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "14d",
            "owner": "A07",
            "created": "2026-11-30",
            "expires": "2026-12-14",
        },
        "conf_thresh": CONF_THRESH,
        "iou_thresh": IOU_THRESH,
        "small_height_max_px": SMALL_HEIGHT_MAX,
        "union_count": len(union_ids),
        "images": details_list,
    }
    DETAILS_JSON.write_text(
        json.dumps(details_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Compute summary stats
    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        selected = len(rows)
        v_true = sum(1 for r in rows if details_by_id[r["image_id"]]["verified"])
        v_false = selected - v_true
        yield_val = round(v_true / selected, 6) if selected else 0.0
        total_missed = sum(details_by_id[r["image_id"]]["missed_small_count"] for r in rows)
        return {
            "selected": selected,
            "verified_true": v_true,
            "verified_false": v_false,
            "yield": yield_val,
            "yield_pct": round(yield_val * 100.0, 2),
            "total_missed_small_persons": total_missed,
        }

    base_stats = summarize(baseline_rows)
    prop_stats = summarize(proposed_rows)
    improvement_pp = round((prop_stats["yield"] - base_stats["yield"]) * 100.0, 2)

    summary_payload = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "14d",
            "owner": "A07",
            "created": "2026-11-30",
            "expires": "2026-12-14",
        },
        "protocol_commit": "783aabb",
        "sha256_verified": verified_hashes,
        "union_unique_images": len(union_ids),
        "overlap_images": len(baseline_ids & proposed_ids),
        "baseline": base_stats,
        "proposed": prop_stats,
        "improvement_pp": improvement_pp,
    }
    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("=== VERIFICATION SUMMARY ===")
    print("Union unique images:", len(union_ids))
    print("Baseline:", base_stats)
    print("Proposed:", prop_stats)
    print(f"Improvement (pp): {improvement_pp:+.2f} pp")


if __name__ == "__main__":
    main()

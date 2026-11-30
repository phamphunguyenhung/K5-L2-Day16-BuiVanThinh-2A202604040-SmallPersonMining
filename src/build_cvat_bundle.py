# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A08
# @created: 2026-11-30
# @expires: never
"""Build CVAT 1.1 XML bundle, review CSV, QC renders, screenshots, and attempt CVAT upload."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
from typing import Any

from src.cvat_export import (
    DEFAULT_CVAT_URL,
    DEFAULT_TASK_NAME,
    build_cvat_xml,
    render_qc_visualizations,
    upload_to_cvat_api,
)

ROOT = Path(__file__).resolve().parent.parent
DETAILS_JSON = ROOT / "artifacts" / "pool_verification_details.json"
YOLO_PREDS_JSON = ROOT / "artifacts" / "pool_yolo_preds.json"
SAHI_PREDS_JSON = ROOT / "artifacts" / "pool_sahi_480.json"
PRIVATE_GT_JSON = ROOT / "private_gt" / "annotations_pool.json"
POOL_IMAGES_DIR = ROOT / "public_pool" / "images"

OUT_XML = ROOT / "artifacts" / "cvat_t048_export.xml"
OUT_CSV = ROOT / "artifacts" / "cvat_review_frames.csv"
OUT_QC_DIR = ROOT / "artifacts" / "qc_renders"
OUT_SCREENSHOTS_DIR = ROOT / "evidence" / "screenshots"
OUT_UPLOAD_STATUS = ROOT / "artifacts" / "cvat_upload_status.json"
ENV_LOCAL_PATH = Path(r"D:\06-Learning\AIA-VINGROUP\a48\.env.local")


def _load_cvat_token(env_path: Path = ENV_LOCAL_PATH) -> str | None:
    """Read CVAT_TOKEN from .env.local or process environment without persisting it."""
    if env_path.exists():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() == "CVAT_TOKEN":
                token = val.strip().strip('"').strip("'")
                if token:
                    return token
    env_tok = os.environ.get("CVAT_TOKEN", "").strip()
    return env_tok or None


def _build_annotations_map(
    union_images: list[dict[str, Any]],
    yolo_by_id: dict[int, dict[str, Any]],
    sahi_by_id: dict[int, dict[str, Any]],
    gt_by_id: dict[int, list[dict[str, Any]]],
) -> dict[int, list[dict[str, Any]]]:
    """Assemble GT_PERSON, YOLO_PERSON, SAHI_PERSON, and MISSED_SMALL_PERSON boxes per image."""
    annotations_by_image: dict[int, list[dict[str, Any]]] = {}

    for item in union_images:
        img_id = int(item["image_id"])
        ver_status = "verified" if item.get("verified") else "unverified"
        anns: list[dict[str, Any]] = []

        # 1. GT_PERSON boxes (from private_gt if available)
        for gt_ann in gt_by_id.get(img_id, []):
            bbox = gt_ann["bbox"]
            anns.append(
                {
                    "label": "GT_PERSON",
                    "bbox": bbox,
                    "confidence": 1.0,
                    "height_px": round(float(bbox[3]), 2),
                    "matched_iou": 0.0,
                    "annotation_id": gt_ann.get("id", ""),
                    "verification_status": ver_status,
                }
            )

        # 2. YOLO_PERSON detections
        for idx, det in enumerate(yolo_by_id.get(img_id, {}).get("detections", [])):
            anns.append(
                {
                    "label": "YOLO_PERSON",
                    "bbox": det["bbox_xywh"],
                    "confidence": round(float(det.get("confidence", 0.0)), 4),
                    "height_px": round(float(det.get("height_px", det["bbox_xywh"][3])), 2),
                    "matched_iou": 0.0,
                    "annotation_id": f"yolo_{img_id}_{idx}",
                    "verification_status": ver_status,
                }
            )

        # 3. SAHI_PERSON detections
        for idx, det in enumerate(sahi_by_id.get(img_id, {}).get("sahi_detections", [])):
            anns.append(
                {
                    "label": "SAHI_PERSON",
                    "bbox": det["bbox_xywh"],
                    "confidence": round(float(det.get("confidence", 0.0)), 4),
                    "height_px": round(float(det.get("height_px", det["bbox_xywh"][3])), 2),
                    "matched_iou": 0.0,
                    "annotation_id": f"sahi_{img_id}_{idx}",
                    "verification_status": ver_status,
                }
            )

        # 4. MISSED_SMALL_PERSON boxes (0 < h < 32 px missed by YOLO)
        for m in item.get("missed_small_persons", []):
            anns.append(
                {
                    "label": "MISSED_SMALL_PERSON",
                    "bbox": m["bbox_xywh"],
                    "confidence": 1.0,
                    "height_px": round(float(m.get("height_px", m["bbox_xywh"][3])), 2),
                    "matched_iou": round(float(m.get("matched_iou", 0.0)), 4),
                    "annotation_id": m.get("annotation_id", ""),
                    "verification_status": ver_status,
                }
            )

        annotations_by_image[img_id] = anns

    return annotations_by_image


def _select_representative_cases(
    union_images: list[dict[str, Any]],
    sahi_by_id: dict[int, dict[str, Any]],
) -> list[tuple[str, dict[str, Any]]]:
    """Select 4 distinct representative cases for visual evidence screenshots."""
    enriched: list[dict[str, Any]] = []
    for item in union_images:
        img_id = int(item["image_id"])
        sahi_entry = sahi_by_id.get(img_id, {})
        enriched.append(
            {
                **item,
                "sahi_score": float(sahi_entry.get("mining_score", 0.0)),
                "yolo_person_count": int(
                    sahi_entry.get("yolo_person_count", item.get("yolo_persons", 0))
                ),
            }
        )

    used_ids: set[int] = set()
    selected: list[tuple[str, dict[str, Any]]] = []

    def _pick(
        filename: str,
        candidates: list[dict[str, Any]],
        fallback: list[dict[str, Any]] | None = None,
    ) -> None:
        for cand in candidates:
            if int(cand["image_id"]) not in used_ids:
                used_ids.add(int(cand["image_id"]))
                selected.append((filename, cand))
                return
        if fallback:
            for cand in fallback:
                if int(cand["image_id"]) not in used_ids:
                    used_ids.add(int(cand["image_id"]))
                    selected.append((filename, cand))
                    return
        raise RuntimeError(f"Could not select a candidate for {filename}")

    # Case 1: Proposed TP (sahi_score > 0 and verified=True)
    c1 = sorted(
        [r for r in enriched if r.get("in_proposed") and r["sahi_score"] > 0 and r.get("verified")],
        key=lambda r: (-r["sahi_score"], -int(r.get("missed_small_count", 0))),
    )
    _pick("01_proposed_tp_sahi_caught.png", c1)

    # Case 2: Clear MISSED_SMALL_PERSON (0 < h < 32 px missed by YOLO)
    c2 = sorted(
        [r for r in enriched if int(r.get("missed_small_count", 0)) > 0],
        key=lambda r: (-int(r.get("missed_small_count", 0)), -r["sahi_score"]),
    )
    _pick("02_yolo_missed_small_person.png", c2)

    # Case 3: Proposed FP / limitation (sahi_score > 0 and verified=False)
    c3 = sorted(
        [r for r in enriched if r.get("in_proposed") and r["sahi_score"] > 0 and not r.get("verified")],
        key=lambda r: (-r["sahi_score"], -int(r.get("sahi_persons", 0))),
    )
    c3_fallback = sorted(
        [r for r in enriched if r.get("verified")],
        key=lambda r: (-r["yolo_person_count"], -int(r.get("gt_persons", 0))),
    )
    _pick("03_proposed_fp_limitation.png", c3, fallback=c3_fallback)

    # Case 4: High yolo_person_count / tie-breaker with verified=True
    c4 = sorted(
        [r for r in enriched if r.get("verified")],
        key=lambda r: (-r["yolo_person_count"], -int(r.get("gt_persons", 0))),
    )
    _pick("04_dense_crowd_or_tiebreaker.png", c4)

    return selected


def build_bundle() -> dict[str, Any]:
    """Run the full CVAT bundle export, QC rendering, and upload pipeline."""
    details = json.loads(DETAILS_JSON.read_text(encoding="utf-8"))
    union_images: list[dict[str, Any]] = details["images"]

    yolo_data = json.loads(YOLO_PREDS_JSON.read_text(encoding="utf-8"))
    yolo_by_id = {int(x["image_id"]): x for x in yolo_data["images"]}

    sahi_data = json.loads(SAHI_PREDS_JSON.read_text(encoding="utf-8"))
    sahi_by_id = {int(x["image_id"]): x for x in sahi_data["images"]}

    gt_by_id: dict[int, list[dict[str, Any]]] = {}
    if PRIVATE_GT_JSON.exists():
        gt_data = json.loads(PRIVATE_GT_JSON.read_text(encoding="utf-8"))
        for ann in gt_data.get("annotations", []):
            if int(ann.get("category_id", -1)) == 1 and int(ann.get("iscrowd", 0)) == 0:
                gt_by_id.setdefault(int(ann["image_id"]), []).append(ann)

    images_info: list[dict[str, Any]] = []
    for item in union_images:
        img_path = POOL_IMAGES_DIR / item["file_name"]
        if not img_path.exists():
            raise FileNotFoundError(f"Missing pool image: {img_path}")
        images_info.append(
            {
                "id": int(item["image_id"]),
                "file_name": item["file_name"],
                "width": int(item["width"]),
                "height": int(item["height"]),
                "path": str(img_path),
            }
        )

    annotations_by_image = _build_annotations_map(
        union_images=union_images,
        yolo_by_id=yolo_by_id,
        sahi_by_id=sahi_by_id,
        gt_by_id=gt_by_id,
    )

    # 1. Generate CVAT 1.1 XML
    xml_path = build_cvat_xml(
        images_info=images_info,
        annotations_by_image=annotations_by_image,
        output_xml_path=OUT_XML,
        task_name=DEFAULT_TASK_NAME,
    )

    # 2. Generate cvat_review_frames.csv (53 frames, PENDING_BAO_REVIEW)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "frame_idx",
                "image_id",
                "sample_id",
                "file_name",
                "in_baseline",
                "in_proposed",
                "sahi_score",
                "missed_small_count",
                "verified",
                "human_review_status",
            ],
        )
        writer.writeheader()
        for frame_idx, item in enumerate(union_images):
            img_id = int(item["image_id"])
            sahi_score = float(sahi_by_id.get(img_id, {}).get("mining_score", 0.0))
            writer.writerow(
                {
                    "frame_idx": frame_idx,
                    "image_id": img_id,
                    "sample_id": item["sample_id"],
                    "file_name": item["file_name"],
                    "in_baseline": str(bool(item["in_baseline"])).lower(),
                    "in_proposed": str(bool(item["in_proposed"])).lower(),
                    "sahi_score": f"{sahi_score:.6f}",
                    "missed_small_count": int(item["missed_small_count"]),
                    "verified": str(bool(item["verified"])).lower(),
                    "human_review_status": "PENDING_BAO_REVIEW",
                }
            )

    # 3. Render full QC set (53 PNGs) to artifacts/qc_renders/
    qc_paths = render_qc_visualizations(
        images_info=images_info,
        annotations_by_image=annotations_by_image,
        out_dir=OUT_QC_DIR,
    )
    qc_by_idx = {idx: p for idx, p in enumerate(qc_paths)}
    idx_by_image_id = {int(item["image_id"]): idx for idx, item in enumerate(union_images)}

    # 4. Select 4 representative cases and copy their QC PNGs to evidence/screenshots/
    selected_cases = _select_representative_cases(union_images, sahi_by_id)
    OUT_SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    screenshot_records: list[dict[str, Any]] = []
    for target_name, case_item in selected_cases:
        img_id = int(case_item["image_id"])
        src_png = qc_by_idx[idx_by_image_id[img_id]]
        dst_png = OUT_SCREENSHOTS_DIR / target_name
        shutil.copy2(src_png, dst_png)
        screenshot_records.append(
            {
                "filename": target_name,
                "image_id": img_id,
                "sample_id": case_item["sample_id"],
                "file_name": case_item["file_name"],
                "sahi_score": case_item["sahi_score"],
                "missed_small_count": case_item["missed_small_count"],
                "yolo_person_count": case_item["yolo_person_count"],
                "verified": case_item["verified"],
            }
        )

    # 5. Attempt CVAT API upload (never persist token!)
    token = _load_cvat_token()
    upload_result = upload_to_cvat_api(
        task_name=DEFAULT_TASK_NAME,
        image_paths=[info["path"] for info in images_info],
        xml_path=xml_path,
        cvat_url=DEFAULT_CVAT_URL,
        token=token,
    )
    status_payload = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "14d",
            "owner": "A08",
            "created": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        },
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cvat_url": DEFAULT_CVAT_URL,
        "task_name": DEFAULT_TASK_NAME,
        "image_count": len(images_info),
        "xml_path": str(xml_path.relative_to(ROOT)).replace("\\", "/"),
        "token_source": str(ENV_LOCAL_PATH) if ENV_LOCAL_PATH.exists() else "CVAT_TOKEN_ENV",
        "token_present": bool(token),
        "upload_result": upload_result,
    }
    OUT_UPLOAD_STATUS.parent.mkdir(parents=True, exist_ok=True)
    OUT_UPLOAD_STATUS.write_text(json.dumps(status_payload, indent=2), encoding="utf-8")

    return {
        "xml_path": str(xml_path),
        "csv_path": str(OUT_CSV),
        "qc_count": len(qc_paths),
        "screenshots": screenshot_records,
        "upload_status": status_payload,
    }


def main() -> int:
    summary = build_bundle()
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

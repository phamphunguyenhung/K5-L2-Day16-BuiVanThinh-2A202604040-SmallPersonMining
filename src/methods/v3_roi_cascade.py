# @status: ACTIVE_SSOT
# @ttl: 30d
# @owner: R02+R04
# @created: 2026-11-30
# @expires: 2026-12-30
"""R02 ROI-Gated + Horizon-Band 224x224 Tiling Cascade Benchmark on DEV (V1 & Thinh V2)."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch
import torchvision.ops as ops
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.benchmarks.dev_gpu_benchmarks import compute_sha256, summarize_timings, warmup_gpu  # noqa: E402
from src.methods.tournament import (  # noqa: E402
    BASELINE_CONF_THRESH,
    MATCH_IOU_THRESH,
    PERSON_CATEGORY_ID,
    _evaluate_recovery_for_pool,
    _extract_image_detections,
    _rank_records,
    find_unmatched_aux_boxes,
)
from src.metrics.evaluator import DEFAULT_BUDGETS, evaluate_method  # noqa: E402
from src.mine import parse_image_id  # noqa: E402
from src.protocol.matching import SMALL_PERSON_MAX_HEIGHT, evaluate_image_matching  # noqa: E402

DEFAULT_WEIGHTS = Path(r"D:\07-Competitions-Hackathons\vinai20k\yolo26n-seg.pt")
THINH_DATASET_ROOT = Path(r"C:\Users\ppnh1\Downloads\DeA_data_coco200_dongnguoi")

TILE_SIZE = 224
MAX_TILES_PER_IMAGE = 3
MAX_CLUSTER_TILES = 2
LOWCONF_MIN = 0.05
LOWCONF_MAX = 0.30
AUX_CONF = 0.25
TILE_IMGSZ = 640
NMS_IOU = 0.50
IOA_SUPPRESS_THRESH = 0.50
PERSON_CLASS_ID = 0


def assert_dev_only_path(path: Path) -> None:
    """Hard anti-leakage guard forbidding POOL or private_gt access."""
    norm = str(path.resolve()).replace("\\", "/").lower()
    forbidden = ("public_pool", "private_gt", "labels_pool_locked", "instances_pool")
    if any(tok in norm for tok in forbidden):
        raise PermissionError(f"ANTI-LEAKAGE VIOLATION: Forbidden path {path}")


def load_dev_images(images_dir: Path) -> list[dict[str, Any]]:
    """Preload DEV images into memory to isolate GPU inference timing."""
    assert_dev_only_path(images_dir)
    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_paths:
        raise RuntimeError(f"No images found in {images_dir}")

    loaded: list[dict[str, Any]] = []
    for p in image_paths:
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f"Failed to read image: {p}")
        h, w = img.shape[:2]
        loaded.append(
            {
                "image_id": parse_image_id(p),
                "file_name": p.name,
                "width": w,
                "height": h,
                "img": img,
            }
        )
    return loaded


def load_coco_gt(ann_path: Path) -> tuple[dict[int, list[dict[str, Any]]], dict[int, str]]:
    """Load COCO DEV annotations grouped by image_id."""
    assert_dev_only_path(ann_path)
    with ann_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    gt_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    file_by_id: dict[int, str] = {}
    for im in coco.get("images", []):
        iid = int(im["id"])
        file_by_id[iid] = str(im["file_name"])
        gt_by_img.setdefault(iid, [])
    for ann in coco.get("annotations", []):
        gt_by_img[int(ann["image_id"])].append(ann)
    return dict(gt_by_img), file_by_id


def load_preds_by_image_id(art_path: Path) -> dict[int, list[dict[str, Any]]]:
    """Load normalized detections keyed by image_id from a benchmark artifact."""
    assert_dev_only_path(art_path)
    with art_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    out: dict[int, list[dict[str, Any]]] = {}
    for entry in payload.get("images", []):
        out[int(entry["image_id"])] = _extract_image_detections(entry)
    return out


def _bbox_xywh_to_xyxy(bbox: Sequence[float]) -> tuple[float, float, float, float]:
    x, y, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    return (x, y, x + w, y + h)


def _compute_iou_and_ioa(
    box_a: Sequence[float], box_b: Sequence[float]
) -> tuple[float, float]:
    """Return (IoU(a, b), IoA(a in b) = intersection / area(a))."""
    ax1, ay1, ax2, ay2 = (float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3]))
    bx1, by1, bx2, by2 = (float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3]))

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0, 0.0

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0, 0.0

    union = area_a + area_b - inter
    iou = inter / union if union > 0.0 else 0.0
    ioa_a_in_b = inter / area_a
    return iou, ioa_a_in_b


def _clamp_tile(cx: float, cy: float, width: int, height: int, tile_size: int = TILE_SIZE) -> tuple[int, int, int, int]:
    """Create a tile_size x tile_size crop clamped inside [0, width] x [0, height]."""
    tw = min(tile_size, width)
    th = min(tile_size, height)
    tx1 = int(round(max(0.0, min(float(width - tw), cx - tw * 0.5))))
    ty1 = int(round(max(0.0, min(float(height - th), cy - th * 0.5))))
    return (tx1, ty1, tx1 + tw, ty1 + th)


def _tile_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    iou, _ = _compute_iou_and_ioa(a, b)
    return iou


def select_roi_and_horizon_tiles(
    width: int,
    height: int,
    res640_preds: Sequence[Mapping[str, Any]],
    lowconf_preds: Sequence[Mapping[str, Any]],
    tile_size: int = TILE_SIZE,
    max_tiles: int = MAX_TILES_PER_IMAGE,
    max_cluster_tiles: int = MAX_CLUSTER_TILES,
) -> list[tuple[int, int, int, int]]:
    """Select up to 3 224x224 tiles: <=2 low-conf cluster tiles + 1-2 horizon-band tiles."""
    res640_xyxy = [
        _bbox_xywh_to_xyxy(d["bbox"])
        for d in res640_preds
        if float(d.get("conf", 0.0)) >= BASELINE_CONF_THRESH
    ]

    # Stage 1: Unresolved low-confidence person candidates (0.05 <= conf < 0.30)
    candidates: list[dict[str, Any]] = []
    for d in lowconf_preds:
        conf = float(d.get("conf", 0.0))
        if not (LOWCONF_MIN <= conf < LOWCONF_MAX):
            continue
        bx1, by1, bx2, by2 = _bbox_xywh_to_xyxy(d["bbox"])
        covered = False
        for rx in res640_xyxy:
            iou, ioa = _compute_iou_and_ioa((bx1, by1, bx2, by2), rx)
            if iou >= MATCH_IOU_THRESH or ioa >= IOA_SUPPRESS_THRESH:
                covered = True
                break
        if covered:
            continue
        cx = 0.5 * (bx1 + bx2)
        cy = 0.5 * (by1 + by2)
        h = float(d.get("height_px", d["bbox"][3]))
        # Prioritize small-person low-conf signals
        risk = conf * (1.5 if 0.0 < h < SMALL_PERSON_MAX_HEIGHT else 1.0)
        candidates.append({"cx": cx, "cy": cy, "risk": risk, "conf": conf})

    # Greedy spatial clustering (radius = tile_size * 0.5)
    cluster_radius_sq = (tile_size * 0.5) ** 2
    remaining = sorted(candidates, key=lambda c: -c["risk"])
    clusters: list[tuple[float, float, float]] = []

    while remaining:
        seed = remaining[0]
        members = []
        rest = []
        for item in remaining:
            dx = item["cx"] - seed["cx"]
            dy = item["cy"] - seed["cy"]
            if dx * dx + dy * dy <= cluster_radius_sq:
                members.append(item)
            else:
                rest.append(item)
        total_risk = sum(m["risk"] for m in members)
        w_cx = sum(m["cx"] * m["risk"] for m in members) / total_risk
        w_cy = sum(m["cy"] * m["risk"] for m in members) / total_risk
        clusters.append((total_risk, w_cx, w_cy))
        remaining = rest

    clusters.sort(key=lambda c: -c[0])
    selected_tiles: list[tuple[int, int, int, int]] = []
    for _, cx, cy in clusters:
        if len(selected_tiles) >= max_cluster_tiles:
            break
        tile = _clamp_tile(cx, cy, width, height, tile_size)
        if all(_tile_iou(tile, prev) < 0.35 for prev in selected_tiles):
            selected_tiles.append(tile)

    # Horizon / mid-band tiles (y in 0.35*H .. 0.65*H -> center y = 0.50*H)
    # 0-1 cluster tiles -> up to 2 horizon tiles; 2 cluster tiles -> 1 horizon tile.
    horizon_quota = 2 if len(selected_tiles) <= 1 else 1
    horizon_target_total = min(max_tiles, len(selected_tiles) + horizon_quota)

    horizon_anchors = [
        (0.50 * width, 0.50 * height),
        (0.30 * width, 0.45 * height),
        (0.70 * width, 0.55 * height),
        (0.20 * width, 0.50 * height),
        (0.80 * width, 0.50 * height),
    ]
    if len(selected_tiles) <= 1:
        horizon_anchors = [
            (0.33 * width, 0.50 * height),
            (0.67 * width, 0.50 * height),
            (0.50 * width, 0.45 * height),
            (0.20 * width, 0.55 * height),
            (0.80 * width, 0.55 * height),
        ]

    for hx, hy in horizon_anchors:
        if len(selected_tiles) >= horizon_target_total:
            break
        tile = _clamp_tile(hx, hy, width, height, tile_size)
        if all(_tile_iou(tile, prev) < 0.35 for prev in selected_tiles):
            selected_tiles.append(tile)

    return selected_tiles[:max_tiles]


def suppress_against_res640(
    tile_dets: Sequence[Mapping[str, Any]],
    res640_preds: Sequence[Mapping[str, Any]],
    iou_thresh: float = NMS_IOU,
    ioa_thresh: float = IOA_SUPPRESS_THRESH,
) -> list[dict[str, Any]]:
    """Suppress tile detections that overlap (IoU >= 0.50) or are contained (IoA >= 0.50) in res_640."""
    res640_xyxy = [
        _bbox_xywh_to_xyxy(d["bbox"])
        for d in res640_preds
        if float(d.get("conf", 0.0)) >= BASELINE_CONF_THRESH
    ]
    if not res640_xyxy:
        return [dict(d) for d in tile_dets]

    kept: list[dict[str, Any]] = []
    for det in tile_dets:
        bx = det["bbox_xyxy"]
        suppressed = False
        for rx in res640_xyxy:
            iou, ioa = _compute_iou_and_ioa(bx, rx)
            if iou >= iou_thresh or ioa >= ioa_thresh:
                suppressed = True
                break
        if not suppressed:
            kept.append(dict(det))
    return kept


def run_roi_cascade_on_dataset(
    *,
    dataset_name: str,
    model: YOLO,
    weights_path: Path,
    weights_sha256: str,
    images_dir: Path,
    ann_path: Path,
    res640_path: Path,
    lowconf_path: Path,
    out_json: Path,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Run R02 ROI-Gated + Horizon-Band 224x224 Cascade and evaluate all metrics."""
    images = load_dev_images(images_dir)
    gt_by_img, _ = load_coco_gt(ann_path)
    res640_by_id = load_preds_by_image_id(res640_path)
    lowconf_by_id = load_preds_by_image_id(lowconf_path)

    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    latencies_ms: list[float] = []
    results_per_image: list[dict[str, Any]] = []
    aux_preds_by_id: dict[int, list[dict[str, Any]]] = {}
    total_tiles = 0
    total_raw_dets = 0
    total_kept_dets = 0

    t_wall0 = time.perf_counter()

    for item in images:
        iid = item["image_id"]
        width = item["width"]
        height = item["height"]
        img = item["img"]
        res640_preds = res640_by_id.get(iid, [])
        lowconf_preds = lowconf_by_id.get(iid, [])

        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        tiles = select_roi_and_horizon_tiles(width, height, res640_preds, lowconf_preds)
        total_tiles += len(tiles)

        raw_boxes: list[list[float]] = []
        raw_scores: list[float] = []

        for tx1, ty1, tx2, ty2 in tiles:
            crop = img[ty1:ty2, tx1:tx2]
            preds = model.predict(
                source=crop,
                classes=[PERSON_CLASS_ID],
                conf=AUX_CONF,
                imgsz=TILE_IMGSZ,
                device=device,
                verbose=False,
            )
            res = preds[0]
            if res.boxes is None or len(res.boxes) == 0:
                continue
            xyxy_arr = res.boxes.xyxy.cpu().tolist()
            conf_arr = res.boxes.conf.cpu().tolist()
            for box, score in zip(xyxy_arr, conf_arr):
                gx1 = max(0.0, min(float(box[0]) + tx1, float(width)))
                gy1 = max(0.0, min(float(box[1]) + ty1, float(height)))
                gx2 = max(0.0, min(float(box[2]) + tx1, float(width)))
                gy2 = max(0.0, min(float(box[3]) + ty1, float(height)))
                if gx2 > gx1 and gy2 > gy1:
                    raw_boxes.append([gx1, gy1, gx2, gy2])
                    raw_scores.append(float(score))

        nms_dets: list[dict[str, Any]] = []
        if raw_boxes:
            boxes_t = torch.tensor(raw_boxes, dtype=torch.float32)
            scores_t = torch.tensor(raw_scores, dtype=torch.float32)
            keep_indices = ops.nms(boxes_t, scores_t, NMS_IOU).tolist()
            for idx in keep_indices:
                x1, y1, x2, y2 = raw_boxes[idx]
                w = x2 - x1
                h = y2 - y1
                nms_dets.append(
                    {
                        "bbox_xywh": [round(x1, 3), round(y1, 3), round(w, 3), round(h, 3)],
                        "bbox_xyxy": [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)],
                        "confidence": round(raw_scores[idx], 6),
                        "height_px": round(h, 3),
                    }
                )
            nms_dets.sort(key=lambda d: d["confidence"], reverse=True)

        total_raw_dets += len(nms_dets)
        merged_detections = suppress_against_res640(
            nms_dets, res640_preds, iou_thresh=NMS_IOU, ioa_thresh=IOA_SUPPRESS_THRESH
        )
        total_kept_dets += len(merged_detections)

        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        aux_preds_by_id[iid] = [
            {
                "bbox": [float(v) for v in d["bbox_xywh"]],
                "conf": float(d["confidence"]),
                "height_px": float(d["height_px"]),
            }
            for d in merged_detections
        ]

        results_per_image.append(
            {
                "image_id": iid,
                "file_name": item["file_name"],
                "width": width,
                "height": height,
                "latency_ms": round(dt_ms, 3),
                "num_tiles": len(tiles),
                "selected_tiles_xyxy": [list(t) for t in tiles],
                "sahi_detections": merged_detections,
            }
        )

    total_wall_s = time.perf_counter() - t_wall0
    peak_vram_bytes = torch.cuda.max_memory_allocated(device) if device.startswith("cuda") else 0
    timing_summary = summarize_timings(
        latencies_ms=latencies_ms,
        total_wall_s=total_wall_s,
        peak_vram_bytes=peak_vram_bytes,
        forward_passes=total_tiles,
        total_tiles=total_tiles,
    )

    # Protocol V2 Evaluation (matching + recovery + mining ranking)
    image_ids = [item["image_id"] for item in images]
    baseline_evals = {
        iid: evaluate_image_matching(
            gt_by_img[iid],
            res640_by_id.get(iid, []),
            conf_thresh=BASELINE_CONF_THRESH,
            iou_thresh=MATCH_IOU_THRESH,
            policy="greedy_conf",
            person_category_id=PERSON_CATEGORY_ID,
        )
        for iid in image_ids
    }
    tp_small = sum(ev.small_tp for ev in baseline_evals.values())
    fn_small = sum(ev.small_fn for ev in baseline_evals.values())

    rec_fn, rec_fp = _evaluate_recovery_for_pool(
        image_ids, baseline_evals, gt_by_img, res640_by_id, aux_preds_by_id
    )

    scores = {
        iid: float(
            sum(
                d["conf"]
                for d in find_unmatched_aux_boxes(
                    res640_by_id.get(iid, []), aux_preds_by_id[iid], small_only=True
                )
            )
        )
        for iid in image_ids
    }
    ranked = _rank_records(image_ids, scores, baseline_evals)
    method_eval = evaluate_method(
        "R02_ROI_Horizon_t224",
        ranked,
        budgets=DEFAULT_BUDGETS,
        tp_small=tp_small,
        fn_small=fn_small,
        recovered_fn_small=rec_fn,
        recovery_fp=rec_fp,
        latencies_ms=latencies_ms,
        total_s=timing_summary["total_time_s"],
        peak_vram_mb=timing_summary["peak_vram_mb"],
        forward_passes=total_tiles,
        tiles=total_tiles,
    )

    metrics_summary = {
        "dataset": dataset_name,
        "num_images": len(images),
        "p50_ms": round(float(method_eval["efficiency"]["p50_ms"]), 3),
        "p95_ms": round(float(method_eval["efficiency"]["p95_ms"]), 3),
        "total_s": round(float(method_eval["efficiency"]["total_s"]), 3),
        "total_tiles": int(total_tiles),
        "tiles_per_img": round(total_tiles / len(images), 3) if images else 0.0,
        "peak_vram_mb": timing_summary["peak_vram_mb"],
        "baseline_small_tp": tp_small,
        "baseline_small_fn": fn_small,
        "recovered_fn_small": rec_fn,
        "recovery_fp": rec_fp,
        "fn_recovery_rate": round(float(method_eval["object_detection_recovery"]["fn_recovery_rate"]), 4),
        "recovery_precision": round(float(method_eval["object_detection_recovery"]["recovery_precision"]), 4),
        "recovery_f1": round(float(method_eval["object_detection_recovery"]["recovery_f1"]), 4),
        "yield_at_10": round(float(method_eval["image_mining"]["yield_at_k"][10]), 4),
        "ap_ranking": round(float(method_eval["image_mining"]["ap_ranking"]), 4),
    }

    payload = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "14d",
            "owner": "R02+R04",
            "created": "2026-11-30",
            "expires": "2026-12-14",
        },
        "metadata": {
            "method": "R02_ROI_Horizon_t224",
            "dataset": dataset_name,
            "weights_path": str(weights_path),
            "weights_sha256": weights_sha256,
            "device": device,
            "tile_size": TILE_SIZE,
            "max_tiles_per_image": MAX_TILES_PER_IMAGE,
            "aux_conf": AUX_CONF,
            "tile_imgsz": TILE_IMGSZ,
            "nms_iou": NMS_IOU,
            "ioa_suppress_thresh": IOA_SUPPRESS_THRESH,
            "total_raw_nms_dets": total_raw_dets,
            "total_post_ioa_dets": total_kept_dets,
            **timing_summary,
        },
        "metrics": metrics_summary,
        "images": results_per_image,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return metrics_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run R02 ROI-Gated + Horizon-Band 224x224 Cascade on DEV")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

    weights_sha = compute_sha256(args.weights)
    model = YOLO(str(args.weights))

    # Warmup GPU on a single V1 DEV image
    v1_sample = load_dev_images(REPO_ROOT / "data" / "dev" / "images")[0]["img"]
    warmup_gpu(model, v1_sample, args.device, PERSON_CLASS_ID)

    v1_metrics = run_roi_cascade_on_dataset(
        dataset_name="V1_DEV_40",
        model=model,
        weights_path=args.weights,
        weights_sha256=weights_sha,
        images_dir=REPO_ROOT / "data" / "dev" / "images",
        ann_path=REPO_ROOT / "data" / "dev" / "annotations_dev.json",
        res640_path=REPO_ROOT / "artifacts" / "v2_dev_res_640.json",
        lowconf_path=REPO_ROOT / "artifacts" / "v2_dev_lowconf_005.json",
        out_json=REPO_ROOT / "artifacts" / "v3_roi_dev_v1.json",
        device=args.device,
    )

    thinh_metrics = run_roi_cascade_on_dataset(
        dataset_name="THINH_V2_DEV_50",
        model=model,
        weights_path=args.weights,
        weights_sha256=weights_sha,
        images_dir=THINH_DATASET_ROOT / "images" / "dev",
        ann_path=THINH_DATASET_ROOT / "labels_dev" / "instances_dev.json",
        res640_path=REPO_ROOT / "artifacts" / "thinh_v2_dev" / "v2_dev_res_640.json",
        lowconf_path=REPO_ROOT / "artifacts" / "thinh_v2_dev" / "v2_dev_lowconf_005.json",
        out_json=REPO_ROOT / "artifacts" / "v3_roi_dev_thinh.json",
        device=args.device,
    )

    print("=== R02 ROI-Gated + Horizon-Band 224x224 Results ===")
    print("V1_DEV_40:", json.dumps(v1_metrics, indent=2))
    print("THINH_V2_DEV_50:", json.dumps(thinh_metrics, indent=2))


if __name__ == "__main__":
    main()

# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A07
# @created: 2026-11-30
# @expires: never
"""POOL Mining & Protocol Freeze Script for Team T048 Day 16 Lab A — Thinh V2 Dataset.

CRITICAL ANTI-LEAKAGE RULE:
  This script MUST ONLY read images from:
    <dataset_root>/images/pool  (150 images)
  It NEVER reads labels_pool_LOCKED/instances_pool.json, labels_dev/, or any GT file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch
import torchvision.ops as ops
import ultralytics
from ultralytics import YOLO

# Ensure repository root and src/ are importable when executed as a script
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.methods.tournament import (  # noqa: E402
    _normalized_ranks,
    find_unmatched_aux_boxes,
    select_adaptive_tile,
)
from src.mine import generate_tiles, parse_image_id  # noqa: E402
from src.protocol.matching import SMALL_PERSON_MAX_HEIGHT  # noqa: E402

SUPPORTED_METHODS: tuple[str, ...] = (
    "M02_LowConf_Small",
    "M07_Cascade_B50",
    "M04_SAHI_t224",
    "M03_MultiRes_1280",
)

DEFAULT_DATASET_ROOT = Path(r"C:\Users\ppnh1\Downloads\DeA_data_coco200_dongnguoi")
DEFAULT_WEIGHTS_PATH = Path(r"D:\07-Competitions-Hackathons\vinai20k\yolo26n-seg.pt")
DEFAULT_OUT_DIR = REPO_ROOT / "artifacts"

FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "labels_pool_locked",
    "instances_pool",
    "private_gt",
    "annotations_pool",
    "labels_dev",
    "instances_dev",
)


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_pool_images_only(images_dir: Path) -> None:
    """Enforce strict anti-leakage: only <dataset_root>/images/pool is allowed."""
    resolved = str(images_dir.resolve()).replace("\\", "/").lower()
    for token in FORBIDDEN_PATH_TOKENS:
        if token in resolved:
            raise PermissionError(f"ANTI-LEAKAGE VIOLATION: Forbidden path {images_dir}")
    if not resolved.endswith("/images/pool"):
        raise PermissionError(
            f"ANTI-LEAKAGE VIOLATION: Expected directory ending with 'images/pool', got {images_dir}"
        )


def load_pool_images(images_dir: Path) -> list[dict[str, Any]]:
    """Load all POOL images from images/pool sorted by integer image_id ascending."""
    assert_pool_images_only(images_dir)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"POOL images directory not found: {images_dir}")

    image_paths = [
        p for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if not image_paths:
        raise RuntimeError(f"No images found in {images_dir}")

    items: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for p in image_paths:
        image_id = parse_image_id(p)
        if image_id in seen_ids:
            raise ValueError(f"Duplicate image_id={image_id} in {images_dir}")
        seen_ids.add(image_id)
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f"Failed to read image: {p}")
        h, w = img.shape[:2]
        items.append(
            {
                "image_id": image_id,
                "sample_id": p.stem,
                "file_name": p.name,
                "width": w,
                "height": h,
                "img": img,
            }
        )

    items.sort(key=lambda x: x["image_id"])
    return items


def warmup_gpu(model: YOLO, sample_img: np.ndarray, device: str, person_class_id: int) -> None:
    """Warm up CUDA kernels once before timing."""
    if device.startswith("cuda"):
        for imgsz in (640, 1280):
            _ = model.predict(
                source=sample_img,
                classes=[person_class_id],
                conf=0.30,
                imgsz=imgsz,
                device=device,
                verbose=False,
            )
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _extract_yolo_detections(
    res: Any,
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    """Extract normalized person detections sorted by confidence descending."""
    detections: list[dict[str, Any]] = []
    if res.boxes is not None and len(res.boxes) > 0:
        xyxy_arr = res.boxes.xyxy.cpu().tolist()
        conf_arr = res.boxes.conf.cpu().tolist()
        for box, score in zip(xyxy_arr, conf_arr):
            x1 = max(0.0, min(float(box[0]), float(width)))
            y1 = max(0.0, min(float(box[1]), float(height)))
            x2 = max(0.0, min(float(box[2]), float(width)))
            y2 = max(0.0, min(float(box[3]), float(height)))
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            if w <= 0.0 or h <= 0.0:
                continue
            detections.append(
                {
                    "bbox": [round(x1, 3), round(y1, 3), round(w, 3), round(h, 3)],
                    "bbox_xyxy": [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)],
                    "conf": round(float(score), 6),
                    "height_px": round(h, 3),
                }
            )
    detections.sort(key=lambda d: d["conf"], reverse=True)
    return detections


def run_full_image_pass(
    model: YOLO,
    images: Sequence[Mapping[str, Any]],
    *,
    device: str,
    imgsz: int,
    conf: float,
    iou_nms: float,
    person_class_id: int,
) -> tuple[dict[int, list[dict[str, Any]]], dict[int, float], dict[str, Any]]:
    """Run sequential full-image inference and return preds, per-image latency, and stats."""
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    preds_by_id: dict[int, list[dict[str, Any]]] = {}
    latency_by_id: dict[int, float] = {}
    latencies_ms: list[float] = []

    t_wall0 = time.perf_counter()
    for item in images:
        iid = int(item["image_id"])
        w = int(item["width"])
        h = int(item["height"])
        img = item["img"]

        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        preds = model.predict(
            source=img,
            classes=[person_class_id],
            conf=conf,
            iou=iou_nms,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )

        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        latency_by_id[iid] = round(dt_ms, 3)
        preds_by_id[iid] = _extract_yolo_detections(preds[0], w, h)

    total_wall_s = time.perf_counter() - t_wall0
    peak_vram_bytes = torch.cuda.max_memory_allocated(device) if device.startswith("cuda") else 0
    stats = summarize_timings(
        latencies_ms=latencies_ms,
        total_wall_s=total_wall_s,
        peak_vram_bytes=peak_vram_bytes,
        forward_passes=len(images),
        total_tiles=len(images),
    )
    return preds_by_id, latency_by_id, stats


def run_sahi_single_image(
    model: YOLO,
    item: Mapping[str, Any],
    *,
    tile_size: int,
    overlap_ratio: float,
    aux_conf: float,
    nms_iou: float,
    imgsz: int,
    device: str,
    person_class_id: int,
) -> tuple[list[dict[str, Any]], float, int]:
    """Run SAHI tiled inference on one image and merge with torchvision NMS."""
    w = int(item["width"])
    h = int(item["height"])
    img = item["img"]

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    tiles = generate_tiles(w, h, tile_size, overlap_ratio)
    raw_boxes: list[list[float]] = []
    raw_scores: list[float] = []

    for tx1, ty1, tx2, ty2 in tiles:
        crop = img[ty1:ty2, tx1:tx2]
        preds = model.predict(
            source=crop,
            classes=[person_class_id],
            conf=aux_conf,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )
        res = preds[0]
        if res.boxes is None or len(res.boxes) == 0:
            continue
        xyxy_arr = res.boxes.xyxy.cpu().tolist()
        conf_arr = res.boxes.conf.cpu().tolist()
        for box, score in zip(xyxy_arr, conf_arr):
            gx1 = max(0.0, min(float(box[0]) + tx1, float(w)))
            gy1 = max(0.0, min(float(box[1]) + ty1, float(h)))
            gx2 = max(0.0, min(float(box[2]) + tx1, float(w)))
            gy2 = max(0.0, min(float(box[3]) + ty1, float(h)))
            if gx2 > gx1 and gy2 > gy1:
                raw_boxes.append([gx1, gy1, gx2, gy2])
                raw_scores.append(float(score))

    merged: list[dict[str, Any]] = []
    if raw_boxes:
        boxes_t = torch.tensor(raw_boxes, dtype=torch.float32)
        scores_t = torch.tensor(raw_scores, dtype=torch.float32)
        keep = ops.nms(boxes_t, scores_t, nms_iou).tolist()
        for idx in keep:
            x1, y1, x2, y2 = raw_boxes[idx]
            bw = x2 - x1
            bh = y2 - y1
            merged.append(
                {
                    "bbox": [round(x1, 3), round(y1, 3), round(bw, 3), round(bh, 3)],
                    "bbox_xyxy": [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)],
                    "conf": round(raw_scores[idx], 6),
                    "height_px": round(bh, 3),
                }
            )
        merged.sort(key=lambda d: d["conf"], reverse=True)

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return merged, round(dt_ms, 3), len(tiles)


def summarize_timings(
    latencies_ms: Sequence[float],
    total_wall_s: float,
    peak_vram_bytes: int,
    forward_passes: int,
    total_tiles: int,
) -> dict[str, Any]:
    """Compute p50, p95, mean, min, max, total_s, peak_vram_mb, and forward passes."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    n = len(latencies_ms)
    return {
        "num_images": n,
        "p50_ms": round(float(np.percentile(arr, 50)), 3) if n > 0 else 0.0,
        "p95_ms": round(float(np.percentile(arr, 95)), 3) if n > 0 else 0.0,
        "mean_ms": round(float(np.mean(arr)), 3) if n > 0 else 0.0,
        "min_ms": round(float(np.min(arr)), 3) if n > 0 else 0.0,
        "max_ms": round(float(np.max(arr)), 3) if n > 0 else 0.0,
        "total_s": round(float(total_wall_s), 3),
        "throughput_img_s": round(n / total_wall_s, 3) if total_wall_s > 0 else 0.0,
        "peak_vram_mb": round(peak_vram_bytes / (1024 * 1024), 2),
        "forward_passes": int(forward_passes),
        "total_tiles": int(total_tiles),
        "mean_tiles_per_image": round(total_tiles / n, 2) if n > 0 else 0.0,
    }


def write_json(path: Path, payload: Any) -> None:
    """Write JSON file with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def run_pool_mining_and_freeze(
    *,
    method: str,
    dataset_root: Path,
    weights_path: Path,
    out_dir: Path,
    k: int = 30,
    seed: int = 16,
    device: str | None = None,
    imgsz: int = 640,
    conf: float = 0.30,
    iou_nms: float = 0.70,
    match_iou: float = 0.50,
    person_class_id: int = 0,
) -> dict[str, Any]:
    """Run YOLO + selected mining method on Thinh V2 POOL and freeze locked CSVs + hashes."""
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported method '{method}'. Choose from: {SUPPORTED_METHODS}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    resolved_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    pool_images_dir = dataset_root / "images" / "pool"
    images = load_pool_images(pool_images_dir)
    pool_ids = [int(im["image_id"]) for im in images]
    img_by_id = {int(im["image_id"]): im for im in images}

    if len(pool_ids) < k:
        raise ValueError(f"POOL has only {len(pool_ids)} images, cannot select K={k}")

    weights_sha256 = compute_sha256(weights_path)
    model = YOLO(str(weights_path))
    warmup_gpu(model, images[0]["img"], resolved_device, person_class_id)

    # Always run baseline YOLO26n-seg (imgsz=640, conf=0.30) on all 150 POOL images
    base_preds_by_id, base_lats_by_id, base_stats = run_full_image_pass(
        model,
        images,
        device=resolved_device,
        imgsz=imgsz,
        conf=conf,
        iou_nms=iou_nms,
        person_class_id=person_class_id,
    )

    aux_preds_by_id: dict[int, list[dict[str, Any]]] = {}
    scores_by_id: dict[int, float] = {}
    disagreement_count_by_id: dict[int, int] = {}
    method_stats: dict[str, Any] = {}

    if method == "M02_LowConf_Small":
        lowconf_preds, lowconf_lats, lowconf_stats = run_full_image_pass(
            model,
            images,
            device=resolved_device,
            imgsz=imgsz,
            conf=0.05,
            iou_nms=iou_nms,
            person_class_id=person_class_id,
        )
        for iid in pool_ids:
            low_band = [d for d in lowconf_preds[iid] if 0.05 <= d["conf"] < conf]
            aux_preds_by_id[iid] = low_band
            unm = find_unmatched_aux_boxes(
                base_preds_by_id[iid], low_band, small_only=True, iou_thresh=match_iou
            )
            disagreement_count_by_id[iid] = len(unm)
            scores_by_id[iid] = round(float(sum(d["conf"] for d in unm)), 6)
        method_stats = lowconf_stats

    elif method == "M03_MultiRes_1280":
        res1280_preds, res1280_lats, res1280_stats = run_full_image_pass(
            model,
            images,
            device=resolved_device,
            imgsz=1280,
            conf=conf,
            iou_nms=iou_nms,
            person_class_id=person_class_id,
        )
        for iid in pool_ids:
            aux_preds_by_id[iid] = res1280_preds[iid]
            unm = find_unmatched_aux_boxes(
                base_preds_by_id[iid], res1280_preds[iid], small_only=True, iou_thresh=match_iou
            )
            disagreement_count_by_id[iid] = len(unm)
            scores_by_id[iid] = round(float(sum(d["conf"] for d in unm)), 6)
        method_stats = res1280_stats

    elif method == "M04_SAHI_t224":
        if resolved_device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(resolved_device)
            torch.cuda.synchronize()
        lats_ms: list[float] = []
        total_tiles = 0
        t_wall0 = time.perf_counter()
        for item in images:
            iid = int(item["image_id"])
            sahi_dets, dt_ms, n_tiles = run_sahi_single_image(
                model,
                item,
                tile_size=224,
                overlap_ratio=0.20,
                aux_conf=0.25,
                nms_iou=0.50,
                imgsz=imgsz,
                device=resolved_device,
                person_class_id=person_class_id,
            )
            lats_ms.append(dt_ms)
            total_tiles += n_tiles
            aux_preds_by_id[iid] = sahi_dets
            unm = find_unmatched_aux_boxes(
                base_preds_by_id[iid], sahi_dets, small_only=True, iou_thresh=match_iou
            )
            disagreement_count_by_id[iid] = len(unm)
            scores_by_id[iid] = round(float(sum(d["conf"] for d in unm)), 6)
        total_wall_s = time.perf_counter() - t_wall0
        peak_vram_bytes = (
            torch.cuda.max_memory_allocated(resolved_device)
            if resolved_device.startswith("cuda")
            else 0
        )
        method_stats = summarize_timings(
            latencies_ms=lats_ms,
            total_wall_s=total_wall_s,
            peak_vram_bytes=peak_vram_bytes,
            forward_passes=total_tiles,
            total_tiles=total_tiles,
        )

    elif method == "M07_Cascade_B50":
        # Stage 1: lowconf_005 (1 forward pass per image)
        lowconf_preds, lowconf_lats, lowconf_stats = run_full_image_pass(
            model,
            images,
            device=resolved_device,
            imgsz=imgsz,
            conf=0.05,
            iou_nms=iou_nms,
            person_class_id=person_class_id,
        )
        m02_scores: dict[int, float] = {}
        m02_unm_counts: dict[int, int] = {}
        m02_aux_by_id: dict[int, list[dict[str, Any]]] = {}
        s05_by_id: dict[int, float] = {}

        for iid in pool_ids:
            low_band = [d for d in lowconf_preds[iid] if 0.05 <= d["conf"] < conf]
            m02_aux_by_id[iid] = low_band
            unm = find_unmatched_aux_boxes(
                base_preds_by_id[iid], low_band, small_only=True, iou_thresh=match_iou
            )
            m02_scores[iid] = float(sum(d["conf"] for d in unm))
            m02_unm_counts[iid] = len(unm)
            s05_by_id[iid] = float(len(base_preds_by_id[iid]))

        r_low_small = _normalized_ranks([m02_scores[iid] for iid in pool_ids])
        r_s05 = _normalized_ranks([s05_by_id[iid] for iid in pool_ids])
        stage1_risk = {
            iid: 0.5 * r_low_small[idx] + 0.5 * r_s05[idx]
            for idx, iid in enumerate(pool_ids)
        }

        zero_pred_ids = sorted([iid for iid in pool_ids if s05_by_id[iid] == 0.0])
        nonzero_pred_ids = sorted(
            [iid for iid in pool_ids if s05_by_id[iid] > 0.0],
            key=lambda iid: (-stage1_risk[iid], iid),
        )

        n_stage2 = max(1, int(round(len(pool_ids) * 0.50)))
        n_explore = (
            min(len(zero_pred_ids), max(1, int(round(0.20 * n_stage2))))
            if zero_pred_ids
            else 0
        )
        n_exploit = min(len(nonzero_pred_ids), n_stage2 - n_explore)
        if n_exploit + n_explore < n_stage2:
            n_explore = min(len(zero_pred_ids), n_stage2 - n_exploit)
        stage2_set = set(zero_pred_ids[:n_explore] + nonzero_pred_ids[:n_exploit])

        # Stage 2: Adaptive SAHI only on stage2_set
        if resolved_device.startswith("cuda"):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(resolved_device)
            torch.cuda.synchronize()

        cascade_lats: list[float] = []
        cascade_tiles = len(pool_ids)  # Stage 1 = 1 pass/image
        t_s2_wall0 = time.perf_counter()

        for iid in pool_ids:
            s1_lat = lowconf_lats[iid]
            if iid in stage2_set:
                item = img_by_id[iid]
                tile = select_adaptive_tile(int(item["width"]), int(item["height"]))
                sahi_dets, s2_lat, s2_tiles = run_sahi_single_image(
                    model,
                    item,
                    tile_size=tile,
                    overlap_ratio=0.20,
                    aux_conf=0.25,
                    nms_iou=0.50,
                    imgsz=imgsz,
                    device=resolved_device,
                    person_class_id=person_class_id,
                )
                cascade_lats.append(s1_lat + s2_lat)
                cascade_tiles += s2_tiles
                aux_preds_by_id[iid] = sahi_dets
                unm = find_unmatched_aux_boxes(
                    base_preds_by_id[iid], sahi_dets, small_only=True, iou_thresh=match_iou
                )
                disagreement_count_by_id[iid] = len(unm)
                adaptive_score = float(sum(d["conf"] for d in unm))
                scores_by_id[iid] = round(10.0 + adaptive_score + 0.01 * stage1_risk[iid], 6)
            else:
                cascade_lats.append(s1_lat)
                aux_preds_by_id[iid] = m02_aux_by_id[iid]
                disagreement_count_by_id[iid] = m02_unm_counts[iid]
                scores_by_id[iid] = round(float(stage1_risk[iid]), 6)

        s2_wall_s = time.perf_counter() - t_s2_wall0
        s2_peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(resolved_device) / (1024 * 1024), 2)
            if resolved_device.startswith("cuda")
            else 0.0
        )
        peak_vram_mb = max(float(lowconf_stats["peak_vram_mb"]), s2_peak_vram_mb)
        method_stats = summarize_timings(
            latencies_ms=cascade_lats,
            total_wall_s=float(lowconf_stats["total_s"]) + s2_wall_s,
            peak_vram_bytes=int(peak_vram_mb * 1024 * 1024),
            forward_passes=cascade_tiles,
            total_tiles=cascade_tiles,
        )
        method_stats["stage2_images"] = len(stage2_set)
        method_stats["exploration_images"] = n_explore

    # 1. Baseline: K=30, seed=16 random without replacement from sorted 150 POOL image_ids
    rng = random.Random(seed)
    baseline_ids = rng.sample(pool_ids, k)

    out_dir.mkdir(parents=True, exist_ok=True)
    baseline_csv = out_dir / "v2_thinh_baseline_locked.csv"
    with baseline_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "sample_id", "image_id", "seed"])
        for rank, iid in enumerate(baseline_ids, start=1):
            writer.writerow([rank, img_by_id[iid]["sample_id"], iid, seed])

    # 2. Proposed: K=30 Top-30 sorted by (-score, -yolo_person_count, image_id)
    candidates = [
        {
            "image_id": iid,
            "sample_id": img_by_id[iid]["sample_id"],
            "score": float(scores_by_id[iid]),
            "disagreement_count": int(disagreement_count_by_id[iid]),
            "yolo_person_count": len(base_preds_by_id[iid]),
        }
        for iid in pool_ids
    ]
    candidates.sort(key=lambda r: (-r["score"], -r["yolo_person_count"], r["image_id"]))
    proposed_rows = candidates[:k]
    proposed_ids = [r["image_id"] for r in proposed_rows]

    proposed_csv = out_dir / "v2_thinh_proposed_locked.csv"
    with proposed_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["rank", "sample_id", "image_id", "score", "disagreement_count", "yolo_person_count", "method"]
        )
        for rank, row in enumerate(proposed_rows, start=1):
            writer.writerow(
                [
                    rank,
                    row["sample_id"],
                    row["image_id"],
                    f"{row['score']:.6f}",
                    row["disagreement_count"],
                    row["yolo_person_count"],
                    method,
                ]
            )

    assert len(baseline_ids) == k and len(set(baseline_ids)) == k
    assert len(proposed_ids) == k and len(set(proposed_ids)) == k
    assert set(baseline_ids).issubset(set(pool_ids))
    assert set(proposed_ids).issubset(set(pool_ids))

    # 3. Write artifacts/v2_thinh_pool_preds.json
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    pool_preds_path = out_dir / "v2_thinh_pool_preds.json"
    pool_preds_payload = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "permanent",
            "owner": "A07",
            "created": today_str,
            "expires": "never",
        },
        "metadata": {
            "generated_at_utc": timestamp_utc,
            "dataset_root": str(dataset_root),
            "pool_images_dir": str(pool_images_dir),
            "pool_count": len(pool_ids),
            "weights_path": str(weights_path),
            "weights_sha256": weights_sha256,
            "ultralytics_version": ultralytics.__version__,
            "device": resolved_device,
            "imgsz": imgsz,
            "conf_threshold": conf,
            "iou_nms": iou_nms,
            "match_iou": match_iou,
            "method": method,
            "baseline_stats": base_stats,
            "method_stats": method_stats,
        },
        "images": [
            {
                "image_id": iid,
                "sample_id": img_by_id[iid]["sample_id"],
                "file_name": img_by_id[iid]["file_name"],
                "width": img_by_id[iid]["width"],
                "height": img_by_id[iid]["height"],
                "yolo_latency_ms": base_lats_by_id[iid],
                "yolo_person_count": len(base_preds_by_id[iid]),
                "yolo_detections": base_preds_by_id[iid],
                "aux_detections": aux_preds_by_id[iid],
                "disagreement_count": disagreement_count_by_id[iid],
                "score": scores_by_id[iid],
            }
            for iid in pool_ids
        ],
    }
    write_json(pool_preds_path, pool_preds_payload)

    # 4. Write artifacts/v2_thinh_frozen_protocol.json
    frozen_protocol_path = out_dir / "v2_thinh_frozen_protocol.json"
    frozen_protocol = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "permanent",
            "owner": "A07",
            "created": today_str,
            "expires": "never",
        },
        "frozen_at_utc": timestamp_utc,
        "team_id": "T048",
        "lab": "Day 16 Lab A — Thinh V2",
        "dataset": {
            "name": "DeA_data_coco200_dongnguoi",
            "pool_count": len(pool_ids),
            "k": k,
            "seed": seed,
        },
        "small_person_definition": {
            "category_id": 1,
            "category_name": "person",
            "iscrowd": 0,
            "height_px_gt": 0,
            "height_px_lt": SMALL_PERSON_MAX_HEIGHT,
        },
        "detector": {
            "weights": weights_path.name,
            "weights_sha256": weights_sha256,
            "imgsz": imgsz,
            "conf_threshold": conf,
            "iou_nms": iou_nms,
            "match_iou": match_iou,
        },
        "baseline": {
            "method": "random_without_replacement",
            "k": k,
            "seed": seed,
            "input_order": "sorted image_id ascending",
        },
        "proposed": {
            "method": method,
            "sort_key": "(-score, -yolo_person_count, image_id)",
            "k": k,
            "timing": method_stats,
        },
        "anti_leakage": {
            "pool_labels_accessed": False,
            "inputs_read": [str(pool_images_dir)],
        },
    }
    write_json(frozen_protocol_path, frozen_protocol)

    # 5. Write artifacts/v2_thinh_selection_hashes.json
    overlap_ids = sorted(set(baseline_ids) & set(proposed_ids))
    hashes_path = out_dir / "v2_thinh_selection_hashes.json"
    hashes_payload = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "permanent",
            "owner": "A07",
            "created": today_str,
            "expires": "never",
        },
        "timestamp_utc": timestamp_utc,
        "method": method,
        "hashes": {
            "artifacts/v2_thinh_baseline_locked.csv": compute_sha256(baseline_csv),
            "artifacts/v2_thinh_proposed_locked.csv": compute_sha256(proposed_csv),
            "artifacts/v2_thinh_pool_preds.json": compute_sha256(pool_preds_path),
            "artifacts/v2_thinh_frozen_protocol.json": compute_sha256(frozen_protocol_path),
        },
        "verification": {
            "pool_count": len(pool_ids),
            "k": k,
            "baseline_unique_count": len(set(baseline_ids)),
            "proposed_unique_count": len(set(proposed_ids)),
            "overlap_count": len(overlap_ids),
            "overlap_image_ids": overlap_ids,
        },
    }
    write_json(hashes_path, hashes_payload)

    print(
        f"[thinh_v2_pool] method={method} pool={len(pool_ids)} k={k} "
        f"p50={method_stats['p50_ms']}ms p95={method_stats['p95_ms']}ms "
        f"vram={method_stats['peak_vram_mb']}MB passes={method_stats['forward_passes']} "
        f"total_s={method_stats['total_s']}s overlap={len(overlap_ids)}"
    )
    return hashes_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Thinh V2 POOL mining & freeze locked selection CSVs (anti-leakage enforced)."
    )
    parser.add_argument(
        "--method",
        type=str,
        default="M02_LowConf_Small",
        choices=list(SUPPORTED_METHODS),
        help="Winning DEV tournament method to run on POOL (default: M02_LowConf_Small).",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Root directory of Thinh V2 dataset (reads ONLY images/pool).",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS_PATH,
        help="Path to yolo26n-seg.pt weights.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory for locked CSVs, preds JSON, protocol, and hashes.",
    )
    parser.add_argument("--k", type=int, default=30, help="Selection budget K (default: 30).")
    parser.add_argument("--seed", type=int, default=16, help="Random seed for baseline (default: 16).")
    parser.add_argument("--device", type=str, default=None, help="Torch device (e.g. cuda:0 or cpu).")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO base image size (default: 640).")
    parser.add_argument("--conf", type=float, default=0.30, help="YOLO base conf threshold (default: 0.30).")
    parser.add_argument("--iou-nms", type=float, default=0.70, help="YOLO NMS IoU (default: 0.70).")
    parser.add_argument("--match-iou", type=float, default=0.50, help="Disagreement match IoU (default: 0.50).")
    parser.add_argument("--person-class-id", type=int, default=0, help="YOLO person class id (default: 0).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pool_mining_and_freeze(
        method=args.method,
        dataset_root=args.dataset_root,
        weights_path=args.weights,
        out_dir=args.out_dir,
        k=args.k,
        seed=args.seed,
        device=args.device,
        imgsz=args.imgsz,
        conf=args.conf,
        iou_nms=args.iou_nms,
        match_iou=args.match_iou,
        person_class_id=args.person_class_id,
    )


if __name__ == "__main__":
    main()

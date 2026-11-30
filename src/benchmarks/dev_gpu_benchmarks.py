# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A05-A08
# @created: 2026-11-30
# @expires: never
"""Sequential GPU Resolution & SAHI Parameter Benchmark on data/dev/images/ (Protocol V2)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torchvision.ops as ops
import ultralytics
import yaml
from ultralytics import YOLO

# Ensure src/ is importable when running as `python src/benchmarks/dev_gpu_benchmarks.py`
SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mine import generate_tiles, match_disagreements, parse_image_id  # noqa: E402


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML experiment configuration."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def assert_dev_only(images_dir: Path) -> None:
    """Enforce strict anti-leakage: only data/dev/images is allowed."""
    resolved = str(images_dir.resolve()).replace("\\", "/").lower()
    if "public_pool" in resolved or "private_gt" in resolved:
        raise PermissionError(f"ANTI-LEAKAGE VIOLATION: Forbidden directory {images_dir}")
    if not resolved.endswith("data/dev/images"):
        raise PermissionError(f"ANTI-LEAKAGE VIOLATION: Expected data/dev/images, got {images_dir}")


def preload_dev_images(images_dir: Path) -> list[dict[str, Any]]:
    """Preload all 40 dev images into memory to isolate GPU inference timing."""
    assert_dev_only(images_dir)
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


def summarize_timings(
    latencies_ms: list[float],
    total_wall_s: float,
    peak_vram_bytes: int,
    forward_passes: int,
    total_tiles: int,
) -> dict[str, Any]:
    """Compute p50, p95, mean, throughput, VRAM, and forward-pass statistics."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    num_images = len(latencies_ms)
    return {
        "num_images": num_images,
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "total_time_s": round(total_wall_s, 3),
        "throughput_img_s": round(num_images / total_wall_s, 3) if total_wall_s > 0 else 0.0,
        "peak_vram_mb": round(peak_vram_bytes / (1024 * 1024), 2),
        "forward_passes": int(forward_passes),
        "total_tiles": int(total_tiles),
        "mean_tiles_per_image": round(total_tiles / num_images, 2) if num_images > 0 else 0.0,
    }


def warmup_gpu(model: YOLO, sample_img: np.ndarray, device: str, person_class_id: int) -> None:
    """Warm up CUDA kernels once before benchmarking."""
    if device.startswith("cuda"):
        for imgsz in (640, 960, 1280):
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


def run_full_image_benchmark(
    model: YOLO,
    images: list[dict[str, Any]],
    out_json: Path,
    weights_path: Path,
    weights_sha256: str,
    device: str,
    imgsz: int,
    conf: float,
    iou_nms: float,
    person_class_id: int,
    min_h: float,
    max_h: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run sequential full-image inference and record per-image latency & peak VRAM."""
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    latencies_ms: list[float] = []
    results_per_image: list[dict[str, Any]] = []
    total_detections = 0
    total_small = 0
    t_wall0 = time.perf_counter()

    for item in images:
        width = item["width"]
        height = item["height"]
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

        res = preds[0]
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
                detections.append(
                    {
                        "bbox_xywh": [round(x1, 3), round(y1, 3), round(w, 3), round(h, 3)],
                        "bbox_xyxy": [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)],
                        "confidence": round(float(score), 6),
                        "height_px": round(h, 3),
                    }
                )

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        small_count = sum(1 for d in detections if min_h < d["height_px"] < max_h)
        total_detections += len(detections)
        total_small += small_count

        results_per_image.append(
            {
                "image_id": item["image_id"],
                "file_name": item["file_name"],
                "width": width,
                "height": height,
                "latency_ms": round(dt_ms, 3),
                "detections": detections,
            }
        )

    total_wall_s = time.perf_counter() - t_wall0
    peak_vram_bytes = torch.cuda.max_memory_allocated(device) if device.startswith("cuda") else 0
    timing_summary = summarize_timings(
        latencies_ms=latencies_ms,
        total_wall_s=total_wall_s,
        peak_vram_bytes=peak_vram_bytes,
        forward_passes=len(images),
        total_tiles=len(images),
    )
    timing_summary.update(
        {
            "config_name": out_json.stem,
            "mode": "full_image",
            "imgsz": imgsz,
            "conf": conf,
            "iou_nms": iou_nms,
            "total_detections": total_detections,
            "total_small_detections": total_small,
        }
    )

    payload: dict[str, Any] = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "14d",
            "owner": "A05-A08",
            "created": "2026-11-30",
            "expires": "2026-12-14",
        },
        "metadata": {
            "weights_path": str(weights_path),
            "weights_sha256": weights_sha256,
            "ultralytics_version": ultralytics.__version__,
            "device": device,
            "imgsz": imgsz,
            "conf_threshold": conf,
            "iou_nms": iou_nms,
            "classes": [person_class_id],
            "num_images": len(results_per_image),
            "total_detections": total_detections,
            "total_small_detections": total_small,
            **timing_summary,
        },
        "images": results_per_image,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        f"[full] {out_json.name}: p50={timing_summary['p50_ms']}ms "
        f"p95={timing_summary['p95_ms']}ms vram={timing_summary['peak_vram_mb']}MB "
        f"dets={total_detections} small={total_small} passes={len(images)}"
    )
    return payload, timing_summary


def run_sahi_benchmark(
    model: YOLO,
    images: list[dict[str, Any]],
    yolo_by_id: dict[int, list[dict[str, Any]]],
    out_json: Path,
    weights_path: Path,
    weights_sha256: str,
    device: str,
    imgsz: int,
    tile_size: int,
    overlap_ratio: float,
    aux_conf: float,
    nms_iou: float,
    match_iou: float,
    person_class_id: int,
    min_h: float,
    max_h: float,
    stage: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run sequential SAHI sliced inference and record per-image latency, VRAM, and tile counts."""
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    latencies_ms: list[float] = []
    results_per_image: list[dict[str, Any]] = []
    total_sahi = 0
    total_sahi_small = 0
    total_disagreements = 0
    images_with_disagreement = 0
    total_mining_score = 0.0
    total_tiles = 0

    t_wall0 = time.perf_counter()

    for item in images:
        image_id = item["image_id"]
        width = item["width"]
        height = item["height"]
        img = item["img"]

        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        tiles = generate_tiles(width, height, tile_size, overlap_ratio)
        total_tiles += len(tiles)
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
                gx1 = max(0.0, min(float(box[0]) + tx1, float(width)))
                gy1 = max(0.0, min(float(box[1]) + ty1, float(height)))
                gx2 = max(0.0, min(float(box[2]) + tx1, float(width)))
                gy2 = max(0.0, min(float(box[3]) + ty1, float(height)))
                if gx2 > gx1 and gy2 > gy1:
                    raw_boxes.append([gx1, gy1, gx2, gy2])
                    raw_scores.append(float(score))

        merged_detections: list[dict[str, Any]] = []
        if raw_boxes:
            boxes_t = torch.tensor(raw_boxes, dtype=torch.float32)
            scores_t = torch.tensor(raw_scores, dtype=torch.float32)
            keep_indices = ops.nms(boxes_t, scores_t, nms_iou).tolist()
            for idx in keep_indices:
                x1, y1, x2, y2 = raw_boxes[idx]
                w = x2 - x1
                h = y2 - y1
                merged_detections.append(
                    {
                        "bbox_xywh": [round(x1, 3), round(y1, 3), round(w, 3), round(h, 3)],
                        "bbox_xyxy": [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)],
                        "confidence": round(raw_scores[idx], 6),
                        "height_px": round(h, 3),
                    }
                )
            merged_detections.sort(key=lambda d: d["confidence"], reverse=True)

        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        small_sahi = [d for d in merged_detections if min_h < d["height_px"] < max_h]
        yolo_preds = yolo_by_id.get(image_id, [])
        disagreements = match_disagreements(small_sahi, yolo_preds, match_iou)
        mining_score = round(sum(d["confidence"] for d in disagreements), 6)

        total_sahi += len(merged_detections)
        total_sahi_small += len(small_sahi)
        total_disagreements += len(disagreements)
        if disagreements:
            images_with_disagreement += 1
        total_mining_score += mining_score

        results_per_image.append(
            {
                "image_id": image_id,
                "file_name": item["file_name"],
                "width": width,
                "height": height,
                "latency_ms": round(dt_ms, 3),
                "num_tiles": len(tiles),
                "sahi_total_count": len(merged_detections),
                "sahi_small_count": len(small_sahi),
                "yolo_person_count": len(yolo_preds),
                "disagreement_count": len(disagreements),
                "mining_score": mining_score,
                "disagreement_candidates": disagreements,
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
    timing_summary.update(
        {
            "config_name": out_json.stem,
            "stage": stage,
            "mode": "sahi",
            "imgsz": imgsz,
            "tile_size": tile_size,
            "overlap_ratio": overlap_ratio,
            "aux_conf": aux_conf,
            "nms_iou": nms_iou,
            "match_iou": match_iou,
            "total_sahi_detections": total_sahi,
            "total_sahi_small_detections": total_sahi_small,
            "total_disagreement_candidates": total_disagreements,
            "images_with_disagreement": images_with_disagreement,
            "total_mining_score": round(total_mining_score, 6),
        }
    )

    payload: dict[str, Any] = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "14d",
            "owner": "A05-A08",
            "created": "2026-11-30",
            "expires": "2026-12-14",
        },
        "metadata": {
            "weights_path": str(weights_path),
            "weights_sha256": weights_sha256,
            "ultralytics_version": ultralytics.__version__,
            "device": device,
            "imgsz": imgsz,
            "tile_size": tile_size,
            "overlap_ratio": overlap_ratio,
            "aux_conf": aux_conf,
            "nms_iou": nms_iou,
            "match_iou": match_iou,
            "small_min_height_px": min_h,
            "small_max_height_px": max_h,
            **timing_summary,
        },
        "images": results_per_image,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        f"[sahi:{stage}] {out_json.name}: p50={timing_summary['p50_ms']}ms "
        f"p95={timing_summary['p95_ms']}ms vram={timing_summary['peak_vram_mb']}MB "
        f"tiles={total_tiles} small={total_sahi_small} disag={total_disagreements}"
    )
    return payload, timing_summary


def sahi_tag(tile_size: int, overlap: float, aux_conf: float) -> str:
    """Format canonical SAHI artifact stem."""
    return f"v2_dev_sahi_t{tile_size}_o{int(round(overlap * 100)):02d}_c{int(round(aux_conf * 100)):02d}"


def run_all_benchmarks(
    images_dir: Path,
    artifacts_dir: Path,
    config_path: Path,
) -> dict[str, Any]:
    """Run all Protocol V2 GPU benchmarks sequentially in one process."""
    cfg = load_config(config_path)
    det_cfg = cfg["detector"]
    sahi_cfg = cfg["sahi"]
    small_cfg = cfg["small_person"]

    weights_path = Path(det_cfg["weights_path"])
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    weights_sha256 = compute_sha256(weights_path)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU"
    person_class_id = int(det_cfg.get("person_class_id", 0))
    min_h = float(small_cfg["min_height_px"])
    max_h = float(small_cfg["max_height_px"])
    match_iou = float(sahi_cfg["match_iou"])
    nms_iou = 0.50
    base_imgsz = int(det_cfg["imgsz"])

    images = preload_dev_images(images_dir)
    print(f"[bench] Loaded {len(images)} dev images. GPU={gpu_name} ({device}) weights={weights_path.name}")

    model = YOLO(str(weights_path))
    warmup_gpu(model, images[0]["img"], device, person_class_id)

    all_timings: list[dict[str, Any]] = []
    sahi_cache: dict[tuple[int, float, float], dict[str, Any]] = {}

    # 1. Resolution Benchmark: 640, 960, 1280 at conf=0.30
    res_640_payload: dict[str, Any] | None = None
    for imgsz in (640, 960, 1280):
        out_json = artifacts_dir / f"v2_dev_res_{imgsz}.json"
        payload, summary = run_full_image_benchmark(
            model=model,
            images=images,
            out_json=out_json,
            weights_path=weights_path,
            weights_sha256=weights_sha256,
            device=device,
            imgsz=imgsz,
            conf=0.30,
            iou_nms=0.70,
            person_class_id=person_class_id,
            min_h=min_h,
            max_h=max_h,
        )
        all_timings.append(summary)
        if imgsz == 640:
            res_640_payload = payload

    assert res_640_payload is not None
    yolo_by_id: dict[int, list[dict[str, Any]]] = {
        int(item["image_id"]): item["detections"] for item in res_640_payload["images"]
    }

    # 2. Low-Confidence Inference: imgsz=640, conf=0.05
    _, lowconf_summary = run_full_image_benchmark(
        model=model,
        images=images,
        out_json=artifacts_dir / "v2_dev_lowconf_005.json",
        weights_path=weights_path,
        weights_sha256=weights_sha256,
        device=device,
        imgsz=640,
        conf=0.05,
        iou_nms=0.70,
        person_class_id=person_class_id,
        min_h=min_h,
        max_h=max_h,
    )
    all_timings.append(lowconf_summary)

    # 3. SAHI Stage A: Tile size in [160, 224, 256, 320, 480] at overlap=0.20, aux_conf=0.25
    stage_a_tiles = [160, 224, 256, 320, 480]
    stage_a_summaries: list[dict[str, Any]] = []
    for t_size in stage_a_tiles:
        tag = sahi_tag(t_size, 0.20, 0.25)
        _, summary = run_sahi_benchmark(
            model=model,
            images=images,
            yolo_by_id=yolo_by_id,
            out_json=artifacts_dir / f"{tag}.json",
            weights_path=weights_path,
            weights_sha256=weights_sha256,
            device=device,
            imgsz=base_imgsz,
            tile_size=t_size,
            overlap_ratio=0.20,
            aux_conf=0.25,
            nms_iou=nms_iou,
            match_iou=match_iou,
            person_class_id=person_class_id,
            min_h=min_h,
            max_h=max_h,
            stage="stage_a_tile",
        )
        sahi_cache[(t_size, 0.20, 0.25)] = summary
        stage_a_summaries.append(summary)
        all_timings.append(summary)

    # Select top-2 promising tiles from Stage A by disagreement_candidates, then small detections, then lower latency
    ranked_a = sorted(
        stage_a_summaries,
        key=lambda s: (
            s["total_disagreement_candidates"],
            s["total_sahi_small_detections"],
            -s["p50_ms"],
        ),
        reverse=True,
    )
    top2_tiles = [int(ranked_a[0]["tile_size"]), int(ranked_a[1]["tile_size"])]
    print(f"[bench] Stage A top-2 tiles: {top2_tiles}")

    # 4. SAHI Stage B: Overlap in [0.15, 0.20, 0.30] on top-2 tiles at aux_conf=0.25
    stage_b_summaries: list[dict[str, Any]] = []
    for t_size in top2_tiles:
        for ov in (0.15, 0.20, 0.30):
            key = (t_size, ov, 0.25)
            if key in sahi_cache:
                stage_b_summaries.append(sahi_cache[key])
                continue
            tag = sahi_tag(t_size, ov, 0.25)
            _, summary = run_sahi_benchmark(
                model=model,
                images=images,
                yolo_by_id=yolo_by_id,
                out_json=artifacts_dir / f"{tag}.json",
                weights_path=weights_path,
                weights_sha256=weights_sha256,
                device=device,
                imgsz=base_imgsz,
                tile_size=t_size,
                overlap_ratio=ov,
                aux_conf=0.25,
                nms_iou=nms_iou,
                match_iou=match_iou,
                person_class_id=person_class_id,
                min_h=min_h,
                max_h=max_h,
                stage="stage_b_overlap",
            )
            sahi_cache[key] = summary
            stage_b_summaries.append(summary)
            all_timings.append(summary)

    ranked_b = sorted(
        stage_b_summaries,
        key=lambda s: (
            s["total_disagreement_candidates"],
            s["total_sahi_small_detections"],
            -s["p50_ms"],
        ),
        reverse=True,
    )
    best_tile = int(ranked_b[0]["tile_size"])
    best_overlap = float(ranked_b[0]["overlap_ratio"])
    print(f"[bench] Stage B best config: tile={best_tile}, overlap={best_overlap}")

    # 5. SAHI Stage C: aux_conf in [0.15, 0.25, 0.30] on best (tile, overlap)
    stage_c_summaries: list[dict[str, Any]] = []
    for conf_val in (0.15, 0.25, 0.30):
        key = (best_tile, best_overlap, conf_val)
        if key in sahi_cache:
            stage_c_summaries.append(sahi_cache[key])
            continue
        tag = sahi_tag(best_tile, best_overlap, conf_val)
        _, summary = run_sahi_benchmark(
            model=model,
            images=images,
            yolo_by_id=yolo_by_id,
            out_json=artifacts_dir / f"{tag}.json",
            weights_path=weights_path,
            weights_sha256=weights_sha256,
            device=device,
            imgsz=base_imgsz,
            tile_size=best_tile,
            overlap_ratio=best_overlap,
            aux_conf=conf_val,
            nms_iou=nms_iou,
            match_iou=match_iou,
            person_class_id=person_class_id,
            min_h=min_h,
            max_h=max_h,
            stage="stage_c_conf",
        )
        sahi_cache[key] = summary
        stage_c_summaries.append(summary)
        all_timings.append(summary)

    consolidated = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "14d",
            "owner": "A05-A08",
            "created": "2026-11-30",
            "expires": "2026-12-14",
        },
        "environment": {
            "gpu_name": gpu_name,
            "device": device,
            "torch_version": torch.__version__,
            "ultralytics_version": ultralytics.__version__,
            "weights_path": str(weights_path),
            "weights_sha256": weights_sha256,
            "images_dir": str(images_dir),
            "num_images": len(images),
        },
        "stage_selections": {
            "stage_a_top2_tiles": top2_tiles,
            "stage_b_best_tile": best_tile,
            "stage_b_best_overlap": best_overlap,
        },
        "benchmarks": all_timings,
    }

    timings_path = artifacts_dir / "v2_dev_benchmark_timings.json"
    with timings_path.open("w", encoding="utf-8") as f:
        json.dump(consolidated, f, indent=2)
    print(f"[bench] Consolidated timings saved -> {timings_path}")
    return consolidated


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Protocol V2 sequential GPU benchmarks on data/dev/images.")
    parser.add_argument("--images-dir", type=Path, default=Path("data/dev/images"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.yaml"))
    args = parser.parse_args()

    run_all_benchmarks(
        images_dir=args.images_dir,
        artifacts_dir=args.artifacts_dir,
        config_path=args.config,
    )


if __name__ == "__main__":
    main()

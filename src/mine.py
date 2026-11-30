# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A04-A05
# @created: 2026-11-30
# @expires: never
"""Deterministic SAHI-style sliced inference and disagreement mining for Day 16 Lab A."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import cv2
import torch
import torchvision.ops as ops
import ultralytics
import yaml
from ultralytics import YOLO


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_image_id(image_path: Path) -> int:
    """Parse integer COCO image_id from filename stem like 000000000285.jpg."""
    return int(image_path.stem)


def load_config(config_path: Path) -> dict[str, Any]:
    """Load YAML experiment configuration."""
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_axis_starts(length: int, tile_size: int, overlap_ratio: float) -> list[int]:
    """Compute deterministic tile start offsets covering [0, length) including edge tile."""
    if length <= tile_size:
        return [0]
    step = max(1, int(round(tile_size * (1.0 - overlap_ratio))))
    starts: list[int] = []
    pos = 0
    while pos + tile_size < length:
        starts.append(pos)
        pos += step
    last_start = max(0, length - tile_size)
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    return starts


def generate_tiles(width: int, height: int, tile_size: int, overlap_ratio: float) -> list[tuple[int, int, int, int]]:
    """Generate (x1, y1, x2, y2) tiles covering the entire image."""
    xs = compute_axis_starts(width, tile_size, overlap_ratio)
    ys = compute_axis_starts(height, tile_size, overlap_ratio)
    tiles: list[tuple[int, int, int, int]] = []
    for y1 in ys:
        y2 = min(height, y1 + tile_size)
        for x1 in xs:
            x2 = min(width, x1 + tile_size)
            tiles.append((x1, y1, x2, y2))
    return tiles


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def compute_ioa(small_box: list[float], big_box: list[float]) -> float:
    """Compute Intersection over Auxiliary-Box Area (IoA) for two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = small_box
    bx1, by1, bx2, by2 = big_box
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_small = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    return inter / area_small if area_small > 0.0 else 0.0


def match_disagreements(
    sahi_small_preds: list[dict[str, Any]],
    yolo_preds: list[dict[str, Any]],
    match_iou: float,
    containment_ioa: float = 0.50,
) -> list[dict[str, Any]]:
    """Return SAHI small-person preds unmatched by any full-image YOLO person pred.

    Suppresses tile-boundary fragments contained inside already-detected YOLO boxes
    when IoA >= containment_ioa, while preserving 1-to-1 IoU matching for distinct boxes.
    """
    sorted_sahi = sorted(sahi_small_preds, key=lambda d: d["confidence"], reverse=True)
    matched_yolo: set[int] = set()
    unmatched: list[dict[str, Any]] = []

    for pred in sorted_sahi:
        # Suppress SAHI tile-chopped fragments contained inside any full-image YOLO person
        if any(
            compute_ioa(pred["bbox_xyxy"], y_pred["bbox_xyxy"]) >= containment_ioa
            for y_pred in yolo_preds
        ):
            continue
        best_iou = 0.0
        best_idx = -1
        for idx, y_pred in enumerate(yolo_preds):
            if idx in matched_yolo:
                continue
            iou = compute_iou(pred["bbox_xyxy"], y_pred["bbox_xyxy"])
            if iou > best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx != -1 and best_iou >= match_iou:
            matched_yolo.add(best_idx)
        else:
            unmatched.append(pred)

    return unmatched


def run_mining(
    images_dir: Path,
    yolo_preds_path: Path,
    out_json: Path,
    config_path: Path,
    tile_size: int,
    aux_conf: float | None = None,
    overlap_ratio: float | None = None,
    match_iou: float | None = None,
    nms_iou: float = 0.50,
    imgsz_override: int | None = None,
) -> dict[str, Any]:
    """Run SAHI sliced inference and mine small-person disagreements vs full-image YOLO."""
    cfg = load_config(config_path)
    det_cfg = cfg["detector"]
    sahi_cfg = cfg["sahi"]
    small_cfg = cfg["small_person"]

    weights_path = Path(det_cfg["weights_path"])
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    weights_sha256 = compute_sha256(weights_path)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    imgsz = int(imgsz_override if imgsz_override is not None else det_cfg["imgsz"])
    person_class_id = int(det_cfg.get("person_class_id", 0))

    aux_conf_val = float(aux_conf if aux_conf is not None else sahi_cfg["aux_conf"])
    overlap_val = float(overlap_ratio if overlap_ratio is not None else sahi_cfg["overlap_ratio"])
    match_iou_val = float(match_iou if match_iou is not None else sahi_cfg["match_iou"])
    min_h = float(small_cfg["min_height_px"])
    max_h = float(small_cfg["max_height_px"])

    with yolo_preds_path.open("r", encoding="utf-8") as f:
        yolo_payload = json.load(f)
    yolo_by_id: dict[int, list[dict[str, Any]]] = {
        int(item["image_id"]): item["detections"] for item in yolo_payload["images"]
    }

    print(
        f"[mine] tile_size={tile_size} overlap={overlap_val} aux_conf={aux_conf_val} "
        f"nms_iou={nms_iou} match_iou={match_iou_val} imgsz={imgsz} device={device} "
        f"weights_sha256={weights_sha256}"
    )

    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_paths:
        raise RuntimeError(f"No images found in {images_dir}")

    model = YOLO(str(weights_path))
    t0 = time.perf_counter()

    results_per_image: list[dict[str, Any]] = []
    total_sahi = 0
    total_sahi_small = 0
    total_yolo = 0
    total_disagreements = 0
    images_with_disagreement = 0
    total_mining_score = 0.0

    for img_path in image_paths:
        image_id = parse_image_id(img_path)
        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        height, width = img.shape[:2]

        tiles = generate_tiles(width, height, tile_size, overlap_val)
        raw_boxes: list[list[float]] = []
        raw_scores: list[float] = []

        for tx1, ty1, tx2, ty2 in tiles:
            crop = img[ty1:ty2, tx1:tx2]
            preds = model.predict(
                source=crop,
                classes=[person_class_id],
                conf=aux_conf_val,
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

        small_sahi = [d for d in merged_detections if min_h < d["height_px"] < max_h]
        yolo_preds = yolo_by_id.get(image_id, [])
        disagreements = match_disagreements(small_sahi, yolo_preds, match_iou_val)
        mining_score = round(sum(d["confidence"] for d in disagreements), 6)

        total_sahi += len(merged_detections)
        total_sahi_small += len(small_sahi)
        total_yolo += len(yolo_preds)
        total_disagreements += len(disagreements)
        if len(disagreements) > 0:
            images_with_disagreement += 1
        total_mining_score += mining_score

        results_per_image.append(
            {
                "image_id": image_id,
                "file_name": img_path.name,
                "width": width,
                "height": height,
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

    runtime_sec = round(time.perf_counter() - t0, 3)

    payload: dict[str, Any] = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "14d",
            "owner": "A04-A05",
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
            "overlap_ratio": overlap_val,
            "aux_conf": aux_conf_val,
            "nms_iou": nms_iou,
            "match_iou": match_iou_val,
            "small_min_height_px": min_h,
            "small_max_height_px": max_h,
            "images_dir": str(images_dir),
            "yolo_preds_path": str(yolo_preds_path),
            "num_images": len(results_per_image),
            "total_sahi_detections": total_sahi,
            "total_sahi_small_detections": total_sahi_small,
            "total_yolo_detections": total_yolo,
            "total_disagreement_candidates": total_disagreements,
            "images_with_disagreement": images_with_disagreement,
            "total_mining_score": round(total_mining_score, 6),
            "runtime_sec": runtime_sec,
        },
        "images": results_per_image,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        f"[mine] Done (tile={tile_size}): {len(results_per_image)} images, "
        f"sahi_total={total_sahi}, sahi_small={total_sahi_small}, "
        f"disagreements={total_disagreements} across {images_with_disagreement} images, "
        f"mining_score={total_mining_score:.4f} in {runtime_sec}s -> {out_json}"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SAHI sliced inference & disagreement mining.")
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory of input images.")
    parser.add_argument("--yolo-preds", type=Path, required=True, help="Full-image YOLO predictions JSON.")
    parser.add_argument("--out-json", type=Path, required=True, help="Output JSON path.")
    parser.add_argument("--tile-size", type=int, required=True, help="SAHI tile size (e.g. 320 or 480).")
    parser.add_argument("--aux-conf", type=float, default=None, help="SAHI confidence threshold.")
    parser.add_argument("--overlap-ratio", type=float, default=None, help="SAHI tile overlap ratio.")
    parser.add_argument("--match-iou", type=float, default=None, help="IoU threshold for matching YOLO preds.")
    parser.add_argument("--nms-iou", type=float, default=0.50, help="IoU threshold for merging tile NMS.")
    parser.add_argument("--imgsz", type=int, default=None, help="Override inference imgsz.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiment.yaml"),
        help="Path to experiment.yaml.",
    )
    args = parser.parse_args()

    run_mining(
        images_dir=args.images_dir,
        yolo_preds_path=args.yolo_preds,
        out_json=args.out_json,
        config_path=args.config,
        tile_size=args.tile_size,
        aux_conf=args.aux_conf,
        overlap_ratio=args.overlap_ratio,
        match_iou=args.match_iou,
        nms_iou=args.nms_iou,
        imgsz_override=args.imgsz,
    )


if __name__ == "__main__":
    main()

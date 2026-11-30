# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A04-A05
# @created: 2026-11-30
# @expires: never
"""Full-image YOLOv26n-seg person detector for Day 16 Lab A."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import cv2
import torch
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


def run_detection(
    images_dir: Path,
    out_json: Path,
    config_path: Path,
    conf_override: float | None = None,
    imgsz_override: int | None = None,
    iou_nms: float = 0.70,
) -> dict[str, Any]:
    """Run deterministic full-image person detection and save JSON predictions."""
    cfg = load_config(config_path)
    det_cfg = cfg["detector"]

    weights_path = Path(det_cfg["weights_path"])
    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    weights_sha256 = compute_sha256(weights_path)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    imgsz = int(imgsz_override if imgsz_override is not None else det_cfg["imgsz"])
    conf = float(conf_override if conf_override is not None else det_cfg["conf_threshold"])
    person_class_id = int(det_cfg.get("person_class_id", 0))

    print(
        f"[detect] weights={weights_path} sha256={weights_sha256} "
        f"ultralytics={ultralytics.__version__} device={device} "
        f"imgsz={imgsz} conf={conf} iou_nms={iou_nms}"
    )

    image_paths = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_paths:
        raise RuntimeError(f"No images found in {images_dir}")

    model = YOLO(str(weights_path))

    t0 = time.perf_counter()
    results_per_image: list[dict[str, Any]] = []
    total_detections = 0

    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        height, width = img.shape[:2]

        preds = model.predict(
            source=img,
            classes=[person_class_id],
            conf=conf,
            iou=iou_nms,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )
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
        total_detections += len(detections)
        results_per_image.append(
            {
                "image_id": parse_image_id(img_path),
                "file_name": img_path.name,
                "width": width,
                "height": height,
                "detections": detections,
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
            "conf_threshold": conf,
            "iou_nms": iou_nms,
            "classes": [person_class_id],
            "images_dir": str(images_dir),
            "num_images": len(results_per_image),
            "total_detections": total_detections,
            "runtime_sec": runtime_sec,
        },
        "images": results_per_image,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        f"[detect] Done: {len(results_per_image)} images, "
        f"{total_detections} person detections in {runtime_sec}s -> {out_json}"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-image YOLO person detection.")
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory of input images.")
    parser.add_argument("--out-json", type=Path, required=True, help="Output JSON path.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiment.yaml"),
        help="Path to experiment.yaml.",
    )
    parser.add_argument("--conf", type=float, default=None, help="Override confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=None, help="Override inference imgsz.")
    parser.add_argument("--iou-nms", type=float, default=0.70, help="NMS IoU threshold.")
    args = parser.parse_args()

    run_detection(
        images_dir=args.images_dir,
        out_json=args.out_json,
        config_path=args.config,
        conf_override=args.conf,
        imgsz_override=args.imgsz,
        iou_nms=args.iou_nms,
    )


if __name__ == "__main__":
    main()

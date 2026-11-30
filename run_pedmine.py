# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: phamphunguyenhung
# @created: 2026-11-30
# @expires: never
"""One-click PedMine inference script for any image or folder of images.

Runs Target YOLO26n-seg (imgsz=640, conf>=0.30) + R02 ROI-Gated Horizon-Band SAHI-224
with R03 IoA>=0.50 tile-fragment suppression, then outputs:
  - annotated PNG overlays (YOLO blue + SAHI new small candidates orange)
  - CVAT 1.1 XML (ready to import into CVAT)
  - summary.json (mining scores, latencies, candidate counts)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torchvision.ops as ops
from PIL import Image, ImageDraw
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cvat_export import build_cvat_xml  # noqa: E402
from src.mine import match_disagreements  # noqa: E402


def nms_merge(dets: list[dict[str, Any]], iou_thresh: float = 0.50) -> list[dict[str, Any]]:
    """Merge overlapping tile detections using torchvision NMS."""
    if not dets:
        return []
    boxes = torch.tensor([d["bbox_xyxy"] for d in dets], dtype=torch.float32)
    scores = torch.tensor([d["confidence"] for d in dets], dtype=torch.float32)
    keep = ops.nms(boxes, scores, iou_thresh).tolist()
    return [dets[i] for i in keep]

DEFAULT_WEIGHTS = Path(r"D:\07-Competitions-Hackathons\vinai20k\yolo26n-seg.pt")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_images(input_path: Path) -> list[Path]:
    """Collect a single image or all images in a directory."""
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(
            p for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
    raise FileNotFoundError(f"Input path not found: {input_path}")


def run_yolo_image(
    model: YOLO,
    img_bgr: np.ndarray,
    imgsz: int,
    conf: float,
    device: str,
) -> list[dict[str, Any]]:
    """Run single-image YOLO person inference and return normalized dicts."""
    res = model.predict(
        source=img_bgr,
        imgsz=imgsz,
        conf=conf,
        classes=[0],
        verbose=False,
        device=device,
    )[0]
    out: list[dict[str, Any]] = []
    if res.boxes is None or len(res.boxes) == 0:
        return out
    xyxy_arr = res.boxes.xyxy.cpu().tolist()
    conf_arr = res.boxes.conf.cpu().tolist()
    for xyxy, c in zip(xyxy_arr, conf_arr):
        x1, y1, x2, y2 = [float(v) for v in xyxy]
        w, h = max(0.0, x2 - x1), max(0.0, y2 - y1)
        if w <= 0.0 or h <= 0.0:
            continue
        out.append({
            "bbox": [round(x1, 3), round(y1, 3), round(w, 3), round(h, 3)],
            "bbox_xyxy": [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)],
            "confidence": round(float(c), 6),
            "height_px": round(h, 3),
        })
    return out


def select_roi_and_horizon_tiles(
    img_w: int,
    img_h: int,
    low_only: list[dict[str, Any]],
    tile_size: int = 224,
    max_tiles: int = 3,
) -> list[tuple[int, int, int, int]]:
    """Select up to max_tiles 224x224 tiles around low-conf clusters + horizon band."""
    tw = min(tile_size, img_w)
    th = min(tile_size, img_h)
    tiles: list[tuple[int, int, int, int]] = []

    def make_tile(cx: float, cy: float) -> tuple[int, int, int, int]:
        x1 = int(max(0, min(img_w - tw, round(cx - tw / 2.0))))
        y1 = int(max(0, min(img_h - th, round(cy - th / 2.0))))
        return (x1, y1, x1 + tw, y1 + th)

    # Up to 2 cluster tiles from low-confidence detections
    sorted_low = sorted(low_only, key=lambda d: d["confidence"], reverse=True)
    for d in sorted_low:
        if len(tiles) >= 2:
            break
        x1, y1, x2, y2 = d["bbox_xyxy"]
        cand = make_tile((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        if cand not in tiles:
            tiles.append(cand)

    # Fill remaining budget with horizon/mid-band tiles (y ~ 0.48 * H)
    horizon_centers = [0.25 * img_w, 0.75 * img_w, 0.50 * img_w]
    for cx in horizon_centers:
        if len(tiles) >= max_tiles:
            break
        cand = make_tile(cx, 0.48 * img_h)
        if cand not in tiles:
            tiles.append(cand)

    return tiles[:max_tiles]


def draw_overlay(
    image_path: Path,
    yolo_dets: list[dict[str, Any]],
    sahi_new_dets: list[dict[str, Any]],
    out_png: Path,
) -> None:
    """Render annotated PNG with YOLO (blue) and new SAHI small candidates (orange)."""
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    for d in yolo_dets:
        x1, y1, x2, y2 = d["bbox_xyxy"]
        draw.rectangle([x1, y1, x2, y2], outline="#3b82f6", width=2)
        draw.text((x1 + 2, max(0, y1 - 12)), f"YOLO {d['confidence']:.2f}", fill="#3b82f6")

    for d in sahi_new_dets:
        x1, y1, x2, y2 = d["bbox_xyxy"]
        draw.rectangle([x1, y1, x2, y2], outline="#f59e0b", width=2)
        draw.text(
            (x1 + 2, min(img.height - 12, y2 + 2)),
            f"SAHI_NEW {d['confidence']:.2f} h={d['height_px']:.0f}",
            fill="#f59e0b",
        )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)


def run_one_click(
    input_path: Path,
    output_dir: Path,
    weights_path: Path,
    conf_target: float = 0.30,
    conf_low: float = 0.05,
    aux_conf: float = 0.25,
    tile_size: int = 224,
    max_tiles: int = 3,
    ioa_thresh: float = 0.50,
) -> dict[str, Any]:
    """Run 1-click PedMine pipeline on an image or folder."""
    images = collect_images(input_path)
    if not images:
        raise RuntimeError(f"No images found at: {input_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"YOLO weights not found: {weights_path}")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights_path))
    output_dir.mkdir(parents=True, exist_ok=True)
    overlays_dir = output_dir / "overlays"

    images_info: list[dict[str, Any]] = []
    annotations_by_image: dict[int, list[dict[str, Any]]] = {}
    summary_items: list[dict[str, Any]] = []

    t_start = time.perf_counter()
    for idx, img_path in enumerate(images):
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        h, w = img_bgr.shape[:2]
        t0 = time.perf_counter()

        all_low = run_yolo_image(model, img_bgr, imgsz=640, conf=conf_low, device=device)
        yolo_dets = [d for d in all_low if d["confidence"] >= conf_target]
        low_only = [d for d in all_low if d["confidence"] < conf_target]

        tiles = select_roi_and_horizon_tiles(w, h, low_only, tile_size=tile_size, max_tiles=max_tiles)
        raw_tile_dets: list[dict[str, Any]] = []
        for tx1, ty1, tx2, ty2 in tiles:
            crop = img_bgr[ty1:ty2, tx1:tx2]
            if crop.size == 0:
                continue
            for td in run_yolo_image(model, crop, imgsz=640, conf=aux_conf, device=device):
                x1, y1, x2, y2 = td["bbox_xyxy"]
                gx1, gy1 = max(0.0, min(float(w), x1 + tx1)), max(0.0, min(float(h), y1 + ty1))
                gx2, gy2 = max(0.0, min(float(w), x2 + tx1)), max(0.0, min(float(h), y2 + ty1))
                gw, gh = gx2 - gx1, gy2 - gy1
                if gw <= 0.0 or gh <= 0.0:
                    continue
                raw_tile_dets.append({
                    "bbox": [round(gx1, 3), round(gy1, 3), round(gw, 3), round(gh, 3)],
                    "bbox_xyxy": [round(gx1, 3), round(gy1, 3), round(gx2, 3), round(gy2, 3)],
                    "confidence": td["confidence"],
                    "height_px": round(gh, 3),
                })

        merged_sahi = nms_merge(raw_tile_dets, iou_thresh=0.50)
        sahi_small = [d for d in merged_sahi if 0.0 < float(d["height_px"]) < 32.0]
        sahi_small_new = match_disagreements(
            sahi_small, yolo_dets, match_iou=0.50, containment_ioa=ioa_thresh
        )
        mining_score = round(sum(float(d["confidence"]) for d in sahi_small_new), 4)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        draw_overlay(img_path, yolo_dets, sahi_small_new, overlays_dir / f"{img_path.stem}_pedmine.png")

        images_info.append({"id": idx, "file_name": img_path.name, "width": w, "height": h})
        ann_list: list[dict[str, Any]] = []
        for j, d in enumerate(yolo_dets):
            ann_list.append({
                "label": "YOLO_PERSON",
                "bbox": d["bbox"],
                "confidence": d["confidence"],
                "height_px": d["height_px"],
                "matched_iou": 1.0,
                "annotation_id": f"yolo_{idx}_{j}",
                "verification_status": "target_detected",
            })
        for j, d in enumerate(sahi_small_new):
            ann_list.append({
                "label": "SAHI_PERSON",
                "bbox": d["bbox"],
                "confidence": d["confidence"],
                "height_px": d["height_px"],
                "matched_iou": 0.0,
                "annotation_id": f"sahi_{idx}_{j}",
                "verification_status": "candidate_fn",
            })
        annotations_by_image[idx] = ann_list
        summary_items.append({
            "file_name": img_path.name,
            "width": w,
            "height": h,
            "tiles_used": len(tiles),
            "yolo_count": len(yolo_dets),
            "sahi_small_new_count": len(sahi_small_new),
            "mining_score": mining_score,
            "latency_ms": latency_ms,
        })

    xml_path = output_dir / "cvat_annotations.xml"
    build_cvat_xml(images_info, annotations_by_image, xml_path, task_name="PedMine-OneClick")

    summary_items.sort(key=lambda x: (-x["mining_score"], -x["yolo_count"], x["file_name"]))
    report = {
        "total_images": len(summary_items),
        "total_s": round(time.perf_counter() - t_start, 3),
        "device": device,
        "weights": str(weights_path),
        "ranked_images": summary_items,
    }
    (output_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="One-Click PedMine Small Person FN Miner")
    parser.add_argument("--input", type=Path, required=True, help="Image file or folder of images")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "outputs" / "one_click_run", help="Output folder")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="YOLO weights path")
    args = parser.parse_args()

    res = run_one_click(args.input, args.output, args.weights)
    print(f"[DONE] Processed {res['total_images']} images in {res['total_s']}s on {res['device']}")
    for item in res["ranked_images"][:5]:
        print(
            f"  - {item['file_name']}: score={item['mining_score']} "
            f"(sahi_small_new={item['sahi_small_new_count']}, yolo={item['yolo_count']}, {item['latency_ms']}ms)"
        )


if __name__ == "__main__":
    main()

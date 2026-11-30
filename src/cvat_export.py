# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A08
# @created: 2026-11-30
# @expires: never

"""CVAT 1.1 XML export, QC visualization, and CVAT REST API upload utilities."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET
from xml.dom import minidom

from PIL import Image, ImageDraw, ImageFont
import requests

DEFAULT_TASK_NAME = "T048-DAY16-A-SMALL-PERSON-FN"
DEFAULT_CVAT_URL = "https://cvat.edufun.ai"

CVAT_LABELS: list[dict[str, str]] = [
    {"name": "GT_PERSON", "color": "#22c55e"},
    {"name": "YOLO_PERSON", "color": "#3b82f6"},
    {"name": "SAHI_PERSON", "color": "#f59e0b"},
    {"name": "MISSED_SMALL_PERSON", "color": "#ef4444"},
]

LABEL_COLOR_MAP: dict[str, str] = {
    item["name"]: item["color"] for item in CVAT_LABELS
}

BOX_ATTRIBUTES: list[dict[str, str]] = [
    {"name": "confidence", "input_type": "text", "default_value": "0.0"},
    {"name": "height_px", "input_type": "text", "default_value": "0.0"},
    {"name": "matched_iou", "input_type": "text", "default_value": "0.0"},
    {"name": "annotation_id", "input_type": "text", "default_value": ""},
    {"name": "verification_status", "input_type": "text", "default_value": "unverified"},
]


def coco_xywh_to_cvat_xyxy(
    bbox: Sequence[float | int],
    img_w: int | float,
    img_h: int | float,
) -> tuple[float, float, float, float]:
    """Convert COCO [x, y, w, h] bbox to clamped CVAT (xtl, ytl, xbr, ybr).

    Raises:
        ValueError: If image dimensions are non-positive, bbox does not have
            4 finite numbers, w/h <= 0, or the clamped box has zero/negative area.
    """
    if img_w <= 0 or img_h <= 0 or not (math.isfinite(img_w) and math.isfinite(img_h)):
        raise ValueError(f"Invalid image dimensions: ({img_w}, {img_h})")

    if len(bbox) != 4:
        raise ValueError(f"Expected 4-element COCO bbox [x, y, w, h], got {len(bbox)}")

    x, y, w, h = (float(v) for v in bbox)
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        raise ValueError(f"Bbox contains non-finite values: {bbox}")

    if w <= 0 or h <= 0:
        raise ValueError(f"Bbox width and height must be positive, got w={w}, h={h}")

    xtl = max(0.0, min(float(img_w), x))
    ytl = max(0.0, min(float(img_h), y))
    xbr = max(0.0, min(float(img_w), x + w))
    ybr = max(0.0, min(float(img_h), y + h))

    if xbr <= xtl or ybr <= ytl:
        raise ValueError(
            f"Bbox {bbox} lies outside image bounds ({img_w}x{img_h}) after clamping"
        )

    return (round(xtl, 2), round(ytl, 2), round(xbr, 2), round(ybr, 2))


def _resolve_image_annotations(
    img_info: Mapping[str, Any],
    annotations_by_image: Mapping[Any, Sequence[Mapping[str, Any]]],
) -> Sequence[Mapping[str, Any]]:
    """Look up annotations by image id (int/str) or file_name."""
    img_id = img_info.get("id")
    if img_id in annotations_by_image:
        return annotations_by_image[img_id]
    if str(img_id) in annotations_by_image:
        return annotations_by_image[str(img_id)]
    file_name = img_info.get("file_name") or img_info.get("name")
    if file_name in annotations_by_image:
        return annotations_by_image[file_name]
    return ()


def build_cvat_xml(
    images_info: Sequence[Mapping[str, Any]],
    annotations_by_image: Mapping[Any, Sequence[Mapping[str, Any]]],
    output_xml_path: str | Path,
    task_name: str = DEFAULT_TASK_NAME,
) -> Path:
    """Build a valid CVAT for Images 1.1 XML file and write it to disk."""
    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"

    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "name").text = task_name
    ET.SubElement(task, "size").text = str(len(images_info))
    ET.SubElement(task, "mode").text = "annotation"
    ET.SubElement(task, "overlap").text = "0"

    labels_el = ET.SubElement(task, "labels")
    for lbl in CVAT_LABELS:
        label_el = ET.SubElement(labels_el, "label")
        ET.SubElement(label_el, "name").text = lbl["name"]
        ET.SubElement(label_el, "color").text = lbl["color"]
        ET.SubElement(label_el, "type").text = "rectangle"
        attrs_el = ET.SubElement(label_el, "attributes")
        for attr in BOX_ATTRIBUTES:
            attr_el = ET.SubElement(attrs_el, "attribute")
            ET.SubElement(attr_el, "name").text = attr["name"]
            ET.SubElement(attr_el, "mutable").text = "False"
            ET.SubElement(attr_el, "input_type").text = attr["input_type"]
            ET.SubElement(attr_el, "default_value").text = attr["default_value"]
            ET.SubElement(attr_el, "values").text = ""

    for idx, img_info in enumerate(images_info):
        img_id = img_info.get("id", idx)
        img_name = str(img_info.get("file_name") or img_info.get("name") or f"image_{idx}.jpg")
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

        anns = _resolve_image_annotations(img_info, annotations_by_image)
        for ann in anns:
            label_name = str(ann.get("label", "GT_PERSON"))
            if label_name not in LABEL_COLOR_MAP:
                raise ValueError(
                    f"Unsupported CVAT label '{label_name}'. Expected one of {list(LABEL_COLOR_MAP)}"
                )

            xtl, ytl, xbr, ybr = coco_xywh_to_cvat_xyxy(ann["bbox"], img_w, img_h)
            height_px = ann.get("height_px", round(ybr - ytl, 2))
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

            attr_values = {
                "confidence": str(ann.get("confidence", 0.0)),
                "height_px": str(height_px),
                "matched_iou": str(ann.get("matched_iou", 0.0)),
                "annotation_id": str(ann.get("annotation_id", ann.get("id", ""))),
                "verification_status": str(ann.get("verification_status", "unverified")),
            }
            for attr in BOX_ATTRIBUTES:
                attr_el = ET.SubElement(box_el, "attribute", {"name": attr["name"]})
                attr_el.text = attr_values[attr["name"]]

    raw_bytes = ET.tostring(root, encoding="utf-8")
    pretty_xml = minidom.parseString(raw_bytes).toprettyxml(indent="  ", encoding="utf-8")

    out_path = Path(output_xml_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(pretty_xml)
    return out_path


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Load a crisp TrueType font if available, falling back to Pillow default."""
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_legend(
    draw: ImageDraw.ImageDraw,
    counts: Mapping[str, int],
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    """Draw a high-contrast legend bar at the top-left of the QC image."""
    pad = 8
    x_cursor = pad
    y_top = pad
    bar_h = 26

    # Measure total width
    items: list[tuple[str, str, int]] = []
    total_w = pad
    for lbl in CVAT_LABELS:
        name = lbl["name"]
        text = f"{name}: {counts.get(name, 0)}"
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        total_w += 14 + 6 + tw + 14
        items.append((text, lbl["color"], tw))

    draw.rectangle([4, 4, total_w, y_top + bar_h + 4], fill=(15, 23, 42, 230), outline=(255, 255, 255))
    for text, color, tw in items:
        draw.rectangle([x_cursor, y_top + 5, x_cursor + 12, y_top + 17], fill=color, outline="#ffffff")
        draw.text((x_cursor + 16, y_top + 4), text, fill="#ffffff", font=font)
        x_cursor += 16 + tw + 14


def _draw_missed_inset(
    canvas: Image.Image,
    source_img: Image.Image,
    missed_boxes: Sequence[tuple[float, float, float, float]],
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> None:
    """Draw a zoomed inset crop around the first MISSED_SMALL_PERSON box."""
    if not missed_boxes:
        return

    xtl, ytl, xbr, ybr = missed_boxes[0]
    img_w, img_h = source_img.size
    bw = max(1.0, xbr - xtl)
    bh = max(1.0, ybr - ytl)
    pad = max(24.0, max(bw, bh) * 1.2)

    cx1 = max(0, int(xtl - pad))
    cy1 = max(0, int(ytl - pad))
    cx2 = min(img_w, int(xbr + pad))
    cy2 = min(img_h, int(ybr + pad))
    if cx2 <= cx1 or cy2 <= cy1:
        return

    crop = source_img.crop((cx1, cy1, cx2, cy2))
    target_w = min(280, max(160, img_w // 4))
    scale = target_w / max(1, crop.width)
    target_h = max(80, min(260, int(crop.height * scale)))
    zoomed = crop.resize((target_w, target_h), Image.Resampling.NEAREST)

    margin = 12
    header_h = 22
    ix1 = img_w - target_w - margin
    iy1 = img_h - target_h - margin - header_h
    if ix1 < 0 or iy1 < 0:
        return

    canvas.paste(zoomed, (ix1, iy1 + header_h))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([ix1, iy1, ix1 + target_w, iy1 + header_h], fill="#ef4444")
    draw.text((ix1 + 6, iy1 + 4), "ZOOM: MISSED_SMALL_PERSON", fill="#ffffff", font=font)
    draw.rectangle(
        [ix1, iy1, ix1 + target_w, iy1 + header_h + target_h],
        outline="#ef4444",
        width=3,
    )


def render_qc_visualizations(
    images_info: Sequence[Mapping[str, Any]],
    annotations_by_image: Mapping[Any, Sequence[Mapping[str, Any]]],
    out_dir: str | Path,
) -> list[Path]:
    """Render high-contrast QC PNGs with legend, box labels, and missed-person zoom inset."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    font = _load_font(13)
    rendered_paths: list[Path] = []

    for idx, img_info in enumerate(images_info):
        img_src = img_info.get("path") or img_info.get("file_path") or img_info.get("file_name")
        if not img_src or not Path(img_src).exists():
            raise FileNotFoundError(f"Image file not found for QC rendering: {img_src}")

        with Image.open(img_src) as raw_img:
            base_img = raw_img.convert("RGB")
        canvas = base_img.copy()
        draw = ImageDraw.Draw(canvas, "RGBA")
        img_w, img_h = canvas.size

        anns = _resolve_image_annotations(img_info, annotations_by_image)
        counts: dict[str, int] = {lbl["name"]: 0 for lbl in CVAT_LABELS}
        missed_boxes: list[tuple[float, float, float, float]] = []

        for ann in anns:
            label_name = str(ann.get("label", "GT_PERSON"))
            color = LABEL_COLOR_MAP.get(label_name, "#ffffff")
            counts[label_name] = counts.get(label_name, 0) + 1

            xtl, ytl, xbr, ybr = coco_xywh_to_cvat_xyxy(ann["bbox"], img_w, img_h)
            if label_name == "MISSED_SMALL_PERSON":
                missed_boxes.append((xtl, ytl, xbr, ybr))

            line_w = 3 if label_name == "MISSED_SMALL_PERSON" else 2
            draw.rectangle([xtl, ytl, xbr, ybr], outline=color, width=line_w)

            height_px = ann.get("height_px", round(ybr - ytl, 1))
            conf = ann.get("confidence")
            short_lbl = label_name.replace("_PERSON", "")
            tag = f"{short_lbl} h={height_px}px"
            if conf is not None:
                tag += f" c={float(conf):.2f}"

            tb = draw.textbbox((0, 0), tag, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            ty = max(0.0, ytl - th - 6)
            draw.rectangle([xtl, ty, xtl + tw + 8, ty + th + 4], fill=color)
            draw.text((xtl + 4, ty + 2), tag, fill="#0f172a" if label_name == "SAHI_PERSON" else "#ffffff", font=font)

        _draw_legend(draw, counts, font)
        _draw_missed_inset(canvas, base_img, missed_boxes, font)

        stem = Path(str(img_info.get("file_name") or Path(img_src).name)).stem
        save_path = out_path / f"{idx:03d}_{stem}_qc.png"
        canvas.save(save_path, format="PNG")
        rendered_paths.append(save_path)

    return rendered_paths


def upload_to_cvat_api(
    task_name: str,
    image_paths: Sequence[str | Path],
    xml_path: str | Path,
    cvat_url: str = DEFAULT_CVAT_URL,
    token: str | None = None,
    timeout: int = 60,
) -> dict[str, Any]:
    """Create a CVAT task, upload images, and import CVAT 1.1 XML annotations."""
    resolved_token = token or os.environ.get("CVAT_TOKEN")
    if not resolved_token:
        return {
            "ok": False,
            "error": "Missing CVAT API token. Pass --token or set CVAT_TOKEN environment variable.",
        }

    base_url = cvat_url.rstrip("/")
    headers = {"Authorization": f"Token {resolved_token}"}

    labels_payload = [
        {
            "name": lbl["name"],
            "color": lbl["color"],
            "type": "rectangle",
            "attributes": [
                {
                    "name": attr["name"],
                    "mutable": False,
                    "input_type": attr["input_type"],
                    "default_value": attr["default_value"],
                    "values": [],
                }
                for attr in BOX_ATTRIBUTES
            ],
        }
        for lbl in CVAT_LABELS
    ]

    try:
        # 1. Create task
        task_resp = requests.post(
            f"{base_url}/api/tasks",
            headers=headers,
            json={"name": task_name, "labels": labels_payload},
            timeout=timeout,
        )
        if task_resp.status_code in (401, 403):
            return {
                "ok": False,
                "status_code": task_resp.status_code,
                "error": "CVAT authentication failed (token invalid or expired).",
            }
        task_resp.raise_for_status()
        task_id = task_resp.json()["id"]

        # 2. Upload images
        files = []
        opened_handles = []
        try:
            for idx, img_p in enumerate(image_paths):
                p = Path(img_p)
                fh = p.open("rb")
                opened_handles.append(fh)
                files.append((f"client_files[{idx}]", (p.name, fh, "application/octet-stream")))

            data_resp = requests.post(
                f"{base_url}/api/tasks/{task_id}/data",
                headers=headers,
                data={"image_quality": 95},
                files=files,
                timeout=timeout,
            )
            data_resp.raise_for_status()
        finally:
            for fh in opened_handles:
                fh.close()

        # 3. Import CVAT 1.1 XML annotations
        xml_file = Path(xml_path)
        with xml_file.open("rb") as xf:
            ann_resp = requests.post(
                f"{base_url}/api/tasks/{task_id}/annotations",
                headers=headers,
                params={"format": "CVAT 1.1", "action": "create"},
                files={"annotation_file": (xml_file.name, xf, "application/xml")},
                timeout=timeout,
            )
        ann_resp.raise_for_status()

        return {
            "ok": True,
            "task_id": task_id,
            "task_url": f"{base_url}/tasks/{task_id}",
        }
    except requests.RequestException as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        return {
            "ok": False,
            "status_code": status,
            "error": f"CVAT API request failed: {exc}",
        }


def _load_bundle(input_json: str | Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = json.loads(Path(input_json).read_text(encoding="utf-8"))
    return payload["images_info"], payload["annotations_by_image"]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CVAT 1.1 export, QC render, and API upload CLI")
    parser.add_argument(
        "--mode",
        required=True,
        choices=["export-xml", "render-qc", "upload-cvat"],
        help="Operation mode",
    )
    parser.add_argument("--input-json", help="Path to JSON bundle with images_info and annotations_by_image")
    parser.add_argument("--output-xml", default="artifacts/cvat_annotations.xml", help="Output CVAT XML path")
    parser.add_argument("--out-dir", default="evidence/screenshots", help="Output directory for QC PNGs")
    parser.add_argument("--task-name", default=DEFAULT_TASK_NAME, help="CVAT task name")
    parser.add_argument("--cvat-url", default=DEFAULT_CVAT_URL, help="CVAT server base URL")
    parser.add_argument("--token", default=None, help="CVAT API token (or use CVAT_TOKEN env var)")
    parser.add_argument("--xml-path", help="Existing CVAT XML path for upload-cvat mode")
    parser.add_argument("--images", nargs="*", default=[], help="Image paths for upload-cvat mode")
    args = parser.parse_args(argv)

    if args.mode == "export-xml":
        if not args.input_json:
            parser.error("--input-json is required for export-xml")
        images_info, anns = _load_bundle(args.input_json)
        out = build_cvat_xml(images_info, anns, args.output_xml, task_name=args.task_name)
        print(f"Exported CVAT 1.1 XML to {out}")
        return 0

    if args.mode == "render-qc":
        if not args.input_json:
            parser.error("--input-json is required for render-qc")
        images_info, anns = _load_bundle(args.input_json)
        paths = render_qc_visualizations(images_info, anns, args.out_dir)
        print(f"Rendered {len(paths)} QC images to {args.out_dir}")
        return 0

    if args.mode == "upload-cvat":
        xml_path = args.xml_path or args.output_xml
        result = upload_to_cvat_api(
            task_name=args.task_name,
            image_paths=args.images,
            xml_path=xml_path,
            cvat_url=args.cvat_url,
            token=args.token,
        )
        print(json.dumps(result, indent=2))
        return 0 if result.get("ok") else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())

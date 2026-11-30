# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A04
# @created: 2026-11-30
# @expires: never

"""Render 3-column CVAT demo comparison visuals and generate Bao's FN review checklist."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

from PIL import Image, ImageDraw, ImageFont

DEFAULT_SHORTLIST_JSON = Path("artifacts/cvat_refactored/demo_shortlist.json")
DEFAULT_TASK_B_XML = Path("artifacts/cvat_refactored/task_b_yolo_baseline.xml")
DEFAULT_TASK_C_XML = Path("artifacts/cvat_refactored/task_c_sahi_detection.xml")
DEFAULT_TASK_D_XML = Path("artifacts/cvat_refactored/task_d_fn_review.xml")
DEFAULT_TASK_E_XML = Path("artifacts/cvat_refactored/task_e_final_qc_demo.xml")
DEFAULT_MANIFEST_CSV = Path("artifacts/thinh_v2_manifest.csv")
DEFAULT_IMAGES_DIR = Path(r"C:\Users\ppnh1\Downloads\DeA_data_coco200_dongnguoi\images\pool")
DEFAULT_OUT_DIR = Path("evidence/cvat_demo")
DEFAULT_CHECKLIST_CSV = Path("artifacts/bao_fn_review_checklist.csv")

COLORS = {
    "YOLO_PERSON": "#3b82f6",
    "SAHI_PERSON": "#f59e0b",
    "DETECTED_PERSON": "#22c55e",
    "RECOVERED_SMALL_PERSON": "#3b82f6",
    "UNRECOVERED_SMALL_PERSON": "#ef4444",
    "AUXILIARY_FALSE_POSITIVE": "#f59e0b",
}


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp TrueType font on Windows with fallback to default."""
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def load_manifest_share_map(manifest_csv: Path) -> dict[str, str]:
    """Return mapping from source_item_id (filename) to share_allowed."""
    share_map: dict[str, str] = {}
    with manifest_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            share_map[row["source_item_id"]] = row["share_allowed"].strip().lower()
    return share_map


def parse_cvat_boxes(xml_path: Path) -> dict[int, list[dict[str, Any]]]:
    """Parse CVAT 1.1 XML boxes indexed by integer image id."""
    root = ET.parse(xml_path).getroot()
    by_image: dict[int, list[dict[str, Any]]] = {}
    for img_el in root.findall("image"):
        img_id = int(img_el.attrib["id"])
        boxes: list[dict[str, Any]] = []
        for box_el in img_el.findall("box"):
            attrs = {
                a.attrib["name"]: (a.text or "").strip()
                for a in box_el.findall("attribute")
            }
            boxes.append(
                {
                    "label": box_el.attrib["label"],
                    "xtl": float(box_el.attrib["xtl"]),
                    "ytl": float(box_el.attrib["ytl"]),
                    "xbr": float(box_el.attrib["xbr"]),
                    "ybr": float(box_el.attrib["ybr"]),
                    "attrs": attrs,
                }
            )
        by_image[img_id] = boxes
    return by_image


def pick_key_small_person(task_e_boxes: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Select a representative small person (height < 32 px) for zoomed inset."""
    small_boxes = []
    for b in task_e_boxes:
        h = float(b["attrs"].get("height_px", b["ybr"] - b["ytl"]))
        if h < 32.0 and b["label"] in {"RECOVERED_SMALL_PERSON", "UNRECOVERED_SMALL_PERSON"}:
            small_boxes.append((h, b))
    if not small_boxes:
        return None
    recovered = [(h, b) for h, b in small_boxes if b["label"] == "RECOVERED_SMALL_PERSON"]
    pool = recovered if recovered else small_boxes
    pool.sort(key=lambda item: item[0], reverse=True)
    # Pick a clearly visible small person (median-upper height < 32px)
    return pool[min(len(pool) // 2, len(pool) - 1)][1]


def draw_boxes_on_panel(
    base_img: Image.Image,
    boxes: list[dict[str, Any]],
    panel_w: int,
    panel_h: int,
) -> Image.Image:
    """Resize image to panel dimensions and draw crisp bounding boxes."""
    orig_w, orig_h = base_img.size
    sx = panel_w / orig_w
    sy = panel_h / orig_h
    panel = base_img.resize((panel_w, panel_h), Image.Resampling.LANCZOS).convert("RGB")
    draw = ImageDraw.Draw(panel)
    for b in boxes:
        color = COLORS.get(b["label"], "#64748b")
        x1 = max(0, int(round(b["xtl"] * sx)))
        y1 = max(0, int(round(b["ytl"] * sy)))
        x2 = min(panel_w - 1, int(round(b["xbr"] * sx)))
        y2 = min(panel_h - 1, int(round(b["ybr"] * sy)))
        width = 3 if b["label"] in {"RECOVERED_SMALL_PERSON", "UNRECOVERED_SMALL_PERSON"} else 2
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
    return panel


def add_zoom_inset(
    panel: Image.Image,
    orig_img: Image.Image,
    target_box: dict[str, Any],
    panel_w: int,
    panel_h: int,
    font_small: ImageFont.ImageFont,
) -> None:
    """Overlay a zoomed crop inset of the target small person onto Column 3."""
    orig_w, orig_h = orig_img.size
    xtl, ytl, xbr, ybr = target_box["xtl"], target_box["ytl"], target_box["xbr"], target_box["ybr"]
    bw = max(1.0, xbr - xtl)
    bh = max(1.0, ybr - ytl)
    cx = (xtl + xbr) / 2.0
    cy = (ytl + ybr) / 2.0
    crop_half = max(bw, bh, 24.0) * 1.8
    cx1 = max(0, int(round(cx - crop_half)))
    cy1 = max(0, int(round(cy - crop_half)))
    cx2 = min(orig_w, int(round(cx + crop_half)))
    cy2 = min(orig_h, int(round(cy + crop_half)))

    crop = orig_img.crop((cx1, cy1, cx2, cy2)).convert("RGB")
    inset_size = min(156, panel_w // 3, panel_h // 2)
    crop_resized = crop.resize((inset_size, inset_size), Image.Resampling.NEAREST)

    # Draw target bbox inside the zoomed crop
    crop_draw = ImageDraw.Draw(crop_resized)
    csx = inset_size / max(1, cx2 - cx1)
    csy = inset_size / max(1, cy2 - cy1)
    bx1 = int(round((xtl - cx1) * csx))
    by1 = int(round((ytl - cy1) * csy))
    bx2 = int(round((xbr - cx1) * csx))
    by2 = int(round((ybr - cy1) * csy))
    color = COLORS.get(target_box["label"], "#3b82f6")
    crop_draw.rectangle([bx1, by1, bx2, by2], outline=color, width=3)

    # Place inset in corner furthest from target box center
    sx = panel_w / orig_w
    sy = panel_h / orig_h
    margin = 10
    ix = margin if (cx * sx) > (panel_w / 2.0) else (panel_w - inset_size - margin)
    iy = margin if (cy * sy) > (panel_h / 2.0) else (panel_h - inset_size - margin - 20)

    draw = ImageDraw.Draw(panel)
    # Highlight target box on main panel with white outer halo
    px1, py1 = int(round(xtl * sx)), int(round(ytl * sy))
    px2, py2 = int(round(xbr * sx)), int(round(ybr * sy))
    draw.rectangle([px1 - 2, py1 - 2, px2 + 2, py2 + 2], outline="#ffffff", width=2)
    draw.rectangle([px1, py1, px2, py2], outline=color, width=3)

    # Paste inset + border + caption bar
    draw.rectangle([ix - 3, iy - 3, ix + inset_size + 3, iy + inset_size + 22], fill="#0f172a", outline=color, width=3)
    panel.paste(crop_resized, (ix, iy))
    h_px = float(target_box["attrs"].get("height_px", bh))
    tag = "RECOVERED" if target_box["label"] == "RECOVERED_SMALL_PERSON" else "UNRECOVERED"
    draw.text((ix + 4, iy + inset_size + 3), f"ZOOM {tag} ({h_px:.1f}px)", fill="#ffffff", font=font_small)


def build_conclusion(frame: dict[str, Any]) -> tuple[str, str, str]:
    """Build concise YOLO status, SAHI recovery status, and conclusion strings."""
    det = int(frame["detected_person_count"])
    rec = int(frame["recovered_small_fn"])
    unrec = int(frame["unrecovered_small_fn"])
    small_gt = int(frame["small_gt_count"])
    aux_fp = int(frame["auxiliary_fp_crowd_ambiguous"]) + int(frame["auxiliary_fp_unmatched"])

    yolo_status = f"Detected {det} person(s); missed {rec + unrec}/{small_gt} small (<32px)"
    sahi_status = f"Recovered {rec}/{rec + unrec} small FN; {unrec} unrecovered"

    if rec > 0 and aux_fp <= 2:
        conclusion = f"SAHI clearly recovered {rec} small person(s) with minimal FP ({aux_fp})."
    elif rec > 0 and aux_fp > 2:
        conclusion = f"SAHI recovered {rec} small person(s), but crowd/unmatched Aux FP={aux_fp}."
    elif unrec > 0:
        conclusion = f"Challenging extreme small/crowded case: {unrec} small person(s) remain unrecovered."
    else:
        conclusion = "Baseline and SAHI consistent on frame."
    return yolo_status, sahi_status, conclusion


def render_three_column_png(
    idx: int,
    frame: dict[str, Any],
    orig_img: Image.Image,
    yolo_boxes: list[dict[str, Any]],
    sahi_boxes: list[dict[str, Any]],
    final_boxes: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Render and save a crisp 3-column comparison PNG for one shortlist frame."""
    font_title = load_font(20, bold=True)
    font_sub = load_font(15, bold=False)
    font_panel = load_font(16, bold=True)
    font_small = load_font(12, bold=True)

    orig_w, orig_h = orig_img.size
    panel_w = 540
    panel_h = max(320, int(round(panel_w * orig_h / orig_w)))
    gap = 16
    pad_x = 20
    header_h = 104
    panel_title_h = 30
    legend_h = 44

    canvas_w = pad_x * 2 + panel_w * 3 + gap * 2
    canvas_h = header_h + panel_title_h + panel_h + legend_h + 16
    canvas = Image.new("RGB", (canvas_w, canvas_h), "#ffffff")
    draw = ImageDraw.Draw(canvas)

    key_box = pick_key_small_person(final_boxes)
    key_h = (
        float(key_box["attrs"].get("height_px", key_box["ybr"] - key_box["ytl"]))
        if key_box
        else float(frame["min_small_height_px"])
    )
    yolo_status, sahi_status, conclusion = build_conclusion(frame)

    # Header
    draw.rectangle([0, 0, canvas_w, header_h - 6], fill="#f8fafc")
    draw.line([0, header_h - 6, canvas_w, header_h - 6], fill="#cbd5e1", width=2)
    draw.text(
        (pad_x, 10),
        f"[{idx:02d}/10] COCO ID: {frame['image_id']} ({frame['file_name']})  |  Category: {frame['category']}  |  Key Small BBox Height: {key_h:.2f} px",
        fill="#0f172a",
        font=font_title,
    )
    draw.text(
        (pad_x, 42),
        f"YOLO Status: {yolo_status}   |   SAHI Status: {sahi_status}",
        fill="#334155",
        font=font_sub,
    )
    draw.text(
        (pad_x, 68),
        f"Conclusion: {conclusion}",
        fill="#0f172a",
        font=font_sub,
    )

    # 3 Panels
    p1 = draw_boxes_on_panel(orig_img, yolo_boxes, panel_w, panel_h)
    p2 = draw_boxes_on_panel(orig_img, sahi_boxes, panel_w, panel_h)
    p3 = draw_boxes_on_panel(orig_img, final_boxes, panel_w, panel_h)
    if key_box is not None:
        add_zoom_inset(p3, orig_img, key_box, panel_w, panel_h, font_small)

    panels = [
        (f"1. Original / YOLO Baseline ({len(yolo_boxes)} boxes)", p1),
        (f"2. SAHI Detection IoA-Cleaned ({len(sahi_boxes)} boxes)", p2),
        (f"3. Verified Result + Zoom Crop ({len(final_boxes)} boxes)", p3),
    ]
    y_title = header_h + 2
    y_img = header_h + panel_title_h
    for col_idx, (title, p_img) in enumerate(panels):
        px = pad_x + col_idx * (panel_w + gap)
        draw.text((px, y_title), title, fill="#0f172a", font=font_panel)
        canvas.paste(p_img, (px, y_img))
        draw.rectangle([px, y_img, px + panel_w, y_img + panel_h], outline="#cbd5e1", width=2)

    # Bottom Legend
    y_leg = y_img + panel_h + 14
    legend_items = [
        ("YOLO_PERSON", "#3b82f6"),
        ("SAHI_PERSON", "#f59e0b"),
        ("DETECTED_PERSON", "#22c55e"),
        ("RECOVERED_SMALL_PERSON", "#3b82f6"),
        ("UNRECOVERED_SMALL_PERSON", "#ef4444"),
        ("AUXILIARY_FALSE_POSITIVE", "#f59e0b"),
    ]
    lx = pad_x
    for label, color in legend_items:
        draw.rectangle([lx, y_leg + 2, lx + 16, y_leg + 18], fill=color, outline="#0f172a", width=1)
        draw.text((lx + 22, y_leg), label, fill="#334155", font=font_small)
        lx += 22 + len(label) * 8 + 26

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def generate_bao_fn_checklist(task_d_xml: Path, out_csv: Path) -> int:
    """Generate Bao's FN review checklist CSV from task_d_fn_review.xml (all PENDING)."""
    root = ET.parse(task_d_xml).getroot()
    rows: list[list[str]] = []
    for img_el in root.findall("image"):
        image_id = img_el.attrib["id"]
        frame_id = img_el.attrib["name"]
        for box_el in img_el.findall("box"):
            attrs = {
                a.attrib["name"]: (a.text or "").strip()
                for a in box_el.findall("attribute")
            }
            recovery_status = attrs.get("recovery_status", "UNRECOVERED")
            sahi_recovered = "yes" if recovery_status == "RECOVERED" else "no"
            rows.append(
                [
                    image_id,
                    frame_id,
                    attrs.get("source_annotation_id", ""),
                    attrs.get("height_px", ""),
                    "yes",
                    sahi_recovered,
                    recovery_status,
                    "PENDING",
                    "Bao",
                    "",
                ]
            )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "image_id",
                "frame_id",
                "annotation_id",
                "bbox_height",
                "target_missed",
                "sahi_recovered",
                "automated_result",
                "human_review_status",
                "reviewer",
                "comment",
            ]
        )
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate CVAT 3-column demo PNGs and Bao FN review checklist.")
    parser.add_argument("--shortlist", type=Path, default=DEFAULT_SHORTLIST_JSON)
    parser.add_argument("--task-b", type=Path, default=DEFAULT_TASK_B_XML)
    parser.add_argument("--task-c", type=Path, default=DEFAULT_TASK_C_XML)
    parser.add_argument("--task-d", type=Path, default=DEFAULT_TASK_D_XML)
    parser.add_argument("--task-e", type=Path, default=DEFAULT_TASK_E_XML)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_CSV)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--checklist", type=Path, default=DEFAULT_CHECKLIST_CSV)
    args = parser.parse_args()

    share_map = load_manifest_share_map(args.manifest)
    shortlist = json.loads(args.shortlist.read_text(encoding="utf-8"))
    frames = shortlist["frames"]

    yolo_by_img = parse_cvat_boxes(args.task_b)
    sahi_by_img = parse_cvat_boxes(args.task_c)
    final_by_img = parse_cvat_boxes(args.task_e)

    rendered = 0
    for idx, frame in enumerate(frames, start=1):
        fname = frame["file_name"]
        manifest_share = share_map.get(fname, "")
        if frame.get("share_allowed") != "yes" or manifest_share != "yes":
            raise ValueError(f"Frame {fname} is not share_allowed=yes in manifest/shortlist!")
        img_path = args.images_dir / fname
        if not img_path.exists():
            raise FileNotFoundError(f"Missing image: {img_path}")
        img_id = int(frame["image_id"])
        with Image.open(img_path) as orig_img:
            out_png = args.out_dir / f"{idx:02d}_{img_id}_{frame['category']}.png"
            render_three_column_png(
                idx=idx,
                frame=frame,
                orig_img=orig_img,
                yolo_boxes=yolo_by_img.get(img_id, []),
                sahi_boxes=sahi_by_img.get(img_id, []),
                final_boxes=final_by_img.get(img_id, []),
                out_path=out_png,
            )
            rendered += 1

    checklist_rows = generate_bao_fn_checklist(args.task_d, args.checklist)
    print(f"Rendered 3-column PNGs: {rendered} -> {args.out_dir}")
    print(f"Generated checklist rows: {checklist_rows} -> {args.checklist}")


if __name__ == "__main__":
    main()

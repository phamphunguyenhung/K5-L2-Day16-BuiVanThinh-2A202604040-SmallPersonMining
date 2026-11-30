# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A03-A04
# @created: 2026-11-30
# @expires: never
"""Unit tests and visualization generator for Protocol V2 matching engine."""

from __future__ import annotations

import math
from pathlib import Path
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt

from src.protocol.matching import (
    classify_height_bin,
    compute_iou_xywh,
    compute_iou_xyxy,
    evaluate_image_matching,
    is_valid_bbox_xywh,
    match_greedy_conf,
    match_hungarian,
)

ROOT = Path(__file__).resolve().parent.parent
CHARTS_DIR = ROOT / "evidence" / "charts" / "matching_cases"


def _render_case_png(
    filename: str,
    title: str,
    gt_annotations: list[dict],
    pred_detections: list[dict],
    subtitle: str,
) -> Path:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=130)
    ax.set_xlim(0, 120)
    ax.set_ylim(100, 0)
    ax.set_aspect("equal")
    ax.set_facecolor("#F8FAFC")
    ax.grid(True, linestyle="--", alpha=0.35, color="#CBD5E1")

    for i, gt in enumerate(gt_annotations):
        bbox = gt.get("bbox", [])
        if not is_valid_bbox_xywh(bbox):
            continue
        x, y, w, h = bbox
        is_crowd = int(gt.get("iscrowd", 0)) == 1
        color = "#F59E0B" if is_crowd else "#16A34A"
        ls = "--" if is_crowd else "-"
        rect = patches.Rectangle((x, y), w, h, linewidth=2.0, edgecolor=color, facecolor="none", linestyle=ls)
        ax.add_patch(rect)
        label = f"GT{i}" + (" (crowd)" if is_crowd else f" h={h:.0f}")
        ax.text(x, max(2, y - 2), label, fontsize=7.5, color=color, fontweight="bold")

    for j, pred in enumerate(pred_detections):
        bbox = pred.get("bbox", [])
        if not is_valid_bbox_xywh(bbox):
            continue
        x, y, w, h = bbox
        conf = pred.get("conf", 0.0)
        color = "#2563EB" if conf + 1e-12 >= 0.30 else "#94A3B8"
        rect = patches.Rectangle((x, y), w, h, linewidth=1.6, edgecolor=color, facecolor="none", linestyle=":")
        ax.add_patch(rect)
        ax.text(x + w + 1, y + h, f"P{j}({conf:.2f})", fontsize=7.5, color=color)

    ax.set_title(f"{title}\n{subtitle}", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax.set_xlabel("x (px)", fontsize=8)
    ax.set_ylabel("y (px)", fontsize=8)
    out_path = CHARTS_DIR / filename
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


class TestMatchingV2EdgeCases(unittest.TestCase):
    def test_01_two_close_persons(self) -> None:
        gts = [
            {"bbox": [10.0, 20.0, 12.0, 24.0], "iscrowd": 0},
            {"bbox": [24.0, 20.0, 12.0, 24.0], "iscrowd": 0},
        ]
        preds = [
            {"bbox": [10.0, 20.0, 12.0, 24.0], "conf": 0.90},
            {"bbox": [24.0, 20.0, 12.0, 24.0], "conf": 0.80},
        ]
        ev = evaluate_image_matching(gts, preds)
        self.assertEqual(ev.tp, 2)
        self.assertEqual(ev.fp, 0)
        self.assertEqual(ev.fn, 0)
        self.assertEqual(ev.small_tp, 2)
        out = _render_case_png("case_01_two_close_persons.png", "Case 01: Two Close Persons", gts, preds, "TP=2, FP=0, FN=0")
        self.assertTrue(out.exists())

    def test_02_two_preds_for_one_person(self) -> None:
        gts = [{"bbox": [20.0, 20.0, 14.0, 26.0], "iscrowd": 0}]
        preds = [
            {"bbox": [20.0, 20.0, 14.0, 26.0], "conf": 0.65},
            {"bbox": [20.0, 20.0, 14.0, 26.0], "conf": 0.88},
        ]
        ev = evaluate_image_matching(gts, preds, policy="greedy_conf")
        self.assertEqual(ev.tp, 1)
        self.assertEqual(ev.fp, 1)
        self.assertEqual(ev.fn, 0)
        self.assertEqual(ev.match_result.matches[0].pred_idx, 1)
        out = _render_case_png("case_02_two_preds_one_person.png", "Case 02: Two Preds for 1 Person", gts, preds, "Highest conf (P1=0.88) wins; TP=1, FP=1")
        self.assertTrue(out.exists())

    def test_03_overlapping_small_persons(self) -> None:
        gts = [
            {"bbox": [20.0, 20.0, 12.0, 22.0], "iscrowd": 0},
            {"bbox": [25.0, 22.0, 12.0, 22.0], "iscrowd": 0},
        ]
        preds = [
            {"bbox": [20.0, 20.0, 12.0, 22.0], "conf": 0.85},
            {"bbox": [25.0, 22.0, 12.0, 22.0], "conf": 0.72},
        ]
        ev_greedy = evaluate_image_matching(gts, preds, policy="greedy_conf")
        ev_hung = evaluate_image_matching(gts, preds, policy="hungarian")
        self.assertEqual(ev_greedy.small_tp, 2)
        self.assertEqual(ev_hung.small_tp, 2)
        out = _render_case_png("case_03_overlapping_small_persons.png", "Case 03: Overlapping Small Persons", gts, preds, "Both matched 1-to-1; small_TP=2")
        self.assertTrue(out.exists())

    def test_04_one_to_two_px_offset(self) -> None:
        gts = [{"bbox": [30.0, 30.0, 12.0, 20.0], "iscrowd": 0}]
        preds = [{"bbox": [31.0, 32.0, 12.0, 20.0], "conf": 0.75}]
        iou = compute_iou_xywh(gts[0]["bbox"], preds[0]["bbox"])
        self.assertGreater(iou, 0.50)
        ev = evaluate_image_matching(gts, preds)
        self.assertEqual(ev.tp, 1)
        self.assertEqual(ev.small_fn, 0)
        out = _render_case_png("case_04_one_two_px_offset.png", "Case 04: 1-2 px Offset", gts, preds, f"IoU={iou:.3f} >= 0.50 -> TP=1")
        self.assertTrue(out.exists())

    def test_05_exact_conf_030(self) -> None:
        gts = [{"bbox": [40.0, 30.0, 12.0, 20.0], "iscrowd": 0}]
        preds = [
            {"bbox": [40.0, 30.0, 12.0, 20.0], "conf": 0.30},
            {"bbox": [70.0, 30.0, 12.0, 20.0], "conf": 0.2999},
        ]
        ev = evaluate_image_matching(gts, preds, conf_thresh=0.30)
        self.assertEqual(ev.tp, 1)
        self.assertEqual(ev.fp, 0)
        self.assertEqual(ev.match_result.filtered_pred_indices, [1])
        out = _render_case_png("case_05_exact_conf_030.png", "Case 05: Exact conf=0.30 Boundary", gts, preds, "conf=0.30 kept (TP=1); 0.2999 filtered")
        self.assertTrue(out.exists())

    def test_06_exact_iou_050(self) -> None:
        # GT [20, 20, 12, 20] area=240; Pred [24, 20, 12, 20] inter=8*20=160, union=240+240-160=320 => IoU = 0.50 exactly
        gts = [{"bbox": [20.0, 20.0, 12.0, 20.0], "iscrowd": 0}]
        preds = [{"bbox": [24.0, 20.0, 12.0, 20.0], "conf": 0.80}]
        iou = compute_iou_xywh(gts[0]["bbox"], preds[0]["bbox"])
        self.assertAlmostEqual(iou, 0.50, places=9)
        ev = evaluate_image_matching(gts, preds, iou_thresh=0.50)
        self.assertEqual(ev.tp, 1)
        self.assertEqual(ev.fn, 0)
        out = _render_case_png("case_06_exact_iou_050.png", "Case 06: Exact IoU=0.50 Boundary", gts, preds, "IoU=0.500 >= 0.50 -> TP=1")
        self.assertTrue(out.exists())

    def test_07_no_preds(self) -> None:
        gts = [
            {"bbox": [15.0, 25.0, 10.0, 18.0], "iscrowd": 0},
            {"bbox": [45.0, 25.0, 12.0, 26.0], "iscrowd": 0},
        ]
        preds: list[dict] = []
        ev = evaluate_image_matching(gts, preds)
        self.assertEqual(ev.tp, 0)
        self.assertEqual(ev.fp, 0)
        self.assertEqual(ev.fn, 2)
        self.assertEqual(ev.small_fn, 2)
        out = _render_case_png("case_07_no_preds.png", "Case 07: No Predictions", gts, preds, "TP=0, FP=0, FN=2")
        self.assertTrue(out.exists())

    def test_08_no_gt(self) -> None:
        gts: list[dict] = []
        preds = [{"bbox": [35.0, 30.0, 14.0, 24.0], "conf": 0.65}]
        ev = evaluate_image_matching(gts, preds)
        self.assertEqual(ev.tp, 0)
        self.assertEqual(ev.fp, 1)
        self.assertEqual(ev.fn, 0)
        self.assertEqual(ev.small_total, 0)
        out = _render_case_png("case_08_no_gt.png", "Case 08: No Ground Truth", gts, preds, "TP=0, FP=1, FN=0")
        self.assertTrue(out.exists())

    def test_09_crowd_annotation_iscrowd_1(self) -> None:
        gts = [
            {"bbox": [15.0, 20.0, 30.0, 25.0], "iscrowd": 1},
            {"bbox": [65.0, 20.0, 10.0, 20.0], "iscrowd": 0},
        ]
        preds = [{"bbox": [65.0, 20.0, 10.0, 20.0], "conf": 0.70}]
        ev = evaluate_image_matching(gts, preds)
        self.assertEqual(ev.ignored_crowd_count, 1)
        self.assertEqual(ev.total_valid_gt, 1)
        self.assertEqual(ev.tp, 1)
        self.assertEqual(ev.fn, 0)
        out = _render_case_png("case_09_crowd_iscrowd_1.png", "Case 09: Crowd Annotation (iscrowd=1)", gts, preds, "Crowd ignored; valid GT matched -> TP=1")
        self.assertTrue(out.exists())

    def test_10_invalid_bbox(self) -> None:
        gts = [
            {"bbox": [10.0, 10.0, 0.0, 20.0], "iscrowd": 0},
            {"bbox": [10.0, 10.0, 15.0, -5.0], "iscrowd": 0},
            {"bbox": [10.0, 10.0, math.nan, 20.0], "iscrowd": 0},
            {"bbox": [50.0, 30.0, 12.0, 22.0], "iscrowd": 0},
        ]
        preds = [
            {"bbox": [50.0, 30.0, 12.0, 22.0], "conf": 0.80},
            {"bbox": [20.0, 20.0, -4.0, 10.0], "conf": 0.90},
        ]
        ev = evaluate_image_matching(gts, preds)
        self.assertEqual(ev.invalid_gt_bbox_count, 3)
        self.assertEqual(ev.invalid_pred_bbox_count, 1)
        self.assertEqual(ev.total_valid_gt, 1)
        self.assertEqual(ev.tp, 1)
        out = _render_case_png("case_10_invalid_bbox.png", "Case 10: Invalid BBox Filtered", gts, preds, "3 invalid GTs & 1 invalid pred skipped; TP=1")
        self.assertTrue(out.exists())

    def test_match_all_persons_before_height_filter(self) -> None:
        # GT0 is medium (h=40), GT1 is small (h=20)
        # Single pred matches GT0 (IoU > 0.5); must NOT be reused for GT1
        gts = [
            {"bbox": [20.0, 20.0, 20.0, 40.0], "iscrowd": 0},
            {"bbox": [24.0, 25.0, 14.0, 20.0], "iscrowd": 0},
        ]
        preds = [{"bbox": [20.0, 20.0, 20.0, 40.0], "conf": 0.95}]
        ev = evaluate_image_matching(gts, preds)
        self.assertEqual(ev.tp, 1)
        self.assertEqual(ev.small_total, 1)
        self.assertEqual(ev.small_tp, 0)
        self.assertEqual(ev.small_fn, 1)

    def test_height_bins_and_iou_helpers(self) -> None:
        self.assertEqual(classify_height_bin(4.0), "ultra_tiny")
        self.assertEqual(classify_height_bin(8.0), "tiny")
        self.assertEqual(classify_height_bin(16.0), "small")
        self.assertEqual(classify_height_bin(24.0), "upper_small")
        self.assertEqual(classify_height_bin(32.0), "medium")
        self.assertEqual(classify_height_bin(64.0), "large")
        with self.assertRaises(ValueError):
            classify_height_bin(0.0)
        self.assertAlmostEqual(compute_iou_xyxy([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(compute_iou_xyxy([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)

        # Verify Hungarian vs Greedy when IoU matrix favors global assignment
        gts = [[0, 0, 10, 10], [0, 0, 10, 10]]
        preds = [
            {"bbox": [0, 0, 10, 10], "conf": 0.90},
            {"bbox": [1, 0, 10, 10], "conf": 0.50},
        ]
        res_h = match_hungarian(gts, preds)
        res_g = match_greedy_conf(gts, preds)
        self.assertEqual(res_h.tp, 2)
        self.assertEqual(res_g.tp, 2)


if __name__ == "__main__":
    unittest.main()

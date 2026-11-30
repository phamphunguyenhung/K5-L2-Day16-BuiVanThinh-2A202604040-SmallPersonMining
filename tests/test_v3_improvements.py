# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: R03-R05
# @created: 2026-11-30
# @expires: never
"""Unit tests for R03 (WBF, sliver filter, IoA suppression) and R05 (crowd-proxy damping)."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.methods.v3_postproc import (
    apply_wbf_and_ioa_filter,
    build_crowd_proxy_mask,
    compute_crowd_damped_score,
    is_extreme_sliver,
    weighted_boxes_fusion_sahi,
)


class TestV3Improvements(unittest.TestCase):
    def test_wbf_coordinate_averaging(self) -> None:
        """Overlapping SAHI boxes (IoU >= 0.50) are fused by confidence-weighted average."""
        sahi_dets = [
            {"bbox": [100.0, 100.0, 12.0, 24.0], "conf": 0.80},
            {"bbox": [102.0, 102.0, 12.0, 24.0], "conf": 0.40},
        ]
        fused = weighted_boxes_fusion_sahi(sahi_dets, iou_thresh=0.50, ioa_thresh=0.50)
        self.assertEqual(len(fused), 1)
        expected_x = (100.0 * 0.80 + 102.0 * 0.40) / 1.20
        expected_y = (100.0 * 0.80 + 102.0 * 0.40) / 1.20
        self.assertAlmostEqual(fused[0]["bbox"][0], expected_x, places=6)
        self.assertAlmostEqual(fused[0]["bbox"][1], expected_y, places=6)
        self.assertAlmostEqual(fused[0]["bbox"][2], 12.0, places=6)
        self.assertAlmostEqual(fused[0]["bbox"][3], 24.0, places=6)
        self.assertAlmostEqual(fused[0]["conf"], 0.80, places=6)
        self.assertEqual(fused[0]["cluster_count"], 2)

    def test_sliver_filtering(self) -> None:
        """Extreme slivers (w/h > 2.0 or h/w > 5.5 with min(w,h) < 4.0) are dropped for h < 32."""
        self.assertTrue(is_extreme_sliver([0.0, 0.0, 25.0, 10.0]))  # w/h = 2.5 > 2.0
        self.assertTrue(is_extreme_sliver([0.0, 0.0, 3.0, 20.0]))   # h/w = 6.67 > 5.5 and min=3 < 4
        self.assertFalse(is_extreme_sliver([0.0, 0.0, 10.0, 24.0]))  # normal small person
        self.assertFalse(is_extreme_sliver([0.0, 0.0, 80.0, 35.0]))  # h >= 32 not small sliver

        sahi_dets = [
            {"bbox": [10.0, 10.0, 25.0, 10.0], "conf": 0.70},  # horizontal sliver -> drop
            {"bbox": [50.0, 50.0, 3.0, 20.0], "conf": 0.65},   # vertical thin sliver -> drop
            {"bbox": [90.0, 90.0, 10.0, 24.0], "conf": 0.60},  # valid small person -> keep
        ]
        cleaned = apply_wbf_and_ioa_filter(sahi_dets, base_detections=[])
        self.assertEqual(len(cleaned), 1)
        self.assertAlmostEqual(cleaned[0]["conf"], 0.60, places=6)

    def test_ioa_suppression_against_yolo(self) -> None:
        """Small SAHI box inside a larger YOLO box (IoU < 0.50, IoA >= 0.50) is suppressed."""
        yolo_dets = [
            {"bbox": [100.0, 100.0, 40.0, 100.0], "conf": 0.85},  # area = 4000
        ]
        sahi_dets = [
            {"bbox": [105.0, 105.0, 12.0, 24.0], "conf": 0.75},   # inside YOLO: IoU=0.072, IoA=1.0 -> drop
            {"bbox": [300.0, 300.0, 12.0, 24.0], "conf": 0.55},   # isolated -> keep
        ]
        cleaned = apply_wbf_and_ioa_filter(sahi_dets, yolo_dets, iou_thresh=0.50, ioa_thresh=0.50)
        self.assertEqual(len(cleaned), 1)
        self.assertAlmostEqual(cleaned[0]["bbox"][0], 300.0, places=6)

    def test_crowd_proxy_damping(self) -> None:
        """Spatial clusters of >= 5 small boxes within 96px are damped sublinearly."""
        # Cluster of 6 small boxes spaced 20px apart (all within 96px)
        crowd_boxes = [
            {"bbox": [10.0 + i * 20.0, 10.0, 10.0, 20.0], "conf": 0.50}
            for i in range(6)
        ]
        # 1 isolated small box far away (> 96px)
        isolated_box = {"bbox": [500.0, 500.0, 10.0, 20.0], "conf": 0.50}

        all_boxes = crowd_boxes + [isolated_box]
        mask, sizes = build_crowd_proxy_mask(all_boxes, max_dist_px=96.0, min_cluster_size=5)
        self.assertEqual(mask, [True] * 6 + [False])
        self.assertEqual(sizes, [6] * 6 + [1])

        expected_weight = 1.0 / (1.0 + math.log(1.0 + 6.0))
        expected_score = 6 * 0.50 * expected_weight + 1 * 0.50 * 1.0
        actual_score = compute_crowd_damped_score(all_boxes, max_dist_px=96.0, min_cluster_size=5)
        self.assertAlmostEqual(actual_score, expected_score, places=6)

        # Verify raw S02 (3.50) is damped below raw sum
        self.assertLess(actual_score, 3.50)


if __name__ == "__main__":
    unittest.main()

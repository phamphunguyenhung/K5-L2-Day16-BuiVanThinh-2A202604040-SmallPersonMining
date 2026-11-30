# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A03-A04
# @created: 2026-11-30
# @expires: never
"""Unit tests for Protocol V2 M38-style Metric Framework."""

from __future__ import annotations

import math
import unittest

from src.metrics.evaluator import (
    compute_ap_ranking,
    compute_delta_yield,
    compute_fn_recovery_rate,
    compute_lift_at_k,
    compute_per_height_bin_fn_rate,
    compute_recovery_f1,
    compute_recovery_precision,
    compute_small_person_fn_rate,
    compute_small_person_recall,
    compute_spearman_rho,
    compute_yield_at_k,
    evaluate_annotation_efficiency,
    evaluate_efficiency,
    evaluate_image_mining,
    evaluate_method,
    evaluate_object_detection_and_recovery,
)


class TestMetricsV2(unittest.TestCase):
    def test_image_level_mining_metrics(self) -> None:
        flags = [1, 1, 0, 1, 0, 0, 1, 0, 0, 0]
        self.assertAlmostEqual(compute_yield_at_k(flags, 5), 0.6)
        self.assertAlmostEqual(compute_yield_at_k(flags, 10), 0.4)
        self.assertAlmostEqual(compute_delta_yield(0.6, 0.4), 0.2)
        self.assertAlmostEqual(compute_lift_at_k(0.6, 0.4), 1.5)
        self.assertEqual(compute_lift_at_k(0.6, 0.0), 0.0)

        # AP: ranks 1 (1/1=1.0), 2 (2/2=1.0), 4 (3/4=0.75), 7 (4/7=0.57142857)
        expected_ap = (1.0 + 1.0 + 0.75 + 4.0 / 7.0) / 4.0
        self.assertAlmostEqual(compute_ap_ranking(flags), expected_ap, places=6)
        self.assertEqual(compute_ap_ranking([0, 0, 0]), 0.0)

        rho = compute_spearman_rho([0.9, 0.8, 0.5, 0.2], [3, 2, 1, 0])
        self.assertAlmostEqual(rho, 1.0, places=6)
        self.assertEqual(compute_spearman_rho([1.0, 1.0, 1.0], [1, 2, 3]), 0.0)

    def test_evaluate_image_mining_budgets(self) -> None:
        records = [
            {"score": 0.9 - i * 0.02, "fn_count": (1 if i % 2 == 0 else 0)}
            for i in range(30)
        ]
        res = evaluate_image_mining(
            records,
            budgets=[5, 10, 20, 30],
            baseline_yields={5: 0.4, 10: 0.4, 20: 0.4, 30: 0.4},
        )
        self.assertAlmostEqual(res["yield_at_k"][5], 0.6)
        self.assertAlmostEqual(res["yield_at_k"][10], 0.5)
        self.assertAlmostEqual(res["yield_at_k"][30], 0.5)
        self.assertAlmostEqual(res["delta_yield_at_k"][5], 0.2)
        self.assertAlmostEqual(res["lift_at_k"][10], 1.0)

    def test_object_level_detection_and_recovery(self) -> None:
        self.assertAlmostEqual(compute_small_person_recall(30, 70), 0.30)
        self.assertAlmostEqual(compute_small_person_fn_rate(30, 70), 0.70)
        self.assertAlmostEqual(compute_fn_recovery_rate(35, 70), 0.50)
        self.assertAlmostEqual(compute_recovery_precision(35, 15), 0.70)
        expected_f1 = 2 * 0.70 * 0.50 / (0.70 + 0.50)
        self.assertAlmostEqual(compute_recovery_f1(0.70, 0.50), expected_f1)
        self.assertEqual(compute_recovery_f1(0.0, 0.0), 0.0)

        bin_rates = compute_per_height_bin_fn_rate(
            {
                "ultra_tiny": {"total": 10, "fn": 9},
                "tiny": {"total": 20, "fn": 10},
                "small": {"total": 0, "fn": 0},
            }
        )
        self.assertAlmostEqual(bin_rates["ultra_tiny"], 0.9)
        self.assertAlmostEqual(bin_rates["tiny"], 0.5)
        self.assertEqual(bin_rates["small"], 0.0)
        self.assertEqual(bin_rates["large"], 0.0)

        obj = evaluate_object_detection_and_recovery(
            tp_small=30,
            fn_small=70,
            recovered_fn_small=35,
            recovery_fp=15,
            bin_counts={"ultra_tiny": {"total": 10, "fn": 9}},
        )
        self.assertAlmostEqual(obj["recovery_f1"], expected_f1)
        self.assertAlmostEqual(obj["per_height_bin_fn_rate"]["ultra_tiny"], 0.9)

    def test_efficiency_metrics(self) -> None:
        eff = evaluate_efficiency(
            latencies_ms=[10.0, 20.0, 30.0, 40.0, 50.0],
            total_s=0.25,
            peak_vram_mb=512.0,
            forward_passes=25,
            tiles=20,
        )
        self.assertAlmostEqual(eff["p50_ms"], 30.0)
        self.assertAlmostEqual(eff["p95_ms"], 48.0)
        self.assertAlmostEqual(eff["throughput_ips"], 20.0)
        self.assertAlmostEqual(eff["total_s"], 0.25)
        self.assertEqual(eff["peak_vram_mb"], 512.0)
        self.assertEqual(eff["forward_passes"], 25)
        self.assertEqual(eff["tiles"], 20)

    def test_annotation_efficiency_metrics(self) -> None:
        records = [{"score": 1.0 - i * 0.01, "fn_count": 2 if i < 15 else 0} for i in range(30)]
        ann = evaluate_annotation_efficiency(records, budget=30, review_sec_per_image=45.0)
        self.assertEqual(ann["confirmed_fn_images"], 15)
        self.assertEqual(ann["confirmed_fn_boxes"], 30)
        self.assertAlmostEqual(ann["confirmed_fn_images_per_30"], 15.0)
        self.assertAlmostEqual(ann["confirmed_fn_boxes_per_30"], 30.0)
        self.assertAlmostEqual(ann["images_per_discovery"], 2.0)
        self.assertAlmostEqual(ann["review_hours"], 30 * 45.0 / 3600.0)
        self.assertAlmostEqual(ann["verified_discoveries_per_hour"], 15.0 / (30 * 45.0 / 3600.0))

        zero_records = [{"score": 0.5, "fn_count": 0} for _ in range(10)]
        ann_zero = evaluate_annotation_efficiency(zero_records, budget=10, review_sec_per_image=45.0)
        self.assertTrue(math.isinf(ann_zero["images_per_discovery"]))
        self.assertEqual(ann_zero["verified_discoveries_per_hour"], 0.0)

    def test_evaluate_method_bundle(self) -> None:
        records = [{"score": 1.0 - i * 0.01, "fn_count": 1 if i < 10 else 0} for i in range(30)]
        bundle = evaluate_method(
            "M04",
            records,
            tp_small=40,
            fn_small=60,
            recovered_fn_small=24,
            recovery_fp=6,
            latencies_ms=[12.0] * 30,
            total_s=0.36,
            peak_vram_mb=420.0,
            forward_passes=120,
            tiles=90,
        )
        self.assertEqual(bundle["method_id"], "M04")
        self.assertIn("image_mining", bundle)
        self.assertIn("object_detection_recovery", bundle)
        self.assertIn("efficiency", bundle)
        self.assertIn("annotation_efficiency", bundle)


if __name__ == "__main__":
    unittest.main()

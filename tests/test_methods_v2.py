# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A05-A06
# @created: 2026-11-30
# @expires: never
"""Unit & integration tests for Protocol V2 Method Tournament (M00-M07, S01-S07)."""

from __future__ import annotations

from pathlib import Path
import unittest

from src.methods.tournament import (
    SAHI_CONFIG_NAMES,
    assert_dev_only_path,
    compute_mining_scores,
    compute_pareto_frontier,
    run_dev_tournament,
    select_adaptive_tile,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestMethodsV2(unittest.TestCase):
    def test_anti_leakage_guard(self) -> None:
        with self.assertRaises(PermissionError):
            assert_dev_only_path(REPO_ROOT / "data/public_pool/images")
        with self.assertRaises(PermissionError):
            assert_dev_only_path(REPO_ROOT / "data/private_gt/annotations.json")
        # DEV path should pass
        assert_dev_only_path(REPO_ROOT / "data/dev/annotations_dev.json")

    def test_select_adaptive_tile(self) -> None:
        self.assertEqual(select_adaptive_tile(300, 400), 160)   # 150 -> clip 160
        self.assertEqual(select_adaptive_tile(426, 640), 224)   # 213 -> closest 224
        self.assertEqual(select_adaptive_tile(480, 640), 224)   # 240 -> tie 224/256, smaller wins
        self.assertEqual(select_adaptive_tile(500, 640), 256)   # 250 -> 256
        self.assertEqual(select_adaptive_tile(640, 640), 320)   # 320 -> 320
        self.assertEqual(select_adaptive_tile(1200, 1000), 480) # 500 -> clip 480

    def test_compute_mining_scores(self) -> None:
        base_preds = [
            {"bbox": [10.0, 10.0, 40.0, 80.0], "conf": 0.90, "height_px": 80.0},
            {"bbox": [100.0, 100.0, 12.0, 20.0], "conf": 0.60, "height_px": 20.0},
        ]
        aux_preds = [
            # Matches base[1] -> should be ignored
            {"bbox": [100.0, 100.0, 12.0, 20.0], "conf": 0.70, "height_px": 20.0},
            # Unmatched small person
            {"bbox": [200.0, 200.0, 10.0, 18.0], "conf": 0.45, "height_px": 18.0},
            # Unmatched small person
            {"bbox": [300.0, 200.0, 10.0, 24.0], "conf": 0.35, "height_px": 24.0},
            # Unmatched large person -> excluded from S01-S03
            {"bbox": [400.0, 200.0, 30.0, 60.0], "conf": 0.80, "height_px": 60.0},
        ]
        lowconf_preds = [
            {"bbox": [10.0, 10.0, 40.0, 80.0], "conf": 0.90, "height_px": 80.0},
            {"bbox": [200.0, 200.0, 10.0, 18.0], "conf": 0.15, "height_px": 18.0},
            {"bbox": [250.0, 200.0, 10.0, 18.0], "conf": 0.08, "height_px": 18.0},
        ]
        res960 = [
            {"bbox": [200.0, 200.0, 10.0, 18.0], "conf": 0.50, "height_px": 18.0},
        ]
        scores = compute_mining_scores(base_preds, aux_preds, lowconf_preds, res960_preds=res960)
        self.assertEqual(scores["S01"], 2.0)
        self.assertAlmostEqual(scores["S02"], 0.80)
        self.assertAlmostEqual(scores["S03"], 0.45)
        self.assertEqual(scores["S04"], 2.0)
        self.assertEqual(scores["S05"], 2.0)
        self.assertEqual(scores["S06"], 1.0)

    def test_compute_pareto_frontier(self) -> None:
        pts = [
            {"method_id": "A", "p50_ms": 10.0, "yield_at_10": 0.4},
            {"method_id": "B", "p50_ms": 20.0, "yield_at_10": 0.3},  # dominated by A
            {"method_id": "C", "p50_ms": 30.0, "yield_at_10": 0.6},
            {"method_id": "D", "p50_ms": 50.0, "yield_at_10": 0.5},  # dominated by C
        ]
        frontier = compute_pareto_frontier(pts, x_key="p50_ms", y_key="yield_at_10")
        self.assertEqual([p["method_id"] for p in frontier], ["A", "C"])

    def test_dev_tournament_end_to_end(self) -> None:
        report = run_dev_tournament(
            dev_ann_path=REPO_ROOT / "data/dev/annotations_dev.json",
            artifacts_dir=REPO_ROOT / "artifacts",
        )
        self.assertEqual(report["num_images"], 40)
        self.assertEqual(report["baseline_res_640"]["small_person_total"], 23)
        self.assertEqual(report["baseline_res_640"]["small_person_fn"], 18)
        self.assertEqual(report["baseline_res_640"]["fn_images"], 6)

        self.assertEqual(len(report["sahi_sensitivity"]), len(SAHI_CONFIG_NAMES))
        self.assertEqual(len(report["cascade_budgets"]), 4)

        by_id = {m["method_id"]: m for m in report["methods"]}
        for required_id in [
            "M00_Random",
            "M01_PersonDensity",
            "M02_LowConf_Small",
            "M03_MultiRes_960",
            "M03_MultiRes_1280",
            "M05_Adaptive_SAHI",
            "M06_Hybrid_Fusion",
            "M07_Cascade_B25",
            "M07_Cascade_B50",
            "M07_Cascade_B75",
            "M07_Cascade_B100",
        ]:
            self.assertIn(required_id, by_id)

        self.assertIn("M02_LowConf_Small", report["pareto"]["total_s_vs_ap_ranking"])
        self.assertGreater(by_id["M02_LowConf_Small"]["ap_ranking"], 0.80)
        self.assertAlmostEqual(by_id["M07_Cascade_B50"]["yield_at_10"], 0.60)
        self.assertGreater(by_id["M07_Cascade_B50"]["compute_reduction_pct"], 50.0)

        self.assertTrue((REPO_ROOT / "reports/v2_dev_tournament.json").exists())
        self.assertTrue((REPO_ROOT / "evidence/charts/mining_pareto.png").exists())
        self.assertTrue((REPO_ROOT / "evidence/charts/yield_vs_budget.png").exists())


if __name__ == "__main__":
    unittest.main()

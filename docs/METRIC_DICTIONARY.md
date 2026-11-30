---
status: ACTIVE_SSOT
ttl: permanent
owner: A03-A04
created: 2026-11-30
expires: never
---

# Protocol V2 Metric Dictionary (M38-Style Framework)

> **Scope:** Authoritative definition of all Dataset Quality Gate, Matching Engine, Image-Level Mining, Object-Level Detection & Recovery, Efficiency, and Annotation Efficiency metrics in `research/protocol-v2`.

---

## 1. Image-Level Mining Metrics

| Name | Formula | Numerator | Denominator | Unit | Applicability | Code function | Artifact |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Yield@K` | `TP_images@K / K` | Count of top-`K` ranked pool images with `>= 1` confirmed FN small person (`0 < h < 32` px, `iscrowd=0`) | Budget `K` (`5, 10, 20, 30`) | ratio `[0, 1]` | `M00..M07` on `pool` | `src.metrics.evaluator.compute_yield_at_k` | `reports/tournament_v2.json` |
| `Delta Yield` | `Yield@K(method) - Yield@K(baseline)` | `Yield@K(method) - Yield@K(M00)` | N/A (difference) | ratio `[-1, 1]` | `M01..M07` vs `M00` | `src.metrics.evaluator.compute_delta_yield` | `reports/tournament_v2.json` |
| `Lift@K` | `Yield@K / base_rate` | `Yield@K(method)` | `total_pool_fn_images / total_pool_images` | multiplier `>= 0` | `M00..M07` on `pool` | `src.metrics.evaluator.compute_lift_at_k` | `reports/tournament_v2.json` |
| `AP Ranking` | `(1 / R) * sum_{k=1..N} Precision@k * rel_k` | Sum of `Precision@k` at ranks where `rel_k = 1` | Total pool images with `>= 1` FN (`R`) | ratio `[0, 1]` | `M00..M07` full pool ranking | `src.metrics.evaluator.compute_ap_ranking` | `reports/tournament_v2.json` |
| `Spearman rho` | `spearmanr(scores, fn_counts)` | Covariance of rank(`score`) and rank(`fn_count`) | `std(rank(score)) * std(rank(fn_count))` | correlation `[-1, 1]` | `M00..M07` priority score calibration | `src.metrics.evaluator.compute_spearman_rho` | `reports/tournament_v2.json` |

---

## 2. Object-Level Detection & Recovery Metrics

> **Matching Rule:** All valid `person` (`iscrowd=0`, `w > 0, h > 0`) GTs are matched 1-to-1 against predictions (`conf >= 0.30`, `IoU >= 0.50`, policy `greedy_conf`) **before** filtering `0 < h < 32` px.

| Name | Formula | Numerator | Denominator | Unit | Applicability | Code function | Artifact |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Small Person Recall` | `TP_small / (TP_small + FN_small)` | Matched valid GT persons with `0 < h < 32` px | Total valid GT persons with `0 < h < 32` px | ratio `[0, 1]` | Detector & `M00..M07` | `src.metrics.evaluator.compute_small_person_recall` | `reports/matching_v2.json` |
| `Small Person FN Rate` | `FN_small / (TP_small + FN_small)` | Unmatched valid GT persons with `0 < h < 32` px | Total valid GT persons with `0 < h < 32` px | ratio `[0, 1]` | Detector & `M00..M07` | `src.metrics.evaluator.compute_small_person_fn_rate` | `reports/matching_v2.json` |
| `FN Recovery Rate` | `Recovered_FN_small / Total_FN_small` | Baseline small-person FNs matched by recovery method | Total baseline small-person FNs | ratio `[0, 1]` | Recovery methods (`M01..M07`) | `src.metrics.evaluator.compute_fn_recovery_rate` | `reports/recovery_v2.json` |
| `Recovery Precision` | `Recovered_FN_small / (Recovered_FN_small + Recovery_FP)` | Newly recovered small-person TPs | All newly proposed recovery detections | ratio `[0, 1]` | Recovery methods (`M01..M07`) | `src.metrics.evaluator.compute_recovery_precision` | `reports/recovery_v2.json` |
| `Recovery F1` | `2 * P * R / (P + R)` | `2 * Recovery_Precision * FN_Recovery_Rate` | `Recovery_Precision + FN_Recovery_Rate` | ratio `[0, 1]` | Recovery methods (`M01..M07`) | `src.metrics.evaluator.compute_recovery_f1` | `reports/recovery_v2.json` |
| `Per-height-bin FN Rate` | `FN_bin / Total_bin` | Unmatched valid GT persons in bin `b` | Total valid GT persons in bin `b` (`ultra_tiny [0,8)`, `tiny [8,16)`, `small [16,24)`, `upper_small [24,32)`, `medium [32,64)`, `large [64,inf)`) | ratio `[0, 1]` | All bins across `dev` & `pool` | `src.metrics.evaluator.compute_per_height_bin_fn_rate` | `reports/matching_v2.json` |

---

## 3. Efficiency Metrics

| Name | Formula | Numerator | Denominator | Unit | Applicability | Code function | Artifact |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `p50_ms` | `percentile(latencies_ms, 50)` | Median per-image latency | N/A | ms | All methods `M00..M07` | `src.metrics.evaluator.evaluate_efficiency` | `reports/efficiency_v2.json` |
| `p95_ms` | `percentile(latencies_ms, 95)` | 95th percentile per-image latency | N/A | ms | All methods `M00..M07` | `src.metrics.evaluator.evaluate_efficiency` | `reports/efficiency_v2.json` |
| `throughput_ips` | `num_images / total_s` | Total processed images | Total wall-clock seconds | images/sec | All methods `M00..M07` | `src.metrics.evaluator.evaluate_efficiency` | `reports/efficiency_v2.json` |
| `total_s` | Wall-clock duration | Total elapsed seconds | N/A | seconds | All methods `M00..M07` | `src.metrics.evaluator.evaluate_efficiency` | `reports/efficiency_v2.json` |
| `peak_vram_mb` | Max GPU memory allocated | Peak allocated VRAM | N/A | MB | GPU methods `M00..M07` | `src.metrics.evaluator.evaluate_efficiency` | `reports/efficiency_v2.json` |
| `forward_passes` | Count of model forward calls | Total forward invocations | N/A | count | All methods `M00..M07` | `src.metrics.evaluator.evaluate_efficiency` | `reports/efficiency_v2.json` |
| `tiles` | Count of SAHI/crop tiles | Total image tiles evaluated | N/A | count | Tiled/SAHI methods | `src.metrics.evaluator.evaluate_efficiency` | `reports/efficiency_v2.json` |

---

## 4. Annotation Efficiency Metrics

> **Assumptions:** `review_sec_per_image = 45` seconds per reviewed image (from `configs/protocol_v2.yaml`).

| Name | Formula | Numerator | Denominator | Unit | Applicability | Code function | Artifact |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `confirmed_fn_images_per_30` | `confirmed_fn_images * (30 / n_reviewed)` | Confirmed FN images in top-`K` scaled to 30 | `n_reviewed / 30` | images / 30 reviews | `M00..M07` at budget `K` | `src.metrics.evaluator.evaluate_annotation_efficiency` | `reports/annotation_eff_v2.json` |
| `confirmed_fn_boxes_per_30` | `confirmed_fn_boxes * (30 / n_reviewed)` | Confirmed FN small-person boxes in top-`K` scaled to 30 | `n_reviewed / 30` | boxes / 30 reviews | `M00..M07` at budget `K` | `src.metrics.evaluator.evaluate_annotation_efficiency` | `reports/annotation_eff_v2.json` |
| `images_per_discovery` | `n_reviewed / confirmed_fn_images` | Total reviewed images in budget | Confirmed FN images discovered | images / discovery | `M00..M07` (`inf` if 0 discoveries) | `src.metrics.evaluator.evaluate_annotation_efficiency` | `reports/annotation_eff_v2.json` |
| `review_hours` | `(n_reviewed * 45) / 3600` | Total review seconds | `3600` | hours | `M00..M07` human review cost | `src.metrics.evaluator.evaluate_annotation_efficiency` | `reports/annotation_eff_v2.json` |
| `verified_discoveries_per_hour` | `confirmed_fn_images / review_hours` | Confirmed FN images discovered | `review_hours` | discoveries / hour | `M00..M07` human-in-the-loop ROI | `src.metrics.evaluator.evaluate_annotation_efficiency` | `reports/annotation_eff_v2.json` |

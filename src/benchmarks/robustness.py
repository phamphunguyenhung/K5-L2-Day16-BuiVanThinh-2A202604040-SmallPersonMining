# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A07
# @created: 2026-11-30
# @expires: never
"""Statistical Robustness Analysis for Protocol V2 on 40 DEV images.

Strictly uses data/dev/annotations_dev.json and artifacts/v2_dev_*.json only.
Never accesses public_pool/ or private_gt/.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.metrics.evaluator import compute_yield_at_k  # noqa: E402
from src.mine import match_disagreements  # noqa: E402
from src.protocol.matching import (  # noqa: E402
    HEIGHT_BINS,
    HeightBinStats,
    evaluate_image_matching,
)

DEV_GT_PATH = REPO_ROOT / "data" / "dev" / "annotations_dev.json"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
OUT_JSON_PATH = REPO_ROOT / "reports" / "v2_dev_robustness.json"
OUT_CHART_PATH = REPO_ROOT / "evidence" / "charts" / "height_bin_fn_rate.png"

IOU_THRESH = 0.50
CONF_THRESH = 0.30
DISAGREEMENT_MATCH_IOU = 0.50
SMALL_MIN_H = 0.0
SMALL_MAX_H = 32.0
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 16


def assert_dev_only_path(path: Path) -> None:
    """Enforce strict anti-leakage guard: forbid public_pool/ or private_gt/."""
    normalized = str(path.resolve()).replace("\\", "/").lower()
    if "public_pool" in normalized or "private_gt" in normalized:
        raise PermissionError(f"ANTI-LEAKAGE VIOLATION: Forbidden path {path}")


def load_json_dev_only(path: Path) -> dict[str, Any]:
    """Load a JSON file after verifying it does not touch forbidden splits."""
    assert_dev_only_path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def normalize_detections_for_matching(detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize artifact detections to {bbox, conf} for src.protocol.matching."""
    normalized: list[dict[str, Any]] = []
    for det in detections:
        bbox = det.get("bbox_xywh") or det.get("bbox")
        conf = float(det.get("confidence", det.get("conf", det.get("score", 0.0))))
        if bbox is not None:
            normalized.append({"bbox": bbox, "conf": conf})
    return normalized


def compute_spearman_with_ties(scores: list[float], targets: list[float]) -> dict[str, float]:
    """Compute Spearman rank correlation with scipy tie-handling (average ranks)."""
    if len(scores) != len(targets) or len(scores) < 2:
        return {"rho": 0.0, "p_value": 1.0}
    s_arr = np.asarray(scores, dtype=np.float64)
    t_arr = np.asarray(targets, dtype=np.float64)
    if np.all(s_arr == s_arr[0]) or np.all(t_arr == t_arr[0]):
        return {"rho": 0.0, "p_value": 1.0}
    res = spearmanr(s_arr, t_arr)
    rho = float(res.statistic)
    pval = float(res.pvalue)
    if math.isnan(rho):
        rho = 0.0
    if math.isnan(pval):
        pval = 1.0
    return {"rho": rho, "p_value": pval}


def compute_signal_yield_at_k(
    image_ids: list[int],
    scores: list[float],
    fn_flags: list[bool],
    k: int = 10,
) -> float:
    """Rank images by (-score, image_id) and compute Yield@K."""
    order = sorted(range(len(image_ids)), key=lambda i: (-scores[i], image_ids[i]))
    ranked_flags = [fn_flags[i] for i in order]
    return compute_yield_at_k(ranked_flags, k=k)


def evaluate_matching_policies(
    gt_data: dict[str, Any],
    res640_data: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compare greedy_conf vs hungarian on 40 DEV images and compute height-bin FN rates."""
    anns_by_img: dict[int, list[dict[str, Any]]] = {int(img["id"]): [] for img in gt_data["images"]}
    for ann in gt_data["annotations"]:
        img_id = int(ann["image_id"])
        if img_id in anns_by_img:
            anns_by_img[img_id].append(ann)

    preds_by_img: dict[int, list[dict[str, Any]]] = {
        int(item["image_id"]): normalize_detections_for_matching(item.get("detections", []))
        for item in res640_data["images"]
    }

    policy_summaries: dict[str, Any] = {}
    per_image_greedy: list[dict[str, Any]] = []

    for policy in ("greedy_conf", "hungarian"):
        agg_bins: dict[str, HeightBinStats] = {name: HeightBinStats() for name, _, _ in HEIGHT_BINS}
        total_gt = 0
        total_tp = 0
        total_fp = 0
        total_fn = 0
        small_total = 0
        small_tp = 0
        small_fn = 0
        images_with_small_gt = 0
        images_with_small_fn = 0
        per_image_rows: list[dict[str, Any]] = []

        for img in sorted(gt_data["images"], key=lambda x: int(x["id"])):
            img_id = int(img["id"])
            ev = evaluate_image_matching(
                gt_annotations=anns_by_img.get(img_id, []),
                pred_detections=preds_by_img.get(img_id, []),
                conf_thresh=CONF_THRESH,
                iou_thresh=IOU_THRESH,
                policy=policy,
                person_category_id=1,
            )
            total_gt += ev.total_valid_gt
            total_tp += ev.tp
            total_fp += ev.fp
            total_fn += ev.fn
            small_total += ev.small_total
            small_tp += ev.small_tp
            small_fn += ev.small_fn
            if ev.small_total > 0:
                images_with_small_gt += 1
            if ev.small_fn > 0:
                images_with_small_fn += 1

            for bin_name, _, _ in HEIGHT_BINS:
                agg_bins[bin_name].total += ev.bin_stats[bin_name].total
                agg_bins[bin_name].tp += ev.bin_stats[bin_name].tp
                agg_bins[bin_name].fn += ev.bin_stats[bin_name].fn

            per_image_rows.append(
                {
                    "image_id": img_id,
                    "file_name": img.get("file_name", ""),
                    "total_valid_gt": ev.total_valid_gt,
                    "tp": ev.tp,
                    "fp": ev.fp,
                    "fn": ev.fn,
                    "small_total": ev.small_total,
                    "small_tp": ev.small_tp,
                    "small_fn": ev.small_fn,
                    "has_small_fn": ev.small_fn > 0,
                }
            )

        if policy == "greedy_conf":
            per_image_greedy = per_image_rows

        bin_summary = {}
        for bin_name, lo, hi in HEIGHT_BINS:
            st = agg_bins[bin_name]
            bin_summary[bin_name] = {
                "range_px": f"[{lo:g}, {'inf' if math.isinf(hi) else f'{hi:g}'})",
                "total": st.total,
                "tp": st.tp,
                "fn": st.fn,
                "fn_rate": round(st.fn_rate, 6),
                "recall": round(st.recall, 6),
            }

        policy_summaries[policy] = {
            "total_valid_gt": total_gt,
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
            "overall_recall": round(total_tp / total_gt, 6) if total_gt > 0 else 0.0,
            "overall_fn_rate": round(total_fn / total_gt, 6) if total_gt > 0 else 0.0,
            "small_total": small_total,
            "small_tp": small_tp,
            "small_fn": small_fn,
            "small_recall": round(small_tp / small_total, 6) if small_total > 0 else 0.0,
            "small_fn_rate": round(small_fn / small_total, 6) if small_total > 0 else 0.0,
            "images_with_small_gt": images_with_small_gt,
            "images_with_small_fn": images_with_small_fn,
            "height_bins": bin_summary,
        }

    # Check exact per-image agreement between greedy_conf and hungarian
    g = policy_summaries["greedy_conf"]
    h = policy_summaries["hungarian"]
    comparison = {
        "greedy_conf": g,
        "hungarian": h,
        "delta_hungarian_minus_greedy": {
            "tp": h["tp"] - g["tp"],
            "fp": h["fp"] - g["fp"],
            "fn": h["fn"] - g["fn"],
            "small_tp": h["small_tp"] - g["small_tp"],
            "small_fn": h["small_fn"] - g["small_fn"],
            "small_fn_rate": round(h["small_fn_rate"] - g["small_fn_rate"], 6),
        },
    }
    return comparison, per_image_greedy


def extract_signal_scores(res640_data: dict[str, Any]) -> dict[str, dict[int, float]]:
    """Extract image-level priority scores for all 7 signals on the 40 DEV images."""
    yolo_by_id: dict[int, list[dict[str, Any]]] = {
        int(item["image_id"]): item.get("detections", []) for item in res640_data["images"]
    }

    signals: dict[str, dict[int, float]] = {}

    # 1-3: SAHI signals (mining_score already computed vs res_640)
    sahi_files = {
        "sahi_t480": ARTIFACTS_DIR / "v2_dev_sahi_t480_o20_c25.json",
        "sahi_t256": ARTIFACTS_DIR / "v2_dev_sahi_t256_o20_c25.json",
        "sahi_t160": ARTIFACTS_DIR / "v2_dev_sahi_t160_o20_c25.json",
    }
    for name, path in sahi_files.items():
        payload = load_json_dev_only(path)
        signals[name] = {
            int(item["image_id"]): float(item.get("mining_score", 0.0))
            for item in payload["images"]
        }

    # 4-6: Full-image resolution / low-conf disagreement vs res_640
    det_files = {
        "res_960": ARTIFACTS_DIR / "v2_dev_res_960.json",
        "res_1280": ARTIFACTS_DIR / "v2_dev_res_1280.json",
        "lowconf_005": ARTIFACTS_DIR / "v2_dev_lowconf_005.json",
    }
    for name, path in det_files.items():
        payload = load_json_dev_only(path)
        scores_map: dict[int, float] = {}
        for item in payload["images"]:
            img_id = int(item["image_id"])
            dets = item.get("detections", [])
            small_dets = [
                d for d in dets
                if SMALL_MIN_H < float(d.get("height_px", d["bbox_xywh"][3])) < SMALL_MAX_H
            ]
            disagreements = match_disagreements(
                small_dets, yolo_by_id.get(img_id, []), DISAGREEMENT_MATCH_IOU
            )
            scores_map[img_id] = round(sum(float(d["confidence"]) for d in disagreements), 6)
        signals[name] = scores_map

    # 7: Baseline heuristic yolo_person_count from res_640
    signals["yolo_person_count"] = {
        img_id: float(len(dets)) for img_id, dets in yolo_by_id.items()
    }

    return signals


def run_loo_and_bootstrap(
    per_image_rows: list[dict[str, Any]],
    signals: dict[str, dict[int, float]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Leave-One-Positive-Image-Out (LOO) and 1000-resample Image-level Bootstrap."""
    image_ids = [r["image_id"] for r in per_image_rows]
    fn_counts = [float(r["small_fn"]) for r in per_image_rows]
    fn_flags = [bool(r["has_small_fn"]) for r in per_image_rows]
    pos_indices = [i for i, flag in enumerate(fn_flags) if flag]

    loo_results: dict[str, Any] = {}
    bootstrap_results: dict[str, Any] = {}

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n_imgs = len(image_ids)
    boot_indices = rng.integers(0, n_imgs, size=(BOOTSTRAP_RESAMPLES, n_imgs))

    for sig_name, score_map in signals.items():
        scores = [float(score_map.get(img_id, 0.0)) for img_id in image_ids]
        full_sp = compute_spearman_with_ties(scores, fn_counts)
        full_y10 = compute_signal_yield_at_k(image_ids, scores, fn_flags, k=10)

        # LOO over the 6 positive images
        loo_drops: list[dict[str, Any]] = []
        rhos_loo: list[float] = []
        y10s_loo: list[float] = []
        for drop_idx in pos_indices:
            keep = [i for i in range(n_imgs) if i != drop_idx]
            sub_ids = [image_ids[i] for i in keep]
            sub_scores = [scores[i] for i in keep]
            sub_fns = [fn_counts[i] for i in keep]
            sub_flags = [fn_flags[i] for i in keep]

            sp = compute_spearman_with_ties(sub_scores, sub_fns)
            y10 = compute_signal_yield_at_k(sub_ids, sub_scores, sub_flags, k=10)
            rhos_loo.append(sp["rho"])
            y10s_loo.append(y10)

            row_dropped = per_image_rows[drop_idx]
            loo_drops.append(
                {
                    "dropped_image_id": row_dropped["image_id"],
                    "dropped_small_total": row_dropped["small_total"],
                    "dropped_small_fn": row_dropped["small_fn"],
                    "spearman_rho": round(sp["rho"], 6),
                    "delta_rho": round(sp["rho"] - full_sp["rho"], 6),
                    "yield_at_10": round(y10, 6),
                    "delta_yield_at_10": round(y10 - full_y10, 6),
                }
            )

        loo_results[sig_name] = {
            "full_spearman_rho": round(full_sp["rho"], 6),
            "full_spearman_p_value": full_sp["p_value"],
            "full_yield_at_10": round(full_y10, 6),
            "loo_rho_min": round(min(rhos_loo), 6),
            "loo_rho_max": round(max(rhos_loo), 6),
            "loo_rho_range": round(max(rhos_loo) - min(rhos_loo), 6),
            "loo_yield_at_10_min": round(min(y10s_loo), 6),
            "loo_yield_at_10_max": round(max(y10s_loo), 6),
            "per_dropped_positive_image": loo_drops,
        }

        # Image-level Bootstrap (1000 resamples, seed=16)
        boot_rhos = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
        boot_y10s = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
        for b in range(BOOTSTRAP_RESAMPLES):
            idxs = boot_indices[b]
            b_ids = [image_ids[int(i)] for i in idxs]
            b_scores = [scores[int(i)] for i in idxs]
            b_fns = [fn_counts[int(i)] for i in idxs]
            b_flags = [fn_flags[int(i)] for i in idxs]

            boot_rhos[b] = compute_spearman_with_ties(b_scores, b_fns)["rho"]
            # Sort by (-score, original_draw_order) deterministically
            order = sorted(range(n_imgs), key=lambda pos: (-b_scores[pos], b_ids[pos], pos))
            ranked_flags = [b_flags[pos] for pos in order]
            boot_y10s[b] = compute_yield_at_k(ranked_flags, k=10)

        rho_ci = np.percentile(boot_rhos, [2.5, 97.5])
        y10_ci = np.percentile(boot_y10s, [2.5, 97.5])
        bootstrap_results[sig_name] = {
            "n_resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED,
            "spearman_rho_point": round(full_sp["rho"], 6),
            "spearman_rho_mean": round(float(np.mean(boot_rhos)), 6),
            "spearman_rho_ci95": [round(float(rho_ci[0]), 6), round(float(rho_ci[1]), 6)],
            "yield_at_10_point": round(full_y10, 6),
            "yield_at_10_mean": round(float(np.mean(boot_y10s)), 6),
            "yield_at_10_ci95": [round(float(y10_ci[0]), 6), round(float(y10_ci[1]), 6)],
        }

    return loo_results, bootstrap_results


def plot_height_bin_fn_rate(bin_summary: dict[str, Any], out_path: Path) -> None:
    """Generate Light Mode bar chart of FN Rate across the 6 height bins."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bin_names = [name for name, _, _ in HEIGHT_BINS]
    labels = [
        f"{name}\n{bin_summary[name]['range_px']}"
        for name in bin_names
    ]
    fn_rates_pct = [bin_summary[name]["fn_rate"] * 100.0 for name in bin_names]
    totals = [bin_summary[name]["total"] for name in bin_names]
    fns = [bin_summary[name]["fn"] for name in bin_names]

    plt.rcParams.update({"figure.facecolor": "#FFFFFF", "axes.facecolor": "#FFFFFF"})
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=180)
    colors = [
        "#DC2626" if i < 4 else "#2563EB"
        for i in range(len(bin_names))
    ]
    bars = ax.bar(labels, fn_rates_pct, color=colors, edgecolor="#1E293B", linewidth=0.8, width=0.62)

    ax.axvline(3.5, color="#64748B", linestyle="--", linewidth=1.2)
    ax.text(
        1.5, 108, "Small Person Regime (h < 32 px)",
        ha="center", va="bottom", fontsize=10, fontweight="bold", color="#991B1B",
    )
    ax.text(
        4.5, 108, "Medium / Large (h >= 32 px)",
        ha="center", va="bottom", fontsize=10, fontweight="bold", color="#1E40AF",
    )

    for bar, rate, fn_c, tot_c in zip(bars, fn_rates_pct, fns, totals):
        label_txt = f"{rate:.1f}%\n({fn_c}/{tot_c})" if tot_c > 0 else "N/A\n(0/0)"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 2.0,
            label_txt,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#0F172A",
        )

    ax.set_ylim(0, 118)
    ax.set_ylabel("False Negative Rate (%)", fontsize=11, fontweight="bold", color="#0F172A")
    ax.set_title(
        "YOLO Baseline (res_640, conf>=0.30, IoU>=0.50) FN Rate by GT Height Bin (DEV N=40)",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=14,
    )
    ax.grid(axis="y", linestyle=":", alpha=0.6, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(colors="#0F172A", labelsize=9.5)

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, facecolor="#FFFFFF")
    plt.close(fig)


def main() -> None:
    gt_data = load_json_dev_only(DEV_GT_PATH)
    res640_data = load_json_dev_only(ARTIFACTS_DIR / "v2_dev_res_640.json")

    matching_comparison, per_image_rows = evaluate_matching_policies(gt_data, res640_data)
    signals = extract_signal_scores(res640_data)
    loo_results, bootstrap_results = run_loo_and_bootstrap(per_image_rows, signals)

    positive_images = [r for r in per_image_rows if r["has_small_fn"]]

    payload = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "30d",
            "owner": "A07",
            "created": "2026-11-30",
            "expires": "2026-12-30",
        },
        "dataset": {
            "split": "DEV",
            "num_images": len(per_image_rows),
            "positive_small_fn_images": len(positive_images),
            "positive_image_details": positive_images,
        },
        "matching_config": {
            "iou_thresh": IOU_THRESH,
            "conf_thresh": CONF_THRESH,
            "disagreement_match_iou": DISAGREEMENT_MATCH_IOU,
        },
        "matching_policy_comparison": matching_comparison,
        "leave_one_positive_image_out": loo_results,
        "image_level_bootstrap": bootstrap_results,
    }

    OUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    plot_height_bin_fn_rate(
        matching_comparison["greedy_conf"]["height_bins"],
        OUT_CHART_PATH,
    )
    print(f"Saved JSON: {OUT_JSON_PATH}")
    print(f"Saved Chart: {OUT_CHART_PATH}")


if __name__ == "__main__":
    main()

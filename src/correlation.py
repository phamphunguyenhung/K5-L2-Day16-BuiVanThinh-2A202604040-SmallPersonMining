# @status: ACTIVE_SSOT
# @ttl: 30d
# @owner: A06
# @created: 2026-11-30
# @expires: 2026-12-30
"""Statistical correlation & SAHI mining evaluation on DEV (N=40).

CRITICAL ANTI-LEAKAGE RULE:
Only reads:
  - data/dev/annotations_dev.json
  - artifacts/dev_yolo_preds.json
  - artifacts/dev_sahi_320.json
  - artifacts/dev_sahi_480.json
Never touches private_gt/ or public_pool/.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parent.parent
DEV_GT_PATH = ROOT / "data" / "dev" / "annotations_dev.json"
DEV_YOLO_PATH = ROOT / "artifacts" / "dev_yolo_preds.json"
DEV_SAHI_320_PATH = ROOT / "artifacts" / "dev_sahi_320.json"
DEV_SAHI_480_PATH = ROOT / "artifacts" / "dev_sahi_480.json"

OUT_CSV = ROOT / "reports" / "dev_metrics.csv"
OUT_JSON = ROOT / "reports" / "dev_correlation.json"
FIG_DIR = ROOT / "reports" / "figures"
OUT_SCATTER = FIG_DIR / "dev_scatter_plots.png"
OUT_HEATMAP = FIG_DIR / "dev_correlation_matrix.png"

IOU_THRESH = 0.50
YOLO_CONF_THRESH = 0.30
SMALL_HEIGHT_MAX = 32.0


def compute_iou_xyxy(box_a: list[float], box_b: list[float]) -> float:
    """Compute IoU between two [x1, y1, x2, y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def greedy_match_1to1(
    gt_boxes: list[list[float]],
    preds: list[dict[str, Any]],
    iou_thresh: float = IOU_THRESH,
) -> set[int]:
    """Greedy 1-to-1 matching sorted by prediction confidence descending.

    Returns the set of matched GT indices.
    """
    sorted_preds = sorted(preds, key=lambda d: float(d["confidence"]), reverse=True)
    matched_gt: set[int] = set()

    for pred in sorted_preds:
        p_box = [float(v) for v in pred["bbox_xyxy"]]
        best_iou = 0.0
        best_gt_idx = -1
        for idx, g_box in enumerate(gt_boxes):
            if idx in matched_gt:
                continue
            iou = compute_iou_xyxy(p_box, g_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = idx
        if best_gt_idx >= 0 and best_iou >= iou_thresh:
            matched_gt.add(best_gt_idx)

    return matched_gt


def spearman_pair(x: pd.Series, y: pd.Series) -> dict[str, Any]:
    """Compute Spearman rank correlation handling NaNs with nan_policy='omit'."""
    valid = x.notna() & y.notna()
    n_valid = int(valid.sum())
    if n_valid < 3:
        return {"rho": None, "p_value": None, "n": n_valid}
    xv = x[valid].to_numpy(dtype=float)
    yv = y[valid].to_numpy(dtype=float)
    if np.all(xv == xv[0]) or np.all(yv == yv[0]):
        return {"rho": None, "p_value": None, "n": n_valid}
    res = stats.spearmanr(xv, yv, nan_policy="omit")
    rho = float(res.statistic)
    pval = float(res.pvalue)
    return {
        "rho": None if math.isnan(rho) else round(rho, 6),
        "p_value": None if math.isnan(pval) else float(f"{pval:.6g}"),
        "n": n_valid,
    }


def eval_sahi_image_level(
    df: pd.DataFrame,
    cand_col: str,
    score_col: str,
) -> dict[str, Any]:
    """Evaluate SAHI image-level mining (cand >= 1) against missed_small_persons >= 1."""
    has_fn = df["missed_small_persons"] >= 1
    flagged = df[cand_col] >= 1

    tp = int((flagged & has_fn).sum())
    fp = int((flagged & ~has_fn).sum())
    fn = int((~flagged & has_fn).sum())
    tn = int((~flagged & ~has_fn).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    total_fn_boxes = int(df["missed_small_persons"].sum())
    captured_fn_boxes = int(df.loc[flagged, "missed_small_persons"].sum())
    fn_box_yield = captured_fn_boxes / total_fn_boxes if total_fn_boxes > 0 else 0.0

    return {
        "flagged_images": int(flagged.sum()),
        "positive_images": int(has_fn.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "captured_fn_boxes": captured_fn_boxes,
        "total_fn_boxes": total_fn_boxes,
        "fn_box_yield": round(fn_box_yield, 6),
        "mean_score_on_positive": round(float(df.loc[has_fn, score_col].mean()), 6),
        "mean_score_on_negative": round(float(df.loc[~has_fn, score_col].mean()), 6),
    }


def make_scatter_plots(df: pd.DataFrame, corrs: dict[str, Any], out_path: Path) -> None:
    """Create a 2x2 Light-Mode scatter grid for the 4 key correlation pairs."""
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": "#0F172A",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0F172A",
        "font.size": 10,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=160)
    fig.suptitle(
        "DEV (N=40) — Spearman Rank Correlations with Missed Small Persons",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    specs = [
        (
            axes[0, 0],
            "gt_total_persons",
            "missed_small_persons",
            "GT Total Persons per Image",
            "Missed Small Persons (FN)",
            corrs["gt_total_persons_vs_missed_small_persons"],
            "#2563EB",
        ),
        (
            axes[0, 1],
            "median_person_height_px",
            "missed_small_persons",
            "Median GT Person Height (px)",
            "Missed Small Persons (FN)",
            corrs["median_person_height_px_vs_missed_small_persons"],
            "#0D9488",
        ),
        (
            axes[1, 0],
            "yolo_detected_persons",
            "missed_small_persons",
            "YOLO Detected Persons (conf >= 0.30)",
            "Missed Small Persons (FN)",
            corrs["yolo_detected_persons_vs_missed_small_persons"],
            "#D97706",
        ),
        (
            axes[1, 1],
            "sahi_320_score",
            "missed_small_persons",
            "SAHI-320 Mining Score",
            "Missed Small Persons (FN)",
            corrs["sahi_320_score_vs_missed_small_persons"],
            "#DC2626",
        ),
    ]

    for ax, x_col, y_col, xlabel, ylabel, stat_info, color in specs:
        sub = df[[x_col, y_col]].dropna()
        ax.scatter(
            sub[x_col],
            sub[y_col],
            s=52,
            alpha=0.8,
            color=color,
            edgecolors="#FFFFFF",
            linewidth=0.7,
        )
        if len(sub) >= 2 and sub[x_col].nunique() > 1:
            z = np.polyfit(sub[x_col], sub[y_col], 1)
            xs = np.linspace(sub[x_col].min(), sub[x_col].max(), 100)
            ax.plot(xs, np.polyval(z, xs), linestyle="--", color="#475569", linewidth=1.3, alpha=0.8)

        rho = stat_info["rho"]
        pval = stat_info["p_value"]
        n = stat_info["n"]
        rho_txt = f"{rho:.3f}" if rho is not None else "N/A"
        p_txt = f"{pval:.4g}" if pval is not None else "N/A"
        ax.set_title(
            f"{xlabel}\nSpearman ρ = {rho_txt}, p = {p_txt} (n={n})",
            fontsize=11,
            fontweight="semibold",
            pad=8,
        )
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(True, linestyle=":", alpha=0.5, color="#CBD5E1")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_correlation_heatmap(df: pd.DataFrame, out_path: Path) -> None:
    """Create a Light-Mode Spearman correlation matrix heatmap."""
    cols = [
        "gt_total_persons",
        "gt_small_persons",
        "median_person_height_px",
        "yolo_detected_persons",
        "missed_small_persons",
        "small_miss_rate",
        "sahi_320_score",
        "sahi_480_score",
    ]
    labels = [
        "GT Total",
        "GT Small",
        "Median H (px)",
        "YOLO Det",
        "Missed Small",
        "Small Miss Rate",
        "SAHI-320 Score",
        "SAHI-480 Score",
    ]
    corr_mat = df[cols].corr(method="spearman")

    fig, ax = plt.subplots(figsize=(9, 7.5), dpi=160)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    im = ax.imshow(corr_mat.to_numpy(), cmap="RdBu_r", vmin=-1.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Spearman ρ", fontsize=10)

    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9.5)
    ax.set_yticklabels(labels, fontsize=9.5)

    vals = corr_mat.to_numpy()
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = vals[i, j]
            txt = "NaN" if np.isnan(v) else f"{v:.2f}"
            txt_color = "#FFFFFF" if (not np.isnan(v) and abs(v) > 0.55) else "#0F172A"
            ax.text(j, i, txt, ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="medium")

    ax.set_title("DEV (N=40) — Spearman Rank Correlation Matrix", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    with open(DEV_GT_PATH, "r", encoding="utf-8") as f:
        gt_data = json.load(f)
    with open(DEV_YOLO_PATH, "r", encoding="utf-8") as f:
        yolo_data = json.load(f)
    with open(DEV_SAHI_320_PATH, "r", encoding="utf-8") as f:
        sahi320_data = json.load(f)
    with open(DEV_SAHI_480_PATH, "r", encoding="utf-8") as f:
        sahi480_data = json.load(f)

    # Index GT annotations by image_id (category_id == 1, iscrowd == 0)
    gt_by_img: dict[int, list[dict[str, Any]]] = {img["id"]: [] for img in gt_data["images"]}
    for ann in gt_data["annotations"]:
        if ann.get("category_id") == 1 and ann.get("iscrowd", 0) == 0:
            img_id = ann["image_id"]
            if img_id in gt_by_img:
                gt_by_img[img_id].append(ann)

    yolo_by_img = {img["image_id"]: img for img in yolo_data["images"]}
    sahi320_by_img = {img["image_id"]: img for img in sahi320_data["images"]}
    sahi480_by_img = {img["image_id"]: img for img in sahi480_data["images"]}

    rows: list[dict[str, Any]] = []
    for img_meta in sorted(gt_data["images"], key=lambda x: x["id"]):
        img_id = int(img_meta["id"])
        anns = gt_by_img.get(img_id, [])

        gt_boxes: list[list[float]] = []
        gt_heights: list[float] = []
        for ann in anns:
            x, y, w, h = [float(v) for v in ann["bbox"]]
            gt_boxes.append([x, y, x + w, y + h])
            gt_heights.append(h)

        yolo_preds_raw = yolo_by_img[img_id]["detections"]
        yolo_preds = [d for d in yolo_preds_raw if float(d["confidence"]) >= YOLO_CONF_THRESH]

        matched_gt_indices = greedy_match_1to1(gt_boxes, yolo_preds, iou_thresh=IOU_THRESH)

        small_indices = [i for i, h in enumerate(gt_heights) if 0.0 < h < SMALL_HEIGHT_MAX]
        missed_small = sum(1 for i in small_indices if i not in matched_gt_indices)

        gt_total_persons = len(gt_boxes)
        gt_small_persons = len(small_indices)
        median_h = float(np.median(gt_heights)) if gt_total_persons > 0 else float("nan")
        small_miss_rate = (missed_small / gt_small_persons) if gt_small_persons > 0 else float("nan")

        s320 = sahi320_by_img[img_id]
        s480 = sahi480_by_img[img_id]

        rows.append({
            "image_id": img_id,
            "file_name": img_meta["file_name"],
            "width": int(img_meta["width"]),
            "height": int(img_meta["height"]),
            "gt_total_persons": gt_total_persons,
            "gt_small_persons": gt_small_persons,
            "median_person_height_px": round(median_h, 3) if not math.isnan(median_h) else np.nan,
            "yolo_detected_persons": len(yolo_preds),
            "matched_total_persons": len(matched_gt_indices),
            "missed_small_persons": missed_small,
            "small_miss_rate": round(small_miss_rate, 6) if not math.isnan(small_miss_rate) else np.nan,
            "sahi_320_score": float(s320["mining_score"]),
            "sahi_320_candidates": int(s320["disagreement_count"]),
            "sahi_480_score": float(s480["mining_score"]),
            "sahi_480_candidates": int(s480["disagreement_count"]),
        })

    df = pd.DataFrame(rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)

    # Correlations
    df_small = df[df["gt_small_persons"] > 0]
    corrs = {
        "gt_total_persons_vs_missed_small_persons": spearman_pair(
            df["gt_total_persons"], df["missed_small_persons"]
        ),
        "median_person_height_px_vs_missed_small_persons": spearman_pair(
            df["median_person_height_px"], df["missed_small_persons"]
        ),
        "median_person_height_px_vs_small_miss_rate_gt_small_pos": spearman_pair(
            df_small["median_person_height_px"], df_small["small_miss_rate"]
        ),
        "yolo_detected_persons_vs_missed_small_persons": spearman_pair(
            df["yolo_detected_persons"], df["missed_small_persons"]
        ),
        "sahi_320_score_vs_missed_small_persons": spearman_pair(
            df["sahi_320_score"], df["missed_small_persons"]
        ),
        "sahi_480_score_vs_missed_small_persons": spearman_pair(
            df["sahi_480_score"], df["missed_small_persons"]
        ),
    }

    sahi_eval = {
        "sahi_320": eval_sahi_image_level(df, "sahi_320_candidates", "sahi_320_score"),
        "sahi_480": eval_sahi_image_level(df, "sahi_480_candidates", "sahi_480_score"),
    }

    summary = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "30d",
            "owner": "A06",
            "created": "2026-11-30",
            "expires": "2026-12-30",
        },
        "dataset": {
            "split": "DEV",
            "num_images": int(len(df)),
            "images_with_gt_persons": int((df["gt_total_persons"] > 0).sum()),
            "images_with_gt_small_persons": int((df["gt_small_persons"] > 0).sum()),
            "images_with_missed_small_persons": int((df["missed_small_persons"] >= 1).sum()),
            "total_gt_persons": int(df["gt_total_persons"].sum()),
            "total_gt_small_persons": int(df["gt_small_persons"].sum()),
            "total_yolo_detected_persons": int(df["yolo_detected_persons"].sum()),
            "total_missed_small_persons": int(df["missed_small_persons"].sum()),
            "overall_small_miss_rate": round(
                float(df["missed_small_persons"].sum() / df["gt_small_persons"].sum()), 6
            ) if df["gt_small_persons"].sum() > 0 else None,
        },
        "matching_config": {
            "iou_threshold": IOU_THRESH,
            "yolo_conf_threshold": YOLO_CONF_THRESH,
            "small_height_lt_px": SMALL_HEIGHT_MAX,
        },
        "spearman_correlations": corrs,
        "sahi_image_level_evaluation": sahi_eval,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    make_scatter_plots(df, corrs, OUT_SCATTER)
    make_correlation_heatmap(df, OUT_HEATMAP)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

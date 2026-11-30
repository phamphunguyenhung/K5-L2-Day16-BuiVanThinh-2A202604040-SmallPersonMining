# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A05-A06
# @created: 2026-11-30
# @expires: never
"""Protocol V2 Method Tournament (M00-M07), Mining Scores (S01-S07), and Pareto Analysis on DEV."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure repository root is importable when executed as a script
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.metrics.evaluator import (
    DEFAULT_BUDGETS,
    DEFAULT_REVIEW_SEC_PER_IMAGE,
    evaluate_method,
)
from src.protocol.matching import (
    SMALL_PERSON_MAX_HEIGHT,
    evaluate_image_matching,
    match_greedy_conf,
)

PERSON_CATEGORY_ID = 1
BASELINE_CONF_THRESH = 0.30
MATCH_IOU_THRESH = 0.50

ADAPTIVE_TILE_CHOICES: tuple[int, ...] = (160, 224, 256, 320, 480)

SAHI_CONFIG_NAMES: tuple[str, ...] = (
    "v2_dev_sahi_t160_o15_c25",
    "v2_dev_sahi_t160_o20_c15",
    "v2_dev_sahi_t160_o20_c25",
    "v2_dev_sahi_t160_o20_c30",
    "v2_dev_sahi_t160_o30_c25",
    "v2_dev_sahi_t224_o15_c25",
    "v2_dev_sahi_t224_o20_c25",
    "v2_dev_sahi_t224_o30_c25",
    "v2_dev_sahi_t256_o20_c25",
    "v2_dev_sahi_t320_o20_c25",
    "v2_dev_sahi_t480_o20_c25",
)

TILE_TO_SAHI_O20_C25: dict[int, str] = {
    160: "v2_dev_sahi_t160_o20_c25",
    224: "v2_dev_sahi_t224_o20_c25",
    256: "v2_dev_sahi_t256_o20_c25",
    320: "v2_dev_sahi_t320_o20_c25",
    480: "v2_dev_sahi_t480_o20_c25",
}


def assert_dev_only_path(path: Path) -> None:
    """Enforce strict anti-leakage: forbid public_pool or private_gt paths."""
    resolved = str(path.resolve()).replace("\\", "/").lower()
    if "public_pool" in resolved or "private_gt" in resolved:
        raise PermissionError(f"ANTI-LEAKAGE VIOLATION: Forbidden path {path}")


def _load_json_safe(path: Path) -> dict[str, Any]:
    assert_dev_only_path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _normalize_detections(raw_dets: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize artifact detection dicts to {'bbox': [x,y,w,h], 'conf': float, 'height_px': float}."""
    norm: list[dict[str, Any]] = []
    for det in raw_dets:
        if "bbox_xywh" in det:
            bbox = [float(v) for v in det["bbox_xywh"]]
        elif "bbox" in det:
            bbox = [float(v) for v in det["bbox"]]
        elif "bbox_xyxy" in det:
            x1, y1, x2, y2 = det["bbox_xyxy"]
            bbox = [float(x1), float(y1), float(x2) - float(x1), float(y2) - float(y1)]
        else:
            continue
        conf = float(det.get("confidence", det.get("conf", det.get("score", 0.0))))
        height_px = float(det.get("height_px", bbox[3]))
        norm.append({"bbox": bbox, "conf": conf, "height_px": height_px})
    return norm


def _extract_image_detections(img_entry: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract normalized detections from either full-image or SAHI image entry."""
    if "detections" in img_entry:
        return _normalize_detections(img_entry["detections"])
    if "sahi_detections" in img_entry:
        return _normalize_detections(img_entry["sahi_detections"])
    return []


def select_adaptive_tile(width: int, height: int, choices: Sequence[int] = ADAPTIVE_TILE_CHOICES) -> int:
    """Select tile size closest to clip(round(min(w, h) * 0.5), 160, 480)."""
    target = max(160, min(480, int(round(min(width, height) * 0.5))))
    return min(choices, key=lambda t: (abs(t - target), t))


def find_unmatched_aux_boxes(
    base_preds: Sequence[Mapping[str, Any]],
    aux_preds: Sequence[Mapping[str, Any]],
    *,
    small_only: bool = True,
    iou_thresh: float = MATCH_IOU_THRESH,
) -> list[dict[str, Any]]:
    """Return aux boxes (optionally filtered to 0 < h < 32 px) unmatched by base_preds (IoU < iou_thresh)."""
    candidates: list[dict[str, Any]] = []
    for det in aux_preds:
        h = float(det.get("height_px", det["bbox"][3]))
        if small_only and not (0.0 < h < SMALL_PERSON_MAX_HEIGHT):
            continue
        candidates.append(dict(det))

    if not candidates:
        return []
    if not base_preds:
        return sorted(candidates, key=lambda d: -d["conf"])

    base_boxes = [p["bbox"] for p in base_preds]
    match_res = match_greedy_conf(
        base_boxes,
        candidates,
        iou_thresh=iou_thresh,
        conf_thresh=0.0,
    )
    unmatched = [candidates[i] for i in match_res.unmatched_pred_indices]
    return sorted(unmatched, key=lambda d: -d["conf"])


def _normalized_ranks(values: Sequence[float]) -> list[float]:
    """Convert raw scores to [0, 1] average-tie normalized ranks (higher score -> higher rank)."""
    n = len(values)
    if n <= 1:
        return [0.0] * n
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j)
        norm = avg_rank / float(n - 1)
        for k in range(i, j + 1):
            ranks[order[k]] = norm
        i = j + 1
    return ranks


def compute_mining_scores(
    base_preds: Sequence[Mapping[str, Any]],
    aux_preds: Sequence[Mapping[str, Any]],
    lowconf_preds: Sequence[Mapping[str, Any]],
    res960_preds: Sequence[Mapping[str, Any]] | None = None,
    res1280_preds: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, float]:
    """Compute image-level Mining Scores S01-S06 for one image (S07 is cross-image rank fusion)."""
    unmatched_aux_small = find_unmatched_aux_boxes(base_preds, aux_preds, small_only=True)
    s01 = float(len(unmatched_aux_small))
    s02 = float(sum(d["conf"] for d in unmatched_aux_small))
    s03 = float(max((d["conf"] for d in unmatched_aux_small), default=0.0))

    lowconf_band = [d for d in lowconf_preds if 0.05 <= d["conf"] < BASELINE_CONF_THRESH]
    s04 = float(len(lowconf_band))
    s05 = float(sum(1 for d in base_preds if d["conf"] >= BASELINE_CONF_THRESH))

    if res960_preds is not None:
        unmatched_960 = find_unmatched_aux_boxes(base_preds, res960_preds, small_only=True)
        s06_960 = float(len(unmatched_960))
    else:
        s06_960 = 0.0

    if res1280_preds is not None:
        unmatched_1280 = find_unmatched_aux_boxes(base_preds, res1280_preds, small_only=True)
        s06_1280 = float(len(unmatched_1280))
    else:
        s06_1280 = 0.0

    return {
        "S01": s01,
        "S02": s02,
        "S03": s03,
        "S04": s04,
        "S05": s05,
        "S06": max(s06_960, s06_1280),
        "S06_960": s06_960,
        "S06_1280": s06_1280,
    }


def _evaluate_recovery_for_pool(
    image_ids: Sequence[int],
    baseline_evals: Mapping[int, Any],
    gt_by_img: Mapping[int, list[dict[str, Any]]],
    base_preds_by_img: Mapping[int, list[dict[str, Any]]],
    aux_preds_by_img: Mapping[int, list[dict[str, Any]]],
) -> tuple[int, int]:
    """Compute (recovered_fn_small, recovery_fp) of aux_preds against baseline small-person FNs."""
    recovered_fn_small = 0
    recovery_fp = 0

    for img_id in image_ids:
        base_ev = baseline_evals[img_id]
        unmatched_aux_small = find_unmatched_aux_boxes(
            base_preds_by_img[img_id],
            aux_preds_by_img[img_id],
            small_only=True,
        )
        if not unmatched_aux_small:
            continue

        # Reconstruct baseline's valid GT boxes in exact order of evaluate_image_matching
        valid_gt_boxes = [
            ann["bbox"]
            for ann in gt_by_img[img_id]
            if ann.get("category_id") == PERSON_CATEGORY_ID and int(ann.get("iscrowd", 0)) == 0
        ]
        fn_small_boxes = [valid_gt_boxes[idx] for idx in base_ev.unmatched_small_gt_indices]
        if not fn_small_boxes:
            recovery_fp += len(unmatched_aux_small)
            continue

        rec_match = match_greedy_conf(
            fn_small_boxes,
            unmatched_aux_small,
            iou_thresh=MATCH_IOU_THRESH,
            conf_thresh=0.0,
        )
        recovered_fn_small += rec_match.tp
        recovery_fp += rec_match.fp

    return recovered_fn_small, recovery_fp


def _rank_records(
    image_ids: Sequence[int],
    scores_by_img: Mapping[int, float],
    baseline_evals: Mapping[int, Any],
) -> list[dict[str, Any]]:
    """Sort images descending by score (tie-break by image_id ascending for determinism)."""
    ordered = sorted(image_ids, key=lambda iid: (-float(scores_by_img[iid]), int(iid)))
    records: list[dict[str, Any]] = []
    for iid in ordered:
        ev = baseline_evals[iid]
        records.append(
            {
                "image_id": int(iid),
                "score": float(scores_by_img[iid]),
                "fn_count": int(ev.small_fn),
                "has_fn": bool(ev.small_fn > 0),
            }
        )
    return records


def compute_pareto_frontier(
    points: Sequence[Mapping[str, Any]],
    *,
    x_key: str = "p50_ms",
    y_key: str = "yield_at_10",
) -> list[dict[str, Any]]:
    """Return non-dominated Pareto-efficient points (minimize x_key, maximize y_key)."""
    sorted_pts = sorted(points, key=lambda p: (float(p[x_key]), -float(p[y_key])))
    frontier: list[dict[str, Any]] = []
    best_y = -math.inf
    for pt in sorted_pts:
        y = float(pt[y_key])
        if y > best_y + 1e-12:
            frontier.append(dict(pt))
            best_y = y
    return frontier


def _build_method_summary(
    method_id: str,
    family: str,
    description: str,
    eval_res: dict[str, Any],
    reference_total_s: float,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    im = eval_res["image_mining"]
    odr = eval_res["object_detection_recovery"]
    eff = eval_res["efficiency"]
    ann = eval_res["annotation_efficiency"]

    total_s = float(eff["total_s"])
    compute_reduction_pct = (
        100.0 * (1.0 - total_s / reference_total_s) if reference_total_s > 0 else 0.0
    )
    out = {
        "method_id": method_id,
        "family": family,
        "description": description,
        "yield_at_5": float(im["yield_at_k"][5]),
        "yield_at_10": float(im["yield_at_k"][10]),
        "yield_at_20": float(im["yield_at_k"][20]),
        "yield_at_30": float(im["yield_at_k"][30]),
        "ap_ranking": float(im["ap_ranking"]),
        "spearman_rho": float(im["spearman_rho"]),
        "recovered_fn_small": int(odr["recovered_fn_small"]),
        "recovery_fp": int(odr["recovery_fp"]),
        "fn_recovery_rate": float(odr["fn_recovery_rate"]),
        "recovery_precision": float(odr["recovery_precision"]),
        "recovery_f1": float(odr["recovery_f1"]),
        "p50_ms": float(eff["p50_ms"]),
        "p95_ms": float(eff["p95_ms"]),
        "total_s": total_s,
        "forward_passes": int(eff["forward_passes"]),
        "tiles": int(eff["tiles"]),
        "peak_vram_mb": float(eff["peak_vram_mb"]),
        "verified_fn_per_hour": float(ann["verified_discoveries_per_hour"]),
        "confirmed_fn_images_per_30": float(ann["confirmed_fn_images_per_30"]),
        "confirmed_fn_boxes_per_30": float(ann["confirmed_fn_boxes_per_30"]),
        "compute_reduction_pct": float(compute_reduction_pct),
    }
    if extra:
        out.update(dict(extra))
    return out


def run_dev_tournament(
    dev_ann_path: Path,
    artifacts_dir: Path,
    output_json_path: Path | None = None,
    charts_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the full DEV Method Tournament (M00-M07, S01-S07, 11 SAHI configs, Pareto)."""
    assert_dev_only_path(dev_ann_path)
    assert_dev_only_path(artifacts_dir)

    coco = _load_json_safe(dev_ann_path)
    gt_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco["annotations"]:
        gt_by_img[int(ann["image_id"])].append(ann)

    img_meta_by_id: dict[int, dict[str, Any]] = {
        int(im["id"]): im for im in coco["images"]
    }
    image_ids = sorted(img_meta_by_id.keys())

    # Load base & auxiliary artifacts
    raw_artifacts: dict[str, dict[str, Any]] = {}
    required_names = [
        "v2_dev_res_640",
        "v2_dev_res_960",
        "v2_dev_res_1280",
        "v2_dev_lowconf_005",
        *SAHI_CONFIG_NAMES,
    ]
    for name in required_names:
        raw_artifacts[name] = _load_json_safe(artifacts_dir / f"{name}.json")

    preds_by_cfg: dict[str, dict[int, list[dict[str, Any]]]] = {}
    latency_by_cfg: dict[str, dict[int, float]] = {}
    tiles_by_cfg: dict[str, dict[int, int]] = {}
    meta_by_cfg: dict[str, dict[str, Any]] = {}

    for name, data in raw_artifacts.items():
        meta_by_cfg[name] = data["metadata"]
        preds_by_cfg[name] = {}
        latency_by_cfg[name] = {}
        tiles_by_cfg[name] = {}
        for im in data["images"]:
            iid = int(im["image_id"])
            preds_by_cfg[name][iid] = _extract_image_detections(im)
            latency_by_cfg[name][iid] = float(im["latency_ms"])
            tiles_by_cfg[name][iid] = int(im.get("num_tiles", 1))

    # 1. Baseline evaluation (res_640, conf >= 0.30, greedy_conf)
    baseline_evals: dict[int, Any] = {}
    tp_small = 0
    fn_small = 0
    bin_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "fn": 0})
    for iid in image_ids:
        ev = evaluate_image_matching(
            gt_by_img[iid],
            preds_by_cfg["v2_dev_res_640"][iid],
            conf_thresh=BASELINE_CONF_THRESH,
            iou_thresh=MATCH_IOU_THRESH,
            policy="greedy_conf",
            person_category_id=PERSON_CATEGORY_ID,
        )
        baseline_evals[iid] = ev
        tp_small += ev.small_tp
        fn_small += ev.small_fn
        for b_name, b_stat in ev.bin_stats.items():
            bin_counts[b_name]["total"] += b_stat.total
            bin_counts[b_name]["fn"] += b_stat.fn

    # Reference Fixed SAHI baseline for Compute Reduction % (t160_o20_c25)
    ref_sahi_name = "v2_dev_sahi_t160_o20_c25"
    ref_sahi_total_s = float(meta_by_cfg[ref_sahi_name]["total_time_s"])

    # ------------------------------------------------------------------
    # Evaluate Mining Scores S01-S07 (using default SAHI t160_o20_c25 as aux)
    # ------------------------------------------------------------------
    per_img_signals: dict[int, dict[str, float]] = {}
    for iid in image_ids:
        per_img_signals[iid] = compute_mining_scores(
            preds_by_cfg["v2_dev_res_640"][iid],
            preds_by_cfg[ref_sahi_name][iid],
            preds_by_cfg["v2_dev_lowconf_005"][iid],
            preds_by_cfg["v2_dev_res_960"][iid],
            preds_by_cfg["v2_dev_res_1280"][iid],
        )

    r_s02 = _normalized_ranks([per_img_signals[i]["S02"] for i in image_ids])
    r_s05 = _normalized_ranks([per_img_signals[i]["S05"] for i in image_ids])
    r_s06 = _normalized_ranks([per_img_signals[i]["S06"] for i in image_ids])
    for idx, iid in enumerate(image_ids):
        per_img_signals[iid]["S07_s02_s05"] = 0.5 * r_s02[idx] + 0.5 * r_s05[idx]
        per_img_signals[iid]["S07_s02_s06"] = 0.5 * r_s02[idx] + 0.5 * r_s06[idx]

    signal_eval: dict[str, Any] = {}
    for s_key in ["S01", "S02", "S03", "S04", "S05", "S06", "S07_s02_s05", "S07_s02_s06"]:
        scores = {iid: per_img_signals[iid][s_key] for iid in image_ids}
        rec = _rank_records(image_ids, scores, baseline_evals)
        ev_s = evaluate_method(
            s_key,
            rec,
            budgets=DEFAULT_BUDGETS,
            tp_small=tp_small,
            fn_small=fn_small,
        )
        signal_eval[s_key] = {
            "yield_at_5": ev_s["image_mining"]["yield_at_k"][5],
            "yield_at_10": ev_s["image_mining"]["yield_at_k"][10],
            "yield_at_20": ev_s["image_mining"]["yield_at_k"][20],
            "yield_at_30": ev_s["image_mining"]["yield_at_k"][30],
            "ap_ranking": ev_s["image_mining"]["ap_ranking"],
            "spearman_rho": ev_s["image_mining"]["spearman_rho"],
        }

    methods_summary: list[dict[str, Any]] = []
    baseline_yields: dict[int, float] | None = None

    # ------------------------------------------------------------------
    # M00: Random sampling (seed=16 + 20-seed mean reference)
    # ------------------------------------------------------------------
    rng16 = random.Random(16)
    m00_scores = {iid: rng16.random() for iid in image_ids}
    m00_rec = _rank_records(image_ids, m00_scores, baseline_evals)
    m00_ev = evaluate_method(
        "M00_Random_seed16",
        m00_rec,
        budgets=DEFAULT_BUDGETS,
        tp_small=tp_small,
        fn_small=fn_small,
        bin_counts=bin_counts,
        latencies_ms=[0.0] * len(image_ids),
        total_s=0.0,
        forward_passes=0,
        tiles=0,
    )
    baseline_yields = m00_ev["image_mining"]["yield_at_k"]

    seed_aps: list[float] = []
    seed_yields: dict[int, list[float]] = {k: [] for k in DEFAULT_BUDGETS}
    for s in range(20):
        rng_s = random.Random(s)
        sc = {iid: rng_s.random() for iid in image_ids}
        rc = _rank_records(image_ids, sc, baseline_evals)
        evs = evaluate_method(f"M00_seed_{s}", rc, budgets=DEFAULT_BUDGETS, tp_small=tp_small, fn_small=fn_small)
        seed_aps.append(evs["image_mining"]["ap_ranking"])
        for k in DEFAULT_BUDGETS:
            seed_yields[k].append(evs["image_mining"]["yield_at_k"][k])

    methods_summary.append(
        _build_method_summary(
            "M00_Random",
            "Baseline",
            "Random sampling (seed=16; 20-seed mean AP=%.3f)" % (float(np.mean(seed_aps))),
            m00_ev,
            ref_sahi_total_s,
            extra={
                "mean_20seeds_ap": float(np.mean(seed_aps)),
                "mean_20seeds_yield_at_10": float(np.mean(seed_yields[10])),
            },
        )
    )

    # ------------------------------------------------------------------
    # M01: Person Density Mining (S05)
    # ------------------------------------------------------------------
    m01_scores = {iid: per_img_signals[iid]["S05"] for iid in image_ids}
    m01_rec = _rank_records(image_ids, m01_scores, baseline_evals)
    m01_lats = [latency_by_cfg["v2_dev_res_640"][i] for i in image_ids]
    m01_ev = evaluate_method(
        "M01_PersonDensity",
        m01_rec,
        budgets=DEFAULT_BUDGETS,
        baseline_yields=baseline_yields,
        tp_small=tp_small,
        fn_small=fn_small,
        bin_counts=bin_counts,
        latencies_ms=m01_lats,
        total_s=float(meta_by_cfg["v2_dev_res_640"]["total_time_s"]),
        peak_vram_mb=float(meta_by_cfg["v2_dev_res_640"]["peak_vram_mb"]),
        forward_passes=int(meta_by_cfg["v2_dev_res_640"]["forward_passes"]),
        tiles=int(meta_by_cfg["v2_dev_res_640"]["total_tiles"]),
    )
    methods_summary.append(
        _build_method_summary(
            "M01_PersonDensity",
            "Single-Pass",
            "Target detector person count (res_640, conf>=0.30, S05)",
            m01_ev,
            ref_sahi_total_s,
        )
    )

    # ------------------------------------------------------------------
    # M02: Low-confidence Mining (conf 0.05..0.30 unmatched small vs res_640)
    # ------------------------------------------------------------------
    m02_aux_by_img: dict[int, list[dict[str, Any]]] = {}
    m02_scores: dict[int, float] = {}
    for iid in image_ids:
        low_band = [
            d for d in preds_by_cfg["v2_dev_lowconf_005"][iid]
            if 0.05 <= d["conf"] < BASELINE_CONF_THRESH
        ]
        m02_aux_by_img[iid] = low_band
        unm_small = find_unmatched_aux_boxes(
            preds_by_cfg["v2_dev_res_640"][iid], low_band, small_only=True
        )
        m02_scores[iid] = float(sum(d["conf"] for d in unm_small))

    m02_rec_fn, m02_rec_fp = _evaluate_recovery_for_pool(
        image_ids, baseline_evals, gt_by_img, preds_by_cfg["v2_dev_res_640"], m02_aux_by_img
    )
    m02_rec = _rank_records(image_ids, m02_scores, baseline_evals)
    m02_lats = [latency_by_cfg["v2_dev_lowconf_005"][i] for i in image_ids]
    m02_ev = evaluate_method(
        "M02_LowConf_Small",
        m02_rec,
        budgets=DEFAULT_BUDGETS,
        baseline_yields=baseline_yields,
        tp_small=tp_small,
        fn_small=fn_small,
        recovered_fn_small=m02_rec_fn,
        recovery_fp=m02_rec_fp,
        bin_counts=bin_counts,
        latencies_ms=m02_lats,
        total_s=float(meta_by_cfg["v2_dev_lowconf_005"]["total_time_s"]),
        peak_vram_mb=float(meta_by_cfg["v2_dev_lowconf_005"]["peak_vram_mb"]),
        forward_passes=int(meta_by_cfg["v2_dev_lowconf_005"]["forward_passes"]),
        tiles=int(meta_by_cfg["v2_dev_lowconf_005"]["total_tiles"]),
    )
    methods_summary.append(
        _build_method_summary(
            "M02_LowConf_Small",
            "Single-Pass",
            "Low-conf (0.05..0.30) unmatched small-person sum conf vs res_640",
            m02_ev,
            ref_sahi_total_s,
        )
    )

    # Also evaluate M02_S04 (all low-conf 0.05..0.30 count)
    m02_s04_scores = {iid: per_img_signals[iid]["S04"] for iid in image_ids}
    m02_s04_ev = evaluate_method(
        "M02_LowConf_S04",
        _rank_records(image_ids, m02_s04_scores, baseline_evals),
        budgets=DEFAULT_BUDGETS,
        baseline_yields=baseline_yields,
        tp_small=tp_small,
        fn_small=fn_small,
        recovered_fn_small=m02_rec_fn,
        recovery_fp=m02_rec_fp,
        bin_counts=bin_counts,
        latencies_ms=m02_lats,
        total_s=float(meta_by_cfg["v2_dev_lowconf_005"]["total_time_s"]),
        peak_vram_mb=float(meta_by_cfg["v2_dev_lowconf_005"]["peak_vram_mb"]),
        forward_passes=int(meta_by_cfg["v2_dev_lowconf_005"]["forward_passes"]),
        tiles=int(meta_by_cfg["v2_dev_lowconf_005"]["total_tiles"]),
    )
    methods_summary.append(
        _build_method_summary(
            "M02_LowConf_S04",
            "Single-Pass",
            "Low-conf (0.05..0.30) total person count (S04)",
            m02_s04_ev,
            ref_sahi_total_s,
        )
    )

    # ------------------------------------------------------------------
    # M03: Multi-resolution Disagreement (res_960 vs 640, res_1280 vs 640)
    # ------------------------------------------------------------------
    for res_cfg, mid in [("v2_dev_res_960", "M03_MultiRes_960"), ("v2_dev_res_1280", "M03_MultiRes_1280")]:
        scores_res = {
            iid: float(
                sum(
                    d["conf"]
                    for d in find_unmatched_aux_boxes(
                        preds_by_cfg["v2_dev_res_640"][iid],
                        preds_by_cfg[res_cfg][iid],
                        small_only=True,
                    )
                )
            )
            for iid in image_ids
        }
        rec_fn, rec_fp = _evaluate_recovery_for_pool(
            image_ids, baseline_evals, gt_by_img, preds_by_cfg["v2_dev_res_640"], preds_by_cfg[res_cfg]
        )
        lats = [latency_by_cfg[res_cfg][i] for i in image_ids]
        ev_res = evaluate_method(
            mid,
            _rank_records(image_ids, scores_res, baseline_evals),
            budgets=DEFAULT_BUDGETS,
            baseline_yields=baseline_yields,
            tp_small=tp_small,
            fn_small=fn_small,
            recovered_fn_small=rec_fn,
            recovery_fp=rec_fp,
            bin_counts=bin_counts,
            latencies_ms=lats,
            total_s=float(meta_by_cfg[res_cfg]["total_time_s"]),
            peak_vram_mb=float(meta_by_cfg[res_cfg]["peak_vram_mb"]),
            forward_passes=int(meta_by_cfg[res_cfg]["forward_passes"]),
            tiles=int(meta_by_cfg[res_cfg]["total_tiles"]),
        )
        methods_summary.append(
            _build_method_summary(
                mid,
                "Multi-Res",
                f"Multi-res disagreement ({res_cfg} unmatched small-person sum conf vs res_640)",
                ev_res,
                ref_sahi_total_s,
            )
        )

    # ------------------------------------------------------------------
    # M04: Fixed SAHI (all 11 configs)
    # ------------------------------------------------------------------
    sahi_sensitivity: list[dict[str, Any]] = []
    for cfg_name in SAHI_CONFIG_NAMES:
        short_tag = cfg_name.replace("v2_dev_sahi_", "")
        mid = f"M04_SAHI_{short_tag}"
        scores_sahi = {
            iid: float(
                sum(
                    d["conf"]
                    for d in find_unmatched_aux_boxes(
                        preds_by_cfg["v2_dev_res_640"][iid],
                        preds_by_cfg[cfg_name][iid],
                        small_only=True,
                    )
                )
            )
            for iid in image_ids
        }
        rec_fn, rec_fp = _evaluate_recovery_for_pool(
            image_ids, baseline_evals, gt_by_img, preds_by_cfg["v2_dev_res_640"], preds_by_cfg[cfg_name]
        )
        lats = [latency_by_cfg[cfg_name][i] for i in image_ids]
        meta = meta_by_cfg[cfg_name]
        ev_sahi = evaluate_method(
            mid,
            _rank_records(image_ids, scores_sahi, baseline_evals),
            budgets=DEFAULT_BUDGETS,
            baseline_yields=baseline_yields,
            tp_small=tp_small,
            fn_small=fn_small,
            recovered_fn_small=rec_fn,
            recovery_fp=rec_fp,
            bin_counts=bin_counts,
            latencies_ms=lats,
            total_s=float(meta["total_time_s"]),
            peak_vram_mb=float(meta["peak_vram_mb"]),
            forward_passes=int(meta["forward_passes"]),
            tiles=int(meta["total_tiles"]),
        )
        row = _build_method_summary(
            mid,
            "Fixed-SAHI",
            f"Fixed SAHI ({short_tag})",
            ev_sahi,
            ref_sahi_total_s,
            extra={
                "tile_size": int(meta["tile_size"]),
                "overlap_ratio": float(meta["overlap_ratio"]),
                "aux_conf": float(meta.get("aux_conf", meta.get("conf", meta.get("conf_threshold", 0.25)))),
            },
        )
        sahi_sensitivity.append(row)
        methods_summary.append(row)

    # ------------------------------------------------------------------
    # M05: Adaptive SAHI (per-image tile closest to clip(round(min(w,h)*0.5), 160, 480))
    # ------------------------------------------------------------------
    adaptive_preds_by_img: dict[int, list[dict[str, Any]]] = {}
    adaptive_lats: list[float] = []
    adaptive_tiles_total = 0
    adaptive_tile_hist: dict[int, int] = defaultdict(int)
    adaptive_scores: dict[int, float] = {}
    adaptive_peak_vram = 0.0

    for iid in image_ids:
        im_info = img_meta_by_id[iid]
        tile = select_adaptive_tile(int(im_info["width"]), int(im_info["height"]))
        cfg_name = TILE_TO_SAHI_O20_C25[tile]
        adaptive_tile_hist[tile] += 1
        adaptive_preds_by_img[iid] = preds_by_cfg[cfg_name][iid]
        adaptive_lats.append(latency_by_cfg[cfg_name][iid])
        adaptive_tiles_total += tiles_by_cfg[cfg_name][iid]
        adaptive_peak_vram = max(adaptive_peak_vram, float(meta_by_cfg[cfg_name]["peak_vram_mb"]))
        adaptive_scores[iid] = float(
            sum(
                d["conf"]
                for d in find_unmatched_aux_boxes(
                    preds_by_cfg["v2_dev_res_640"][iid],
                    adaptive_preds_by_img[iid],
                    small_only=True,
                )
            )
        )

    m05_rec_fn, m05_rec_fp = _evaluate_recovery_for_pool(
        image_ids, baseline_evals, gt_by_img, preds_by_cfg["v2_dev_res_640"], adaptive_preds_by_img
    )
    m05_ev = evaluate_method(
        "M05_Adaptive_SAHI",
        _rank_records(image_ids, adaptive_scores, baseline_evals),
        budgets=DEFAULT_BUDGETS,
        baseline_yields=baseline_yields,
        tp_small=tp_small,
        fn_small=fn_small,
        recovered_fn_small=m05_rec_fn,
        recovery_fp=m05_rec_fp,
        bin_counts=bin_counts,
        latencies_ms=adaptive_lats,
        total_s=float(sum(adaptive_lats) / 1000.0),
        peak_vram_mb=adaptive_peak_vram,
        forward_passes=adaptive_tiles_total,
        tiles=adaptive_tiles_total,
    )
    methods_summary.append(
        _build_method_summary(
            "M05_Adaptive_SAHI",
            "Adaptive-SAHI",
            "Adaptive SAHI tile={160..480} o20 c25 via clip(round(0.5*min(w,h)),160,480)",
            m05_ev,
            ref_sahi_total_s,
            extra={"tile_histogram": {str(k): int(v) for k, v in sorted(adaptive_tile_hist.items())}},
        )
    )

    # ------------------------------------------------------------------
    # M06: Hybrid Failure Mining (2-3 signal rank fusion without overfitting)
    # ------------------------------------------------------------------
    # Variant A: Adaptive SAHI S02 + S05 (res_640 density)
    r_adap = _normalized_ranks([adaptive_scores[i] for i in image_ids])
    r_960 = _normalized_ranks(
        [
            float(
                sum(
                    d["conf"]
                    for d in find_unmatched_aux_boxes(
                        preds_by_cfg["v2_dev_res_640"][i],
                        preds_by_cfg["v2_dev_res_960"][i],
                        small_only=True,
                    )
                )
            )
            for i in image_ids
        ]
    )
    m06_scores = {
        iid: (0.5 * r_adap[idx] + 0.5 * r_s05[idx])
        for idx, iid in enumerate(image_ids)
    }
    m06_lats = [adaptive_lats[idx] + latency_by_cfg["v2_dev_res_640"][iid] for idx, iid in enumerate(image_ids)]
    m06_ev = evaluate_method(
        "M06_Hybrid_Fusion",
        _rank_records(image_ids, m06_scores, baseline_evals),
        budgets=DEFAULT_BUDGETS,
        baseline_yields=baseline_yields,
        tp_small=tp_small,
        fn_small=fn_small,
        recovered_fn_small=m05_rec_fn,
        recovery_fp=m05_rec_fp,
        bin_counts=bin_counts,
        latencies_ms=m06_lats,
        total_s=float(sum(m06_lats) / 1000.0),
        peak_vram_mb=max(adaptive_peak_vram, float(meta_by_cfg["v2_dev_res_640"]["peak_vram_mb"])),
        forward_passes=adaptive_tiles_total + int(meta_by_cfg["v2_dev_res_640"]["forward_passes"]),
        tiles=adaptive_tiles_total + int(meta_by_cfg["v2_dev_res_640"]["total_tiles"]),
    )
    methods_summary.append(
        _build_method_summary(
            "M06_Hybrid_Fusion",
            "Hybrid",
            "Rank fusion: 0.5*Rank(Adaptive_SAHI_S02) + 0.5*Rank(S05_Density)",
            m06_ev,
            ref_sahi_total_s,
        )
    )

    # Variant B: 3-signal fusion (Adaptive SAHI S02 + res_960 S02 + S05)
    m06_3sig_scores = {
        iid: (r_adap[idx] + r_960[idx] + r_s05[idx]) / 3.0
        for idx, iid in enumerate(image_ids)
    }
    m06_3sig_lats = [
        m06_lats[idx] + latency_by_cfg["v2_dev_res_960"][iid]
        for idx, iid in enumerate(image_ids)
    ]
    m06_3sig_ev = evaluate_method(
        "M06_Hybrid_3Signal",
        _rank_records(image_ids, m06_3sig_scores, baseline_evals),
        budgets=DEFAULT_BUDGETS,
        baseline_yields=baseline_yields,
        tp_small=tp_small,
        fn_small=fn_small,
        recovered_fn_small=m05_rec_fn,
        recovery_fp=m05_rec_fp,
        bin_counts=bin_counts,
        latencies_ms=m06_3sig_lats,
        total_s=float(sum(m06_3sig_lats) / 1000.0),
        peak_vram_mb=max(adaptive_peak_vram, float(meta_by_cfg["v2_dev_res_960"]["peak_vram_mb"])),
        forward_passes=adaptive_tiles_total + 80,
        tiles=adaptive_tiles_total + 80,
    )
    methods_summary.append(
        _build_method_summary(
            "M06_Hybrid_3Signal",
            "Hybrid",
            "Rank fusion: (Adaptive_SAHI_S02 + res_960_S02 + S05)/3",
            m06_3sig_ev,
            ref_sahi_total_s,
        )
    )

    # ------------------------------------------------------------------
    # M07: Cost-Aware Cascade Mining (Stage 1: res_640 + lowconf_005; Stage 2: Adaptive SAHI on B%)
    # ------------------------------------------------------------------
    # Stage 1 risk score: normalized rank(lowconf_small_unmatched) + normalized rank(S05_density)
    r_low_small = _normalized_ranks([m02_scores[i] for i in image_ids])
    stage1_risk: dict[int, float] = {
        iid: 0.5 * r_low_small[idx] + 0.5 * r_s05[idx]
        for idx, iid in enumerate(image_ids)
    }
    zero_pred_ids = sorted(
        [iid for iid in image_ids if per_img_signals[iid]["S05"] == 0.0]
    )
    nonzero_pred_ids = sorted(
        [iid for iid in image_ids if per_img_signals[iid]["S05"] > 0.0],
        key=lambda iid: (-stage1_risk[iid], iid),
    )

    cascade_results: list[dict[str, Any]] = []
    for budget_pct in (25, 50, 75, 100):
        n_stage2 = max(1, int(round(len(image_ids) * (budget_pct / 100.0))))
        # Pre-locked exploration quota: 20% of Stage 2 budget reserved for 0-pred images (min 1 if any)
        n_explore = min(len(zero_pred_ids), max(1, int(round(0.20 * n_stage2)))) if zero_pred_ids else 0
        n_exploit = min(len(nonzero_pred_ids), n_stage2 - n_explore)
        # If nonzero exhausted, fill remaining from zero_pred
        if n_exploit + n_explore < n_stage2:
            n_explore = min(len(zero_pred_ids), n_stage2 - n_exploit)

        explore_selected = zero_pred_ids[:n_explore]
        exploit_selected = nonzero_pred_ids[:n_exploit]
        stage2_set = set(explore_selected + exploit_selected)

        # Stage 2 runs Adaptive SAHI only on stage2_set; others keep Stage 1 score
        final_scores: dict[int, float] = {}
        cascade_lats: list[float] = []
        cascade_aux_by_img: dict[int, list[dict[str, Any]]] = {}
        cascade_tiles = 0
        cascade_fwd = 0

        for idx, iid in enumerate(image_ids):
            # Stage 1 uses lowconf_005 (1 forward pass gives both conf>=0.30 and 0.05..0.30)
            s1_lat = latency_by_cfg["v2_dev_lowconf_005"][iid]
            cascade_fwd += 1
            cascade_tiles += 1
            if iid in stage2_set:
                # Stage 2 adds Adaptive SAHI; boost shortlisted items above non-shortlisted by +10.0 + SAHI score
                im_info = img_meta_by_id[iid]
                tile = select_adaptive_tile(int(im_info["width"]), int(im_info["height"]))
                cfg_name = TILE_TO_SAHI_O20_C25[tile]
                s2_lat = latency_by_cfg[cfg_name][iid]
                s2_tiles = tiles_by_cfg[cfg_name][iid]
                cascade_lats.append(s1_lat + s2_lat)
                cascade_fwd += s2_tiles
                cascade_tiles += s2_tiles
                cascade_aux_by_img[iid] = adaptive_preds_by_img[iid]
                # Rank within Stage 2 by Adaptive SAHI S02 (plus tiny Stage 1 tiebreaker)
                final_scores[iid] = 10.0 + adaptive_scores[iid] + 0.01 * stage1_risk[iid]
            else:
                cascade_lats.append(s1_lat)
                cascade_aux_by_img[iid] = m02_aux_by_img[iid]
                final_scores[iid] = stage1_risk[iid]

        rec_fn, rec_fp = _evaluate_recovery_for_pool(
            image_ids, baseline_evals, gt_by_img, preds_by_cfg["v2_dev_res_640"], cascade_aux_by_img
        )
        mid = f"M07_Cascade_B{budget_pct}"
        ev_c = evaluate_method(
            mid,
            _rank_records(image_ids, final_scores, baseline_evals),
            budgets=DEFAULT_BUDGETS,
            baseline_yields=baseline_yields,
            tp_small=tp_small,
            fn_small=fn_small,
            recovered_fn_small=rec_fn,
            recovery_fp=rec_fp,
            bin_counts=bin_counts,
            latencies_ms=cascade_lats,
            total_s=float(sum(cascade_lats) / 1000.0),
            peak_vram_mb=max(adaptive_peak_vram, float(meta_by_cfg["v2_dev_lowconf_005"]["peak_vram_mb"])),
            forward_passes=cascade_fwd,
            tiles=cascade_tiles,
        )
        row = _build_method_summary(
            mid,
            "Cascade",
            f"Stage1(lowconf_005+S05) -> Stage2(Adaptive SAHI top {budget_pct}%, 20% 0-pred quota)",
            ev_c,
            ref_sahi_total_s,
            extra={
                "budget_pct": budget_pct,
                "stage2_images": len(stage2_set),
                "exploration_images": len(explore_selected),
            },
        )
        cascade_results.append(row)
        methods_summary.append(row)

    # ------------------------------------------------------------------
    # Pareto Frontier Analysis (X = p50_ms and total_s, Y = yield_at_10 and ap_ranking)
    # ------------------------------------------------------------------
    pareto_p50_yield10 = compute_pareto_frontier(methods_summary, x_key="p50_ms", y_key="yield_at_10")
    pareto_totals_yield10 = compute_pareto_frontier(methods_summary, x_key="total_s", y_key="yield_at_10")
    pareto_p50_ap = compute_pareto_frontier(methods_summary, x_key="p50_ms", y_key="ap_ranking")
    pareto_totals_ap = compute_pareto_frontier(methods_summary, x_key="total_s", y_key="ap_ranking")

    report = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "30d",
            "owner": "A05-A06",
            "created": "2026-11-30",
            "expires": "2026-12-30",
        },
        "dataset": "DEV (data/dev/annotations_dev.json)",
        "num_images": len(image_ids),
        "baseline_res_640": {
            "small_person_total": tp_small + fn_small,
            "small_person_tp": tp_small,
            "small_person_fn": fn_small,
            "small_person_recall": tp_small / float(tp_small + fn_small),
            "small_person_fn_rate": fn_small / float(tp_small + fn_small),
            "fn_images": sum(1 for iid in image_ids if baseline_evals[iid].small_fn > 0),
            "base_rate": sum(1 for iid in image_ids if baseline_evals[iid].small_fn > 0) / float(len(image_ids)),
            "reference_sahi_config": ref_sahi_name,
            "reference_sahi_total_s": ref_sahi_total_s,
        },
        "mining_scores_s01_s07": signal_eval,
        "sahi_sensitivity": sahi_sensitivity,
        "cascade_budgets": cascade_results,
        "methods": methods_summary,
        "pareto": {
            "p50_ms_vs_yield_at_10": [p["method_id"] for p in pareto_p50_yield10],
            "total_s_vs_yield_at_10": [p["method_id"] for p in pareto_totals_yield10],
            "p50_ms_vs_ap_ranking": [p["method_id"] for p in pareto_p50_ap],
            "total_s_vs_ap_ranking": [p["method_id"] for p in pareto_totals_ap],
        },
    }

    if output_json_path is not None:
        assert_dev_only_path(output_json_path)
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        with output_json_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    if charts_dir is not None:
        assert_dev_only_path(charts_dir)
        charts_dir.mkdir(parents=True, exist_ok=True)
        _generate_pareto_chart(methods_summary, pareto_totals_ap, pareto_totals_yield10, charts_dir / "mining_pareto.png")
        _generate_yield_vs_budget_chart(methods_summary, charts_dir / "yield_vs_budget.png")

    return report


def _generate_pareto_chart(
    methods: Sequence[Mapping[str, Any]],
    pareto_ap: Sequence[Mapping[str, Any]],
    pareto_y10: Sequence[Mapping[str, Any]],
    out_path: Path,
) -> None:
    """Generate Light Mode 2-panel Pareto frontier chart (total_s vs Yield@10 and AP Ranking)."""
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white"})
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=150)

    family_colors = {
        "Baseline": "#64748b",
        "Single-Pass": "#0284c7",
        "Multi-Res": "#7c3aed",
        "Fixed-SAHI": "#ea580c",
        "Adaptive-SAHI": "#16a34a",
        "Hybrid": "#db2777",
        "Cascade": "#dc2626",
    }

    panels = [
        (axes[0], "yield_at_10", "Yield@10 (Fraction of Top-10 with FN)", pareto_y10, "(A) Compute Time vs Yield@10"),
        (axes[1], "ap_ranking", "AP Ranking (Image-level Mining)", pareto_ap, "(B) Compute Time vs AP Ranking"),
    ]

    for ax, y_key, y_label, frontier, title in panels:
        plotted_families: set[str] = set()
        for m in methods:
            fam = str(m["family"])
            color = family_colors.get(fam, "#334155")
            label = fam if fam not in plotted_families else None
            plotted_families.add(fam)
            ax.scatter(
                m["total_s"],
                m[y_key],
                c=color,
                s=75,
                alpha=0.88,
                edgecolors="#0f172a",
                linewidths=0.7,
                label=label,
                zorder=3,
            )

        # Highlight Pareto frontier
        f_sorted = sorted(frontier, key=lambda p: p["total_s"])
        fx = [p["total_s"] for p in f_sorted]
        fy = [p[y_key] for p in f_sorted]
        ax.plot(fx, fy, color="#dc2626", linestyle="--", linewidth=2.0, label="Pareto Frontier", zorder=4)
        for p in f_sorted:
            ax.scatter(
                p["total_s"],
                p[y_key],
                s=140,
                facecolors="none",
                edgecolors="#dc2626",
                linewidths=2.0,
                zorder=5,
            )
            ax.annotate(
                p["method_id"].replace("M04_SAHI_", "SAHI_").replace("M07_Cascade_", "Casc_"),
                (p["total_s"], p[y_key]),
                textcoords="offset points",
                xytext=(6, 5),
                fontsize=8,
                fontweight="bold",
                color="#0f172a",
            )

        ax.set_title(title, fontsize=12, fontweight="bold", color="#0f172a")
        ax.set_xlabel("Total Compute Time on DEV 40 Images (s)", fontsize=10, color="#1e293b")
        ax.set_ylabel(y_label, fontsize=10, color="#1e293b")
        ax.grid(True, linestyle=":", alpha=0.5, color="#cbd5e1")
        ax.set_ylim(-0.03, 1.05)

    axes[0].legend(loc="lower right", fontsize=8, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    axes[1].legend(loc="lower right", fontsize=8, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    fig.suptitle("Protocol V2 DEV Tournament: Compute-Quality Pareto Frontier (40 Images)", fontsize=13, fontweight="bold", color="#0f172a")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _generate_yield_vs_budget_chart(methods: Sequence[Mapping[str, Any]], out_path: Path) -> None:
    """Generate Light Mode Yield@K chart for K=5, 10, 20, 30 across representative M00-M07."""
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

    # Pick representative method per family M00-M07
    best_sahi = max(
        [m for m in methods if m["family"] == "Fixed-SAHI"],
        key=lambda m: (m["ap_ranking"], m["yield_at_10"], -m["total_s"]),
    )
    best_casc = max(
        [m for m in methods if m["family"] == "Cascade"],
        key=lambda m: (m["ap_ranking"], m["yield_at_10"], -m["total_s"]),
    )
    target_ids = [
        "M00_Random",
        "M01_PersonDensity",
        "M02_LowConf_Small",
        "M03_MultiRes_960",
        best_sahi["method_id"],
        "M05_Adaptive_SAHI",
        "M06_Hybrid_Fusion",
        best_casc["method_id"],
    ]
    by_id = {m["method_id"]: m for m in methods}
    ks = [5, 10, 20, 30]
    markers = ["o", "s", "^", "D", "v", "P", "*", "X"]

    for idx, mid in enumerate(target_ids):
        if mid not in by_id:
            continue
        m = by_id[mid]
        ys = [m[f"yield_at_{k}"] for k in ks]
        ax.plot(ks, ys, marker=markers[idx % len(markers)], linewidth=2.0, markersize=7, label=mid)

    ax.axhline(0.15, color="#94a3b8", linestyle="--", linewidth=1.2, label="DEV Base Rate (6/40 = 0.15)")
    ax.set_xticks(ks)
    ax.set_xlabel("Review Budget K (Top-K Ranked Images)", fontsize=11, color="#1e293b")
    ax.set_ylabel("Yield@K (Fraction with >=1 Small-Person FN)", fontsize=11, color="#1e293b")
    ax.set_title("DEV Yield@K Across Methods M00-M07 (K = 5, 10, 20, 30)", fontsize=13, fontweight="bold", color="#0f172a")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle=":", alpha=0.6, color="#cbd5e1")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Protocol V2 DEV Method Tournament.")
    parser.add_argument("--dev-ann", type=Path, default=REPO_ROOT / "data/dev/annotations_dev.json")
    parser.add_argument("--artifacts-dir", type=Path, default=REPO_ROOT / "artifacts")
    parser.add_argument("--output-json", type=Path, default=REPO_ROOT / "reports/v2_dev_tournament.json")
    parser.add_argument("--charts-dir", type=Path, default=REPO_ROOT / "evidence/charts")
    args = parser.parse_args()

    report = run_dev_tournament(
        dev_ann_path=args.dev_ann,
        artifacts_dir=args.artifacts_dir,
        output_json_path=args.output_json,
        charts_dir=args.charts_dir,
    )
    print(f"Tournament completed: {len(report['methods'])} method variants evaluated.")
    print("Pareto (total_s vs Yield@10):", report["pareto"]["total_s_vs_yield_at_10"])
    print("Pareto (total_s vs AP):", report["pareto"]["total_s_vs_ap_ranking"])


if __name__ == "__main__":
    main()

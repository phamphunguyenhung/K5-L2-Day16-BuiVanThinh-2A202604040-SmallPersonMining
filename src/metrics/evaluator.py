# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A03-A04
# @created: 2026-11-30
# @expires: never
"""M38-style Metric Framework for Protocol V2."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import spearmanr

from src.protocol.matching import HEIGHT_BINS

DEFAULT_BUDGETS: tuple[int, ...] = (5, 10, 20, 30)
DEFAULT_REVIEW_SEC_PER_IMAGE: float = 45.0


# ---------------------------------------------------------------------------
# 1. Image-level mining metrics
# ---------------------------------------------------------------------------

def compute_yield_at_k(ranked_fn_flags: Sequence[bool | int], k: int) -> float:
    """Fraction of top-K ranked images with >= 1 confirmed FN small person."""
    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}")
    top_k = list(ranked_fn_flags[:k])
    if not top_k:
        return 0.0
    return sum(1 for flag in top_k if bool(flag)) / float(k)


def compute_delta_yield(yield_method: float, yield_baseline: float) -> float:
    """Difference Yield@K(method) - Yield@K(baseline)."""
    return float(yield_method) - float(yield_baseline)


def compute_lift_at_k(yield_at_k: float, base_rate: float) -> float:
    """Ratio Yield@K / base_rate (returns 0.0 when base_rate <= 0)."""
    if base_rate <= 0.0:
        return 0.0
    return float(yield_at_k) / float(base_rate)


def compute_ap_ranking(ranked_fn_flags: Sequence[bool | int]) -> float:
    """Average Precision of a ranked list where positive = image has >= 1 FN."""
    flags = [1 if bool(f) else 0 for f in ranked_fn_flags]
    total_pos = sum(flags)
    if total_pos == 0:
        return 0.0

    tp_so_far = 0
    precisions: list[float] = []
    for idx, rel in enumerate(flags, start=1):
        if rel == 1:
            tp_so_far += 1
            precisions.append(tp_so_far / float(idx))
    return sum(precisions) / float(total_pos)


def compute_spearman_rho(scores: Sequence[float], targets: Sequence[float]) -> float:
    """Spearman rank correlation between method priority scores and FN counts."""
    if len(scores) != len(targets):
        raise ValueError(f"Length mismatch: {len(scores)} vs {len(targets)}")
    if len(scores) < 2:
        return 0.0
    s_arr = np.asarray(scores, dtype=np.float64)
    t_arr = np.asarray(targets, dtype=np.float64)
    if np.all(s_arr == s_arr[0]) or np.all(t_arr == t_arr[0]):
        return 0.0
    res = spearmanr(s_arr, t_arr)
    rho = float(res.statistic)
    return 0.0 if math.isnan(rho) else rho


def evaluate_image_mining(
    ranked_records: Sequence[Mapping[str, Any]],
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    baseline_yields: Mapping[int, float] | None = None,
    total_pool_images: int | None = None,
    total_pool_fn_images: int | None = None,
) -> dict[str, Any]:
    """Compute image-level mining metrics over a ranked list of pool images.

    Each item in `ranked_records` should contain:
      - `score`: float (priority score, descending order)
      - `fn_count` (or `small_fn`): int >= 0
      - optional `has_fn`: bool (defaults to fn_count > 0)
    """
    fn_counts = [int(r.get("fn_count", r.get("small_fn", 0))) for r in ranked_records]
    fn_flags = [bool(r.get("has_fn", c > 0)) for r, c in zip(ranked_records, fn_counts)]
    scores = [float(r.get("score", 0.0)) for r in ranked_records]

    n_pool = total_pool_images if total_pool_images is not None else len(ranked_records)
    n_fn_pool = total_pool_fn_images if total_pool_fn_images is not None else sum(1 for f in fn_flags if f)
    base_rate = (n_fn_pool / float(n_pool)) if n_pool > 0 else 0.0

    yield_by_k: dict[int, float] = {}
    delta_yield_by_k: dict[int, float] = {}
    lift_by_k: dict[int, float] = {}

    for k in budgets:
        y_k = compute_yield_at_k(fn_flags, k)
        yield_by_k[k] = y_k
        lift_by_k[k] = compute_lift_at_k(y_k, base_rate)
        if baseline_yields is not None and k in baseline_yields:
            delta_yield_by_k[k] = compute_delta_yield(y_k, baseline_yields[k])

    return {
        "pool_size": n_pool,
        "pool_fn_images": n_fn_pool,
        "base_rate": base_rate,
        "yield_at_k": yield_by_k,
        "delta_yield_at_k": delta_yield_by_k,
        "lift_at_k": lift_by_k,
        "ap_ranking": compute_ap_ranking(fn_flags),
        "spearman_rho": compute_spearman_rho(scores, fn_counts),
    }


# ---------------------------------------------------------------------------
# 2. Object-level detection & recovery metrics
# ---------------------------------------------------------------------------

def compute_small_person_recall(tp_small: int, fn_small: int) -> float:
    """Recall on small persons (0 < h < 32 px)."""
    total = tp_small + fn_small
    return (tp_small / float(total)) if total > 0 else 0.0


def compute_small_person_fn_rate(tp_small: int, fn_small: int) -> float:
    """False-negative rate on small persons (1 - Recall)."""
    total = tp_small + fn_small
    return (fn_small / float(total)) if total > 0 else 0.0


def compute_fn_recovery_rate(recovered_fn_small: int, total_fn_small: int) -> float:
    """Fraction of baseline small-person FNs recovered by auxiliary/recovery pass."""
    return (recovered_fn_small / float(total_fn_small)) if total_fn_small > 0 else 0.0


def compute_recovery_precision(recovered_tp: int, recovery_fp: int) -> float:
    """Precision among newly proposed recovery detections."""
    denom = recovered_tp + recovery_fp
    return (recovered_tp / float(denom)) if denom > 0 else 0.0


def compute_recovery_f1(recovery_precision: float, fn_recovery_rate: float) -> float:
    """Harmonic mean of Recovery Precision and FN Recovery Rate."""
    denom = recovery_precision + fn_recovery_rate
    if denom <= 0.0:
        return 0.0
    return 2.0 * recovery_precision * fn_recovery_rate / denom


def compute_per_height_bin_fn_rate(
    bin_counts: Mapping[str, Mapping[str, int]],
) -> dict[str, float]:
    """Compute FN rate per height bin from {bin_name: {'total': int, 'fn': int}}."""
    result: dict[str, float] = {}
    for bin_name, _, _ in HEIGHT_BINS:
        stats = bin_counts.get(bin_name, {})
        total = int(stats.get("total", 0))
        fn = int(stats.get("fn", 0))
        result[bin_name] = (fn / float(total)) if total > 0 else 0.0
    return result


def evaluate_object_detection_and_recovery(
    tp_small: int,
    fn_small: int,
    recovered_fn_small: int = 0,
    recovery_fp: int = 0,
    bin_counts: Mapping[str, Mapping[str, int]] | None = None,
) -> dict[str, Any]:
    """Compute all object-level detection and FN recovery metrics."""
    recall = compute_small_person_recall(tp_small, fn_small)
    fn_rate = compute_small_person_fn_rate(tp_small, fn_small)
    rec_rate = compute_fn_recovery_rate(recovered_fn_small, fn_small)
    rec_prec = compute_recovery_precision(recovered_fn_small, recovery_fp)
    rec_f1 = compute_recovery_f1(rec_prec, rec_rate)
    per_bin_fn = compute_per_height_bin_fn_rate(bin_counts or {})

    return {
        "small_person_total": tp_small + fn_small,
        "small_person_tp": tp_small,
        "small_person_fn": fn_small,
        "small_person_recall": recall,
        "small_person_fn_rate": fn_rate,
        "recovered_fn_small": recovered_fn_small,
        "recovery_fp": recovery_fp,
        "fn_recovery_rate": rec_rate,
        "recovery_precision": rec_prec,
        "recovery_f1": rec_f1,
        "per_height_bin_fn_rate": per_bin_fn,
    }


# ---------------------------------------------------------------------------
# 3. Efficiency metrics
# ---------------------------------------------------------------------------

def evaluate_efficiency(
    latencies_ms: Sequence[float],
    total_s: float | None = None,
    peak_vram_mb: float = 0.0,
    forward_passes: int = 0,
    tiles: int = 0,
) -> dict[str, Any]:
    """Compute latency percentiles, throughput, VRAM, forward passes, and tile counts."""
    arr = np.asarray(latencies_ms, dtype=np.float64)
    if arr.size > 0:
        p50_ms = float(np.percentile(arr, 50))
        p95_ms = float(np.percentile(arr, 95))
        inferred_total_s = float(np.sum(arr) / 1000.0)
    else:
        p50_ms = 0.0
        p95_ms = 0.0
        inferred_total_s = 0.0

    wall_s = float(total_s) if total_s is not None else inferred_total_s
    num_images = int(arr.size)
    throughput_ips = (num_images / wall_s) if wall_s > 0.0 and num_images > 0 else 0.0

    return {
        "num_images": num_images,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "throughput_ips": throughput_ips,
        "total_s": wall_s,
        "peak_vram_mb": float(peak_vram_mb),
        "forward_passes": int(forward_passes),
        "tiles": int(tiles),
    }


# ---------------------------------------------------------------------------
# 4. Annotation efficiency metrics
# ---------------------------------------------------------------------------

def evaluate_annotation_efficiency(
    ranked_records: Sequence[Mapping[str, Any]],
    budget: int = 30,
    review_sec_per_image: float = DEFAULT_REVIEW_SEC_PER_IMAGE,
) -> dict[str, Any]:
    """Compute human-in-the-loop annotation efficiency for a review budget K."""
    if budget <= 0:
        raise ValueError(f"budget must be > 0, got {budget}")
    if review_sec_per_image <= 0:
        raise ValueError(f"review_sec_per_image must be > 0, got {review_sec_per_image}")

    reviewed = list(ranked_records[:budget])
    n_reviewed = len(reviewed)
    fn_counts = [int(r.get("fn_count", r.get("small_fn", 0))) for r in reviewed]
    confirmed_fn_images = sum(1 for r, c in zip(reviewed, fn_counts) if bool(r.get("has_fn", c > 0)))
    confirmed_fn_boxes = sum(fn_counts)

    scale_30 = (30.0 / float(n_reviewed)) if n_reviewed > 0 else 0.0
    confirmed_fn_images_per_30 = confirmed_fn_images * scale_30
    confirmed_fn_boxes_per_30 = confirmed_fn_boxes * scale_30

    images_per_discovery = (
        (n_reviewed / float(confirmed_fn_images)) if confirmed_fn_images > 0 else math.inf
    )
    review_hours = (n_reviewed * float(review_sec_per_image)) / 3600.0
    verified_discoveries_per_hour = (
        (confirmed_fn_images / review_hours) if review_hours > 0.0 else 0.0
    )

    return {
        "budget": budget,
        "reviewed_images": n_reviewed,
        "review_sec_per_image": float(review_sec_per_image),
        "confirmed_fn_images": confirmed_fn_images,
        "confirmed_fn_boxes": confirmed_fn_boxes,
        "confirmed_fn_images_per_30": confirmed_fn_images_per_30,
        "confirmed_fn_boxes_per_30": confirmed_fn_boxes_per_30,
        "images_per_discovery": images_per_discovery,
        "review_hours": review_hours,
        "verified_discoveries_per_hour": verified_discoveries_per_hour,
    }


def evaluate_method(
    method_id: str,
    ranked_records: Sequence[Mapping[str, Any]],
    *,
    budgets: Sequence[int] = DEFAULT_BUDGETS,
    baseline_yields: Mapping[int, float] | None = None,
    tp_small: int = 0,
    fn_small: int = 0,
    recovered_fn_small: int = 0,
    recovery_fp: int = 0,
    bin_counts: Mapping[str, Mapping[str, int]] | None = None,
    latencies_ms: Sequence[float] = (),
    total_s: float | None = None,
    peak_vram_mb: float = 0.0,
    forward_passes: int = 0,
    tiles: int = 0,
    annotation_budget: int = 30,
    review_sec_per_image: float = DEFAULT_REVIEW_SEC_PER_IMAGE,
) -> dict[str, Any]:
    """Run all 4 M38-style metric families for a single tournament method."""
    return {
        "method_id": method_id,
        "image_mining": evaluate_image_mining(
            ranked_records,
            budgets=budgets,
            baseline_yields=baseline_yields,
        ),
        "object_detection_recovery": evaluate_object_detection_and_recovery(
            tp_small=tp_small,
            fn_small=fn_small,
            recovered_fn_small=recovered_fn_small,
            recovery_fp=recovery_fp,
            bin_counts=bin_counts,
        ),
        "efficiency": evaluate_efficiency(
            latencies_ms=latencies_ms,
            total_s=total_s,
            peak_vram_mb=peak_vram_mb,
            forward_passes=forward_passes,
            tiles=tiles,
        ),
        "annotation_efficiency": evaluate_annotation_efficiency(
            ranked_records=ranked_records,
            budget=annotation_budget,
            review_sec_per_image=review_sec_per_image,
        ),
    }

# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: R03-R05
# @created: 2026-11-30
# @expires: never
"""R03 (WBF + Sliver + IoA suppression) and R05 (Crowd-Proxy Damped S02) for PedMine V3."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cvat_refactor import compute_ioa_smaller_xywh, suppress_sahi_fragments  # noqa: E402
from src.methods.tournament import (  # noqa: E402
    BASELINE_CONF_THRESH,
    MATCH_IOU_THRESH,
    PERSON_CATEGORY_ID,
    _evaluate_recovery_for_pool,
    _extract_image_detections,
    _rank_records,
    assert_dev_only_path,
    find_unmatched_aux_boxes,
)
from src.metrics.evaluator import (  # noqa: E402
    DEFAULT_BUDGETS,
    evaluate_image_mining,
    evaluate_object_detection_and_recovery,
)
from src.protocol.matching import (  # noqa: E402
    SMALL_PERSON_MAX_HEIGHT,
    compute_iou_xywh,
    evaluate_image_matching,
    is_valid_bbox_xywh,
)

DEFAULT_THINH_DEV_GT = Path(
    r"C:\Users\ppnh1\Downloads\DeA_data_coco200_dongnguoi\labels_dev\instances_dev.json"
)


def _assert_safe_dev_path(path: Path) -> None:
    """Enforce strict anti-leakage: forbid any POOL or private_gt paths."""
    assert_dev_only_path(path)
    norm = str(path.resolve()).replace("\\", "/").lower()
    if "labels_pool_locked" in norm or "instances_pool.json" in norm:
        raise PermissionError(f"ANTI-LEAKAGE VIOLATION: Forbidden POOL GT path {path}")


def _load_dev_json(path: Path) -> dict[str, Any]:
    _assert_safe_dev_path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _normalize_det(det: Mapping[str, Any]) -> dict[str, Any] | None:
    """Normalize a detection mapping to {'bbox': [x,y,w,h], 'conf': float, 'height_px': float}."""
    if "bbox_xywh" in det:
        bbox = [float(v) for v in det["bbox_xywh"]]
    elif "bbox" in det:
        bbox = [float(v) for v in det["bbox"]]
    elif "bbox_xyxy" in det:
        x1, y1, x2, y2 = det["bbox_xyxy"]
        bbox = [float(x1), float(y1), float(x2) - float(x1), float(y2) - float(y1)]
    else:
        return None
    if not is_valid_bbox_xywh(bbox):
        return None
    conf = float(det.get("confidence", det.get("conf", det.get("score", 0.0))))
    if not math.isfinite(conf):
        return None
    return {
        "bbox": bbox,
        "conf": conf,
        "height_px": float(det.get("height_px", bbox[3])),
    }


def is_extreme_sliver(bbox: Sequence[float]) -> bool:
    """Return True if a small box (h < 32) is an extreme aspect-ratio sliver.

    Drops boxes with ``w/h > 2.0`` or ``h/w > 5.5`` with ``min(w, h) < 4.0``.
    """
    if not is_valid_bbox_xywh(bbox):
        return True
    w = float(bbox[2])
    h = float(bbox[3])
    if h >= SMALL_PERSON_MAX_HEIGHT:
        return False
    if w / h > 2.0:
        return True
    if h / w > 5.5 and min(w, h) < 4.0:
        return True
    return False


def weighted_boxes_fusion_sahi(
    aux_detections: Sequence[Mapping[str, Any]],
    *,
    iou_thresh: float = MATCH_IOU_THRESH,
    ioa_thresh: float = MATCH_IOU_THRESH,
    conf_thresh: float = 0.0,
) -> list[dict[str, Any]]:
    """Fuse overlapping SAHI detections (IoU >= 0.50 or IoA >= 0.50) weighted by conf."""
    eligible: list[dict[str, Any]] = []
    for det in aux_detections:
        nd = _normalize_det(det)
        if nd is None or nd["conf"] < conf_thresh:
            continue
        eligible.append(nd)

    eligible.sort(key=lambda d: (-d["conf"], d["bbox"][0], d["bbox"][1]))

    clusters: list[dict[str, Any]] = []
    for cand in eligible:
        cbox = cand["bbox"]
        cconf = cand["conf"]
        best_idx = -1
        best_score = -1.0

        for idx, cl in enumerate(clusters):
            fbox = cl["fused_bbox"]
            iou = compute_iou_xywh(cbox, fbox)
            ioa = compute_ioa_smaller_xywh(cbox, fbox)
            if iou >= iou_thresh or ioa >= ioa_thresh:
                score = max(iou, ioa)
                if score > best_score:
                    best_score = score
                    best_idx = idx

        if best_idx < 0:
            clusters.append(
                {
                    "members": [cand],
                    "weight_sum": cconf,
                    "weighted_coords": [c * cconf for c in cbox],
                    "fused_bbox": list(cbox),
                    "max_conf": cconf,
                }
            )
        else:
            cl = clusters[best_idx]
            cl["members"].append(cand)
            cl["weight_sum"] += cconf
            for k in range(4):
                cl["weighted_coords"][k] += cbox[k] * cconf
            denom = cl["weight_sum"]
            if denom > 0.0:
                cl["fused_bbox"] = [cl["weighted_coords"][k] / denom for k in range(4)]
            else:
                n = float(len(cl["members"]))
                cl["fused_bbox"] = [
                    sum(m["bbox"][k] for m in cl["members"]) / n for k in range(4)
                ]
            if cconf > cl["max_conf"]:
                cl["max_conf"] = cconf

    fused: list[dict[str, Any]] = []
    for cl in clusters:
        fbox = cl["fused_bbox"]
        fused.append(
            {
                "bbox": fbox,
                "conf": float(cl["max_conf"]),
                "height_px": float(fbox[3]),
                "cluster_count": len(cl["members"]),
            }
        )
    fused.sort(key=lambda d: -d["conf"])
    return fused


def apply_wbf_and_ioa_filter(
    aux_detections: Sequence[Mapping[str, Any]],
    base_detections: Sequence[Mapping[str, Any]],
    *,
    iou_thresh: float = MATCH_IOU_THRESH,
    ioa_thresh: float = MATCH_IOU_THRESH,
    base_conf_thresh: float = BASELINE_CONF_THRESH,
    aux_conf_thresh: float = 0.0,
) -> list[dict[str, Any]]:
    """R03 post-processing: WBF across SAHI tiles, sliver filter, and IoA+IoU suppression vs YOLO."""
    fused = weighted_boxes_fusion_sahi(
        aux_detections,
        iou_thresh=iou_thresh,
        ioa_thresh=ioa_thresh,
        conf_thresh=aux_conf_thresh,
    )

    sliver_filtered = [det for det in fused if not is_extreme_sliver(det["bbox"])]

    eligible_base: list[dict[str, Any]] = []
    for det in base_detections:
        nd = _normalize_det(det)
        if nd is not None and nd["conf"] >= base_conf_thresh:
            eligible_base.append(nd)

    cleaned: list[dict[str, Any]] = []
    for cand in sliver_filtered:
        cbox = cand["bbox"]
        suppressed = any(
            compute_iou_xywh(cbox, bdet["bbox"]) >= iou_thresh
            or compute_ioa_smaller_xywh(cbox, bdet["bbox"]) >= ioa_thresh
            for bdet in eligible_base
        )
        if not suppressed:
            cleaned.append(cand)

    return cleaned


def build_crowd_proxy_mask(
    detections: Sequence[Mapping[str, Any]],
    *,
    max_dist_px: float = 96.0,
    min_cluster_size: int = 5,
    small_only: bool = True,
) -> tuple[list[bool], list[int]]:
    """Identify spatial clusters of >= min_cluster_size small boxes within max_dist_px."""
    n = len(detections)
    mask = [False] * n
    cluster_sizes = [1] * n
    if n == 0:
        return mask, cluster_sizes

    eligible_indices: list[int] = []
    centers: dict[int, tuple[float, float]] = {}
    for idx, det in enumerate(detections):
        nd = _normalize_det(det)
        if nd is None:
            continue
        x, y, w, h = nd["bbox"]
        if small_only and not (0.0 < h < SMALL_PERSON_MAX_HEIGHT):
            continue
        eligible_indices.append(idx)
        centers[idx] = (x + 0.5 * w, y + 0.5 * h)

    if len(eligible_indices) < min_cluster_size:
        return mask, cluster_sizes

    dist_sq_thresh = float(max_dist_px) ** 2
    adj: dict[int, list[int]] = defaultdict(list)
    m = len(eligible_indices)
    for i in range(m):
        u = eligible_indices[i]
        ux, uy = centers[u]
        for j in range(i + 1, m):
            v = eligible_indices[j]
            vx, vy = centers[v]
            dx = ux - vx
            dy = uy - vy
            if dx * dx + dy * dy <= dist_sq_thresh:
                adj[u].append(v)
                adj[v].append(u)

    visited: set[int] = set()
    for start in eligible_indices:
        if start in visited:
            continue
        comp: list[int] = []
        queue: deque[int] = deque([start])
        visited.add(start)
        while queue:
            cur = queue.popleft()
            comp.append(cur)
            for nxt in adj[cur]:
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)
        csize = len(comp)
        is_crowd = csize >= min_cluster_size
        for node in comp:
            cluster_sizes[node] = csize
            mask[node] = is_crowd

    return mask, cluster_sizes


def compute_crowd_damped_score(
    unmatched_small_boxes: Sequence[Mapping[str, Any]],
    *,
    max_dist_px: float = 96.0,
    min_cluster_size: int = 5,
) -> float:
    """R05: Compute S02 confidence sum with sublinear damping on unsupervised crowd clusters."""
    if not unmatched_small_boxes:
        return 0.0

    crowd_mask, cluster_sizes = build_crowd_proxy_mask(
        unmatched_small_boxes,
        max_dist_px=max_dist_px,
        min_cluster_size=min_cluster_size,
        small_only=True,
    )

    total = 0.0
    for idx, det in enumerate(unmatched_small_boxes):
        nd = _normalize_det(det)
        if nd is None:
            continue
        if crowd_mask[idx]:
            weight = 1.0 / (1.0 + math.log(1.0 + float(cluster_sizes[idx])))
        else:
            weight = 1.0
        total += nd["conf"] * weight
    return float(total)


def _evaluate_ablation_dataset(
    dataset_name: str,
    gt_path: Path,
    res640_path: Path,
    sahi224_path: Path,
) -> dict[str, Any]:
    """Run all 4 ablations on one DEV dataset without touching POOL."""
    coco = _load_dev_json(gt_path)
    res640_data = _load_dev_json(res640_path)
    sahi224_data = _load_dev_json(sahi224_path)

    gt_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco["annotations"]:
        gt_by_img[int(ann["image_id"])].append(ann)

    image_ids = sorted(int(im["id"]) for im in coco["images"])

    base_by_img: dict[int, list[dict[str, Any]]] = {
        int(im["image_id"]): _extract_image_detections(im) for im in res640_data["images"]
    }
    sahi_by_img: dict[int, list[dict[str, Any]]] = {
        int(im["image_id"]): _extract_image_detections(im) for im in sahi224_data["images"]
    }

    baseline_evals: dict[int, Any] = {}
    tp_small = 0
    fn_small = 0
    for iid in image_ids:
        ev = evaluate_image_matching(
            gt_by_img[iid],
            base_by_img.get(iid, []),
            conf_thresh=BASELINE_CONF_THRESH,
            iou_thresh=MATCH_IOU_THRESH,
            policy="greedy_conf",
            person_category_id=PERSON_CATEGORY_ID,
        )
        baseline_evals[iid] = ev
        tp_small += ev.small_tp
        fn_small += ev.small_fn

    def _run_variant(
        variant_name: str,
        aux_map: dict[int, list[dict[str, Any]]],
        use_crowd_damping: bool,
    ) -> dict[str, Any]:
        scores: dict[int, float] = {}
        candidate_count = 0
        for iid in image_ids:
            unmatched_small = find_unmatched_aux_boxes(
                base_by_img.get(iid, []),
                aux_map.get(iid, []),
                small_only=True,
                iou_thresh=MATCH_IOU_THRESH,
            )
            candidate_count += len(unmatched_small)
            if use_crowd_damping:
                scores[iid] = compute_crowd_damped_score(unmatched_small)
            else:
                scores[iid] = float(sum(d["conf"] for d in unmatched_small))

        rec_fn, rec_fp = _evaluate_recovery_for_pool(
            image_ids, baseline_evals, gt_by_img, base_by_img, aux_map
        )
        odr = evaluate_object_detection_and_recovery(
            tp_small=tp_small,
            fn_small=fn_small,
            recovered_fn_small=rec_fn,
            recovery_fp=rec_fp,
        )
        ranked = _rank_records(image_ids, scores, baseline_evals)
        im_eval = evaluate_image_mining(ranked, budgets=DEFAULT_BUDGETS)
        return {
            "variant": variant_name,
            "candidate_count": candidate_count,
            "recovered_fn_small": rec_fn,
            "recovery_fp": rec_fp,
            "fn_recovery_rate": odr["fn_recovery_rate"],
            "recovery_precision": odr["recovery_precision"],
            "recovery_f1": odr["recovery_f1"],
            "ap_ranking": im_eval["ap_ranking"],
            "spearman_rho": im_eval["spearman_rho"],
            "yield_at_5": im_eval["yield_at_k"][5],
            "yield_at_10": im_eval["yield_at_k"][10],
            "yield_at_20": im_eval["yield_at_k"][20],
            "yield_at_30": im_eval["yield_at_k"][30],
        }

    raw_aux = {iid: sahi_by_img.get(iid, []) for iid in image_ids}
    ioa_aux = {
        iid: suppress_sahi_fragments(
            sahi_by_img.get(iid, []),
            base_by_img.get(iid, []),
            conf_thresh=0.25,
            iou_thresh=MATCH_IOU_THRESH,
            ioa_thresh=MATCH_IOU_THRESH,
        )[0]
        for iid in image_ids
    }
    r03_aux = {
        iid: apply_wbf_and_ioa_filter(
            sahi_by_img.get(iid, []),
            base_by_img.get(iid, []),
            iou_thresh=MATCH_IOU_THRESH,
            ioa_thresh=MATCH_IOU_THRESH,
            base_conf_thresh=BASELINE_CONF_THRESH,
        )
        for iid in image_ids
    }

    ablations = [
        _run_variant("Raw SAHI-224", raw_aux, use_crowd_damping=False),
        _run_variant("+IoA>=0.50", ioa_aux, use_crowd_damping=False),
        _run_variant("+WBF+IoA+Sliver", r03_aux, use_crowd_damping=False),
        _run_variant("+Crowd Damping", r03_aux, use_crowd_damping=True),
    ]

    return {
        "dataset": dataset_name,
        "num_images": len(image_ids),
        "small_person_tp": tp_small,
        "small_person_fn": fn_small,
        "ablations": ablations,
    }


def run_v3_postproc_ablation(
    output_path: Path = REPO_ROOT / "reports" / "v3_postproc_ablation.json",
    thinh_dev_gt: Path = DEFAULT_THINH_DEV_GT,
) -> dict[str, Any]:
    """Benchmark R03+R05 ablations on V1 DEV (40 images) and Thinh V2 DEV (50 images)."""
    v1_res = _evaluate_ablation_dataset(
        "V1_DEV_40",
        REPO_ROOT / "data" / "dev" / "annotations_dev.json",
        REPO_ROOT / "artifacts" / "v2_dev_res_640.json",
        REPO_ROOT / "artifacts" / "v2_dev_sahi_t224_o20_c25.json",
    )
    thinh_res = _evaluate_ablation_dataset(
        "Thinh_V2_DEV_50",
        thinh_dev_gt,
        REPO_ROOT / "artifacts" / "thinh_v2_dev" / "v2_dev_res_640.json",
        REPO_ROOT / "artifacts" / "thinh_v2_dev" / "v2_dev_sahi_t224_o20_c25.json",
    )

    payload = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "14d",
            "owner": "R03-R05",
            "created": "2026-11-30",
            "expires": "2026-12-14",
        },
        "anti_leakage": "DEV_ONLY (V1 DEV 40 + Thinh V2 DEV 50; zero POOL access)",
        "datasets": {
            "v1_dev": v1_res,
            "thinh_v2_dev": thinh_res,
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run R03+R05 V3 post-processing ablation on DEV.")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "reports" / "v3_postproc_ablation.json",
    )
    parser.add_argument("--thinh-gt", type=Path, default=DEFAULT_THINH_DEV_GT)
    args = parser.parse_args()

    result = run_v3_postproc_ablation(output_path=args.output, thinh_dev_gt=args.thinh_gt)
    for ds_key, ds in result["datasets"].items():
        print(f"\n=== {ds['dataset']} ({ds['num_images']} imgs, small_FN={ds['small_person_fn']}) ===")
        for row in ds["ablations"]:
            print(
                f"  {row['variant']:<18} | cand={row['candidate_count']:>3} | "
                f"rec={row['recovered_fn_small']:>2}/{ds['small_person_fn']} "
                f"({100*row['fn_recovery_rate']:>5.2f}%) | "
                f"prec={100*row['recovery_precision']:>5.2f}% | "
                f"F1={100*row['recovery_f1']:>5.2f}% | "
                f"AP={row['ap_ranking']:.4f}"
            )


if __name__ == "__main__":
    main()

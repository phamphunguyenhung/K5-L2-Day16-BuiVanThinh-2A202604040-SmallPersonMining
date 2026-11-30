# @status: ACTIVE_SSOT
# @ttl: 30d
# @owner: A08-A09
# @created: 2026-11-30
# @expires: 2026-12-30
"""Locked-list verification, CVAT XML export, and ND-safe QC screenshots for Thinh V2 POOL.

NOTE: Do NOT run until `run_thinh_v2_pool.py` locks the lists and they are git-committed.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cvat_export import build_cvat_xml, render_qc_visualizations  # noqa: E402
from src.metrics.evaluator import (  # noqa: E402
    DEFAULT_REVIEW_SEC_PER_IMAGE,
    compute_fn_recovery_rate,
    compute_lift_at_k,
    compute_yield_at_k,
    evaluate_annotation_efficiency,
)
from src.protocol.matching import (  # noqa: E402
    HEIGHT_BINS,
    SMALL_PERSON_MAX_HEIGHT,
    evaluate_image_matching,
    match_greedy_conf,
)

DATASET_ROOT = Path(r"C:\Users\ppnh1\Downloads\DeA_data_coco200_dongnguoi")
POOL_IMAGES_DIR = DATASET_ROOT / "images" / "pool"
POOL_GT_PATH = DATASET_ROOT / "labels_pool_LOCKED" / "instances_pool.json"

MANIFEST_CSV = REPO_ROOT / "artifacts" / "thinh_v2_manifest.csv"
HASHES_PATH = REPO_ROOT / "artifacts" / "v2_thinh_selection_hashes.json"
BASELINE_CSV = REPO_ROOT / "artifacts" / "v2_thinh_baseline_locked.csv"
PROPOSED_CSV = REPO_ROOT / "artifacts" / "v2_thinh_proposed_locked.csv"

OUT_RESULTS_JSON = REPO_ROOT / "reports" / "v2_thinh_results.json"
OUT_RESULTS_MD = REPO_ROOT / "reports" / "THINH_V2_EXPERIMENT_RESULTS.md"
OUT_CVAT_XML = REPO_ROOT / "artifacts" / "v2_thinh_cvat_export.xml"
OUT_SCREENSHOTS_DIR = REPO_ROOT / "evidence" / "screenshots_v2_thinh"

CONF_THRESH = 0.30
IOU_THRESH = 0.50
PERSON_CATEGORY_ID = 1
BUDGETS: tuple[int, ...] = (5, 10, 20, 30)
CVAT_TASK_NAME = "T048-DAY16-A-THINH-V2-SMALL-PERSON-FN"

DEFAULT_YOLO_PREDS_CANDIDATES: tuple[Path, ...] = (
    REPO_ROOT / "artifacts" / "thinh_v2_pool" / "v2_pool_res_640.json",
    REPO_ROOT / "artifacts" / "thinh_v2_pool" / "pool_yolo_preds.json",
    REPO_ROOT / "artifacts" / "v2_thinh_pool_yolo_preds.json",
    REPO_ROOT / "artifacts" / "v2_thinh_pool_res_640.json",
)

DEFAULT_AUX_PREDS_CANDIDATES: tuple[Path, ...] = (
    REPO_ROOT / "artifacts" / "thinh_v2_pool" / "v2_pool_proposed_preds.json",
    REPO_ROOT / "artifacts" / "thinh_v2_pool" / "v2_pool_sahi_480.json",
    REPO_ROOT / "artifacts" / "thinh_v2_pool" / "v2_pool_sahi_320.json",
    REPO_ROOT / "artifacts" / "thinh_v2_pool" / "v2_pool_sahi_224.json",
    REPO_ROOT / "artifacts" / "thinh_v2_pool" / "v2_pool_sahi_160.json",
    REPO_ROOT / "artifacts" / "thinh_v2_pool" / "v2_pool_res_1280.json",
    REPO_ROOT / "artifacts" / "v2_thinh_pool_sahi_preds.json",
)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_locked_hashes(
    hashes_path: Path = HASHES_PATH,
    baseline_csv: Path = BASELINE_CSV,
    proposed_csv: Path = PROPOSED_CSV,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Verify SHA-256 of locked Thinh V2 selection CSVs against v2_thinh_selection_hashes.json."""
    if not hashes_path.exists():
        raise FileNotFoundError(f"Missing selection hashes file: {hashes_path}")

    hashes_data = json.loads(hashes_path.read_text(encoding="utf-8"))
    expected_map: dict[str, str] = hashes_data.get("hashes", {})

    verified: dict[str, str] = {}
    targets = (
        ("artifacts/v2_thinh_baseline_locked.csv", baseline_csv),
        ("artifacts/v2_thinh_proposed_locked.csv", proposed_csv),
    )
    for rel_key, file_path in targets:
        if not file_path.exists():
            raise FileNotFoundError(f"Missing locked CSV: {file_path}")
        expected = expected_map.get(rel_key) or expected_map.get(file_path.name)
        if not expected:
            raise KeyError(f"Expected hash entry missing for {rel_key} in {hashes_path}")
        actual = sha256_file(file_path)
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {rel_key}! Expected {expected}, got {actual}. "
                "Locked selection list may have been tampered with."
            )
        verified[rel_key] = actual

    return verified, hashes_data


def load_locked_csv(path: Path, expected_k: int = 30) -> list[dict[str, Any]]:
    """Load locked Top-K selection CSV sorted by rank ascending."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(
                {
                    "rank": int(row["rank"]),
                    "sample_id": str(row["sample_id"]).strip(),
                    "image_id": int(row["image_id"]),
                    "raw": dict(row),
                }
            )
    rows.sort(key=lambda r: r["rank"])
    if len(rows) != expected_k:
        raise ValueError(f"Expected {expected_k} rows in {path}, got {len(rows)}")
    return rows


def load_manifest_share_policy(manifest_path: Path = MANIFEST_CSV) -> dict[int, dict[str, str]]:
    """Load share_allowed and license metadata keyed by integer image_id."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing Thinh V2 manifest: {manifest_path}")

    policy_by_id: dict[int, dict[str, str]] = {}
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            src_item = row.get("source_item_id", "").strip()
            if not src_item:
                continue
            img_id = int(Path(src_item).stem)
            policy_by_id[img_id] = {
                "sample_id": row.get("sample_id", "").strip(),
                "file_name": src_item,
                "role": row.get("role", "").strip().lower(),
                "share_allowed": row.get("share_allowed", "").strip().lower(),
                "rights_status": row.get("rights_status", "").strip().lower(),
                "license_ref": row.get("license_ref", "").strip(),
            }
    return policy_by_id


def _resolve_existing_path(
    explicit_path: Path | None,
    candidates: Sequence[Path],
    label: str,
    required: bool = True,
) -> Path | None:
    if explicit_path is not None:
        if not explicit_path.exists():
            raise FileNotFoundError(f"Specified {label} file not found: {explicit_path}")
        return explicit_path
    for cand in candidates:
        if cand.exists():
            return cand
    if required:
        tried = ", ".join(str(p) for p in candidates)
        raise FileNotFoundError(f"Could not locate {label} JSON. Tried: {tried}")
    return None


def _normalize_detections(raw_dets: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize prediction dicts to {'bbox': [x,y,w,h], 'conf': float, 'height_px': float}."""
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
        conf = float(det.get("conf", det.get("confidence", det.get("score", 0.0))))
        height_px = float(det.get("height_px", bbox[3]))
        norm.append({"bbox": bbox, "conf": conf, "height_px": height_px})
    return norm


def _load_preds_by_image_id(preds_path: Path) -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any]]:
    """Load prediction JSON keyed by image_id."""
    payload = json.loads(preds_path.read_text(encoding="utf-8"))
    by_id: dict[int, list[dict[str, Any]]] = {}
    for entry in payload.get("images", []):
        img_id = int(entry["image_id"])
        raw_dets = entry.get("detections")
        if raw_dets is None:
            raw_dets = entry.get("sahi_detections", [])
        by_id[img_id] = _normalize_detections(raw_dets or [])
    return by_id, payload.get("metadata", {})


def _aggregate_height_bins(evals: Sequence[Any]) -> dict[str, dict[str, Any]]:
    """Aggregate HeightBinStats across a list of ImageMatchingEvaluation objects."""
    totals = {name: {"total": 0, "tp": 0, "fn": 0} for name, _, _ in HEIGHT_BINS}
    for ev in evals:
        for name, _, _ in HEIGHT_BINS:
            st = ev.bin_stats[name]
            totals[name]["total"] += st.total
            totals[name]["tp"] += st.tp
            totals[name]["fn"] += st.fn

    out: dict[str, dict[str, Any]] = {}
    for name, lo, hi in HEIGHT_BINS:
        tot = totals[name]["total"]
        tp = totals[name]["tp"]
        fn = totals[name]["fn"]
        out[name] = {
            "range_px": [lo, None if hi == float("inf") else hi],
            "total": tot,
            "tp": tp,
            "fn": fn,
            "fn_rate": round((fn / tot), 6) if tot > 0 else 0.0,
            "recall": round((tp / tot), 6) if tot > 0 else 0.0,
        }
    return out


def _evaluate_image_recovery(
    gt_person_anns: Sequence[Mapping[str, Any]],
    unmatched_small_gt_indices: Sequence[int],
    aux_preds: Sequence[Mapping[str, Any]],
    aux_conf_thresh: float = 0.0,
) -> tuple[int, list[dict[str, Any]]]:
    """Check how many baseline unmatched small GT persons are recovered by aux_preds."""
    valid_gt_anns = [
        ann
        for ann in gt_person_anns
        if int(ann.get("category_id", -1)) == PERSON_CATEGORY_ID and int(ann.get("iscrowd", 0)) == 0
    ]
    missed_small_anns = [valid_gt_anns[idx] for idx in unmatched_small_gt_indices]
    missed_boxes = [ann["bbox"] for ann in missed_small_anns]

    if not missed_boxes or not aux_preds:
        return 0, []

    rec_match = match_greedy_conf(
        gt_boxes=missed_boxes,
        pred_boxes=aux_preds,
        iou_thresh=IOU_THRESH,
        conf_thresh=aux_conf_thresh,
    )
    matched_missed_indices = {m.gt_idx for m in rec_match.matches}
    recovered_details: list[dict[str, Any]] = []
    for m in rec_match.matches:
        ann = missed_small_anns[m.gt_idx]
        recovered_details.append(
            {
                "annotation_id": ann.get("id", ""),
                "height_px": round(float(ann["bbox"][3]), 2),
                "iou": round(float(m.iou), 4),
            }
        )
    return len(matched_missed_indices), recovered_details


def _summarize_ranked_list(
    name: str,
    rows: Sequence[dict[str, Any]],
    eval_by_id: Mapping[int, Any],
    recovery_by_id: Mapping[int, int],
    base_rate: float,
) -> dict[str, Any]:
    """Compute Yield@5/10/20/30, Lift@30, FN Recovery Rate, and annotation efficiency."""
    ranked_records: list[dict[str, Any]] = []
    eval_list: list[Any] = []
    total_small = 0
    total_small_tp = 0
    total_small_fn = 0
    total_recovered_fn = 0

    for row in rows:
        img_id = int(row["image_id"])
        ev = eval_by_id[img_id]
        rec_cnt = int(recovery_by_id.get(img_id, 0))
        eval_list.append(ev)
        total_small += ev.small_total
        total_small_tp += ev.small_tp
        total_small_fn += ev.small_fn
        total_recovered_fn += rec_cnt
        ranked_records.append(
            {
                "rank": row["rank"],
                "image_id": img_id,
                "sample_id": row["sample_id"],
                "small_total": ev.small_total,
                "small_tp": ev.small_tp,
                "fn_count": ev.small_fn,
                "has_fn": ev.small_fn > 0,
                "recovered_fn_small": rec_cnt,
            }
        )

    fn_flags = [r["has_fn"] for r in ranked_records]
    yield_at_k = {f"@{k}": round(compute_yield_at_k(fn_flags, k), 6) for k in BUDGETS}
    lift_at_30 = round(compute_lift_at_k(yield_at_k["@30"], base_rate), 6)
    fn_recovery_rate = round(compute_fn_recovery_rate(total_recovered_fn, total_small_fn), 6)
    ann_eff = evaluate_annotation_efficiency(
        ranked_records,
        budget=len(rows),
        review_sec_per_image=DEFAULT_REVIEW_SEC_PER_IMAGE,
    )

    return {
        "name": name,
        "selected": len(rows),
        "verified_fn_images": sum(1 for f in fn_flags if f),
        "verified_no_fn_images": sum(1 for f in fn_flags if not f),
        "yield_at_k": yield_at_k,
        "lift_at_30": lift_at_30,
        "total_small_persons": total_small,
        "total_detected_small_persons": total_small_tp,
        "total_missed_small_persons": total_small_fn,
        "recovered_small_persons": total_recovered_fn,
        "fn_recovery_rate": fn_recovery_rate,
        "verified_discoveries_per_hour": round(float(ann_eff["verified_discoveries_per_hour"]), 4),
        "review_sec_per_image": DEFAULT_REVIEW_SEC_PER_IMAGE,
        "height_bin_breakdown": _aggregate_height_bins(eval_list),
        "per_image": ranked_records,
    }


def _build_cvat_annotations_for_union(
    union_ids: Sequence[int],
    gt_by_id: Mapping[int, Sequence[Mapping[str, Any]]],
    yolo_by_id: Mapping[int, Sequence[Mapping[str, Any]]],
    aux_by_id: Mapping[int, Sequence[Mapping[str, Any]]],
    eval_by_id: Mapping[int, Any],
) -> dict[int, list[dict[str, Any]]]:
    """Assemble GT_PERSON, YOLO_PERSON, SAHI_PERSON, and MISSED_SMALL_PERSON boxes."""
    annotations_by_image: dict[int, list[dict[str, Any]]] = {}

    for img_id in union_ids:
        ev = eval_by_id[img_id]
        ver_status = "verified" if ev.small_fn > 0 else "unverified"
        valid_gt_anns = [
            ann
            for ann in gt_by_id.get(img_id, [])
            if int(ann.get("category_id", -1)) == PERSON_CATEGORY_ID and int(ann.get("iscrowd", 0)) == 0
        ]
        missed_set = set(ev.unmatched_small_gt_indices)
        anns: list[dict[str, Any]] = []

        for gt_idx, gt_ann in enumerate(valid_gt_anns):
            bbox = gt_ann["bbox"]
            label = "MISSED_SMALL_PERSON" if gt_idx in missed_set else "GT_PERSON"
            anns.append(
                {
                    "label": label,
                    "bbox": bbox,
                    "confidence": 1.0,
                    "height_px": round(float(bbox[3]), 2),
                    "matched_iou": 0.0,
                    "annotation_id": gt_ann.get("id", ""),
                    "verification_status": ver_status,
                }
            )

        for idx, det in enumerate(yolo_by_id.get(img_id, [])):
            if float(det.get("conf", 0.0)) < CONF_THRESH:
                continue
            anns.append(
                {
                    "label": "YOLO_PERSON",
                    "bbox": det["bbox"],
                    "confidence": round(float(det["conf"]), 4),
                    "height_px": round(float(det["height_px"]), 2),
                    "matched_iou": 0.0,
                    "annotation_id": f"yolo_{img_id}_{idx}",
                    "verification_status": ver_status,
                }
            )

        for idx, det in enumerate(aux_by_id.get(img_id, [])):
            anns.append(
                {
                    "label": "SAHI_PERSON",
                    "bbox": det["bbox"],
                    "confidence": round(float(det["conf"]), 4),
                    "height_px": round(float(det["height_px"]), 2),
                    "matched_iou": 0.0,
                    "annotation_id": f"aux_{img_id}_{idx}",
                    "verification_status": ver_status,
                }
            )

        annotations_by_image[img_id] = anns

    return annotations_by_image


def _select_shareable_screenshots(
    union_ids: Sequence[int],
    baseline_ids: set[int],
    proposed_ids: set[int],
    manifest_policy: Mapping[int, Mapping[str, str]],
    eval_by_id: Mapping[int, Any],
    recovery_by_id: Mapping[int, int],
    yolo_by_id: Mapping[int, Sequence[Mapping[str, Any]]],
    aux_by_id: Mapping[int, Sequence[Mapping[str, Any]]],
) -> list[tuple[str, int]]:
    """Select 4 representative screenshots STRICTLY from share_allowed=yes images."""
    shareable: list[dict[str, Any]] = []
    for img_id in union_ids:
        pol = manifest_policy.get(img_id, {})
        if pol.get("share_allowed") != "yes":
            continue
        ev = eval_by_id[img_id]
        shareable.append(
            {
                "image_id": img_id,
                "in_baseline": img_id in baseline_ids,
                "in_proposed": img_id in proposed_ids,
                "small_fn": ev.small_fn,
                "small_total": ev.small_total,
                "recovered_fn": recovery_by_id.get(img_id, 0),
                "yolo_count": len(yolo_by_id.get(img_id, [])),
                "aux_count": len(aux_by_id.get(img_id, [])),
            }
        )

    if len(shareable) < 4:
        raise RuntimeError(
            f"Expected at least 4 share_allowed=yes images in union for screenshots, found {len(shareable)}"
        )

    used: set[int] = set()
    picked: list[tuple[str, int]] = []

    def _pick(filename: str, primary: list[dict[str, Any]], fallback: list[dict[str, Any]]) -> None:
        for cand in primary + fallback:
            cid = int(cand["image_id"])
            if cid not in used:
                if manifest_policy[cid]["share_allowed"] != "yes":
                    raise PermissionError(f"ND VIOLATION: Attempted screenshot on share_allowed!=yes image {cid}")
                used.add(cid)
                picked.append((filename, cid))
                return
        raise RuntimeError(f"Unable to pick screenshot candidate for {filename}")

    # 1. Proposed TP where aux/SAHI recovered small FNs
    c1 = sorted(
        [r for r in shareable if r["in_proposed"] and r["small_fn"] > 0 and r["recovered_fn"] > 0],
        key=lambda r: (-r["recovered_fn"], -r["small_fn"]),
    )
    f1 = sorted(
        [r for r in shareable if r["in_proposed"] and r["small_fn"] > 0],
        key=lambda r: (-r["small_fn"], -r["aux_count"]),
    )
    _pick("01_proposed_tp_recovered_fn.png", c1, f1 or shareable)

    # 2. Severe YOLO missed small persons (0 < h < 32 px)
    c2 = sorted(
        [r for r in shareable if r["small_fn"] > 0],
        key=lambda r: (-r["small_fn"], -r["small_total"]),
    )
    _pick("02_yolo_missed_small_person.png", c2, shareable)

    # 3. Proposed edge case / FP or low-FN image
    c3 = sorted(
        [r for r in shareable if r["in_proposed"] and r["small_fn"] == 0],
        key=lambda r: (-r["aux_count"], -r["yolo_count"]),
    )
    f3 = sorted(shareable, key=lambda r: (r["small_fn"], -r["aux_count"]))
    _pick("03_proposed_edge_or_fp_case.png", c3, f3)

    # 4. Dense crowd / high YOLO person count
    c4 = sorted(
        [r for r in shareable if r["small_fn"] > 0],
        key=lambda r: (-r["yolo_count"], -r["small_total"]),
    )
    _pick("04_dense_crowd_small_persons.png", c4, shareable)

    return picked


def _write_markdown_report(out_md: Path, report: dict[str, Any]) -> None:
    """Write reports/THINH_V2_EXPERIMENT_RESULTS.md with explicit bias & ND disclosures."""
    base = report["baseline"]
    prop = report["proposed"]
    bias = report["curation_bias_disclosure"]
    pool_stats = report["pool_overview"]
    delta_pp = report["delta_yield_pp"]

    lines = [
        "---",
        "status: ACTIVE_SSOT",
        "ttl: 30d",
        "owner: A08-A09",
        "created: 2026-11-30",
        "expires: 2026-12-30",
        "---",
        "",
        "# Thinh V2 POOL Verification Results (`DeA_data_coco200_dongnguoi`)",
        "",
        "## 1. Locked-List Integrity & Protocol",
        f"- **Dataset Root:** `{DATASET_ROOT}`",
        f"- **GT Source:** `{POOL_GT_PATH}`",
        f"- **Matching Protocol:** `evaluate_image_matching(conf>={CONF_THRESH:.2f}, IoU>={IOU_THRESH:.2f}, 0 < h < {int(SMALL_PERSON_MAX_HEIGHT)} px, iscrowd=0, policy=greedy_conf)`",
        f"- **SHA-256 Verified (`artifacts/v2_thinh_baseline_locked.csv`):** `{report['sha256_verified']['artifacts/v2_thinh_baseline_locked.csv']}`",
        f"- **SHA-256 Verified (`artifacts/v2_thinh_proposed_locked.csv`):** `{report['sha256_verified']['artifacts/v2_thinh_proposed_locked.csv']}`",
        f"- **POOL Size:** `{pool_stats['pool_images']}` images | **Base Rate (`>=1 small FN`):** `{pool_stats['base_rate']:.4f}` (`{pool_stats['pool_fn_images']}/{pool_stats['pool_images']}`)",
        f"- **Union Reviewed (Baseline + Proposed):** `{report['union_unique_images']}` unique images (`{report['overlap_images']}` overlap)",
        "",
        "## 2. Explicit Disclosure: Thinh V2 Curation Bias (`>=5 persons <40px`)",
        f"- **Curation Rule:** {bias['curation_rule']}",
        f"- **Observed POOL GT Distribution:** `{bias['pool_images_with_ge5_lt40px']}/{pool_stats['pool_images']}` images have `>=5` non-crowd persons `<40 px` (min={bias['lt40px_per_image_min']}, median={bias['lt40px_per_image_median']}, max={bias['lt40px_per_image_max']}).",
        f"- **Small Persons (`<32 px`) on POOL:** `{bias['pool_total_small_lt32_persons']}` boxes across `{bias['pool_images_with_small_lt32']}/{pool_stats['pool_images']}` images.",
        f"- **Methodological Impact:** Because images were pre-filtered on GT density (`>=5` persons `<40px`), the POOL `base_rate` (`{pool_stats['base_rate']:.3f}`) is substantially higher than uncurated wild imagery, which compresses the maximum achievable `Lift@30` ceiling (`1 / base_rate = {bias['max_theoretical_lift']:.2f}x`).",
        "",
        "## 3. Baseline Top-30 vs Proposed Top-30 Comparison",
        "| Metric | Baseline Top-30 | Proposed Top-30 | Delta (Proposed - Baseline) |",
        "| :--- | ---: | ---: | ---: |",
    ]

    for k in BUDGETS:
        key = f"@{k}"
        b_y = base["yield_at_k"][key]
        p_y = prop["yield_at_k"][key]
        lines.append(
            f"| `Yield@{k}` | {b_y:.4f} ({100.0 * b_y:.2f}%) | {p_y:.4f} ({100.0 * p_y:.2f}%) | {delta_pp[key]:+.2f} pp |"
        )

    lines.extend(
        [
            f"| `Lift@30` | {base['lift_at_30']:.3f}x | {prop['lift_at_30']:.3f}x | {prop['lift_at_30'] - base['lift_at_30']:+.3f}x |",
            f"| `FN Recovery Rate` | {100.0 * base['fn_recovery_rate']:.2f}% | {100.0 * prop['fn_recovery_rate']:.2f}% | {100.0 * (prop['fn_recovery_rate'] - base['fn_recovery_rate']):+.2f} pp |",
            f"| `total_missed_small_persons` | {base['total_missed_small_persons']} | {prop['total_missed_small_persons']} | {prop['total_missed_small_persons'] - base['total_missed_small_persons']:+d} |",
            f"| `verified_discoveries_per_hour` (45s/img) | {base['verified_discoveries_per_hour']:.2f} | {prop['verified_discoveries_per_hour']:.2f} | {prop['verified_discoveries_per_hour'] - base['verified_discoveries_per_hour']:+.2f} |",
            "",
            "## 4. Height-Bin FN Breakdown",
            "| Height Bin | Range (px) | Full POOL FN / Total (Rate) | Baseline Top-30 FN / Total (Rate) | Proposed Top-30 FN / Total (Rate) |",
            "| :--- | :--- | ---: | ---: | ---: |",
        ]
    )

    for b_name, lo, hi in HEIGHT_BINS:
        rng = f"[{int(lo)}, inf)" if hi == float("inf") else f"[{int(lo)}, {int(hi)})"
        p_st = pool_stats["height_bin_breakdown"][b_name]
        b_st = base["height_bin_breakdown"][b_name]
        pr_st = prop["height_bin_breakdown"][b_name]
        lines.append(
            f"| `{b_name}` | `{rng}` | "
            f"{p_st['fn']}/{p_st['total']} ({100.0 * p_st['fn_rate']:.1f}%) | "
            f"{b_st['fn']}/{b_st['total']} ({100.0 * b_st['fn_rate']:.1f}%) | "
            f"{pr_st['fn']}/{pr_st['total']} ({100.0 * pr_st['fn_rate']:.1f}%) |"
        )

    lines.extend(
        [
            "",
            "## 5. CVAT Export & ND-Safe Visual Evidence",
            f"- **CVAT 1.1 XML:** `{report['cvat_export']['xml_path']}` (`{report['cvat_export']['image_count']}` union images, `<= 60`)",
            f"- **Screenshot Policy:** Strictly filtered to `share_allowed=yes` in `artifacts/thinh_v2_manifest.csv` (`share_allowed=review` Flickr NoDerivs images excluded from box rendering).",
            "- **Rendered Screenshots (`evidence/screenshots_v2_thinh/`):**",
        ]
    )
    for sc in report["cvat_export"]["screenshots"]:
        lines.append(f"  - `{sc['file']}` (image_id=`{sc['image_id']}`, `share_allowed={sc['share_allowed']}`)")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_verification(
    yolo_preds_path: Path | None = None,
    aux_preds_path: Path | None = None,
    aux_conf_thresh: float = 0.0,
) -> dict[str, Any]:
    """Execute full locked-list verification, CVAT XML export, and ND-safe screenshots."""
    verified_hashes, hashes_meta = verify_locked_hashes()
    print("[OK] SHA-256 verified for v2_thinh_baseline_locked.csv and v2_thinh_proposed_locked.csv")

    baseline_rows = load_locked_csv(BASELINE_CSV, expected_k=30)
    proposed_rows = load_locked_csv(PROPOSED_CSV, expected_k=30)
    manifest_policy = load_manifest_share_policy(MANIFEST_CSV)

    resolved_yolo = _resolve_existing_path(yolo_preds_path, DEFAULT_YOLO_PREDS_CANDIDATES, "POOL YOLO predictions")
    assert resolved_yolo is not None
    yolo_by_id, yolo_meta = _load_preds_by_image_id(resolved_yolo)

    resolved_aux = _resolve_existing_path(
        aux_preds_path, DEFAULT_AUX_PREDS_CANDIDATES, "POOL Proposed/Aux predictions", required=False
    )
    aux_by_id, aux_meta = _load_preds_by_image_id(resolved_aux) if resolved_aux else ({}, {})

    coco_pool = json.loads(POOL_GT_PATH.read_text(encoding="utf-8"))
    images_by_id: dict[int, dict[str, Any]] = {int(im["id"]): im for im in coco_pool["images"]}
    gt_by_id: dict[int, list[dict[str, Any]]] = {img_id: [] for img_id in images_by_id}
    for ann in coco_pool.get("annotations", []):
        img_id = int(ann["image_id"])
        if img_id in gt_by_id:
            gt_by_id[img_id].append(ann)

    eval_by_id: dict[int, Any] = {}
    recovery_by_id: dict[int, int] = {}
    lt40_counts: list[int] = []
    lt32_total_boxes = 0
    lt32_positive_images = 0

    for img_id, im_info in images_by_id.items():
        gt_anns = gt_by_id[img_id]
        person_non_crowd = [
            a
            for a in gt_anns
            if int(a.get("category_id", -1)) == PERSON_CATEGORY_ID and int(a.get("iscrowd", 0)) == 0
        ]
        lt40_cnt = sum(1 for a in person_non_crowd if float(a["bbox"][3]) < 40.0)
        lt40_counts.append(lt40_cnt)

        ev = evaluate_image_matching(
            gt_annotations=gt_anns,
            pred_detections=yolo_by_id.get(img_id, []),
            conf_thresh=CONF_THRESH,
            iou_thresh=IOU_THRESH,
            policy="greedy_conf",
            person_category_id=PERSON_CATEGORY_ID,
        )
        eval_by_id[img_id] = ev
        lt32_total_boxes += ev.small_total
        if ev.small_total > 0:
            lt32_positive_images += 1

        rec_cnt, _ = _evaluate_image_recovery(
            gt_person_anns=gt_anns,
            unmatched_small_gt_indices=ev.unmatched_small_gt_indices,
            aux_preds=aux_by_id.get(img_id, []),
            aux_conf_thresh=aux_conf_thresh,
        )
        recovery_by_id[img_id] = rec_cnt

    pool_images = len(images_by_id)
    pool_fn_images = sum(1 for ev in eval_by_id.values() if ev.small_fn > 0)
    base_rate = (pool_fn_images / float(pool_images)) if pool_images > 0 else 0.0

    baseline_summary = _summarize_ranked_list("Baseline Top-30", baseline_rows, eval_by_id, recovery_by_id, base_rate)
    proposed_summary = _summarize_ranked_list("Proposed Top-30", proposed_rows, eval_by_id, recovery_by_id, base_rate)
    delta_yield_pp = {
        f"@{k}": round(
            (proposed_summary["yield_at_k"][f"@{k}"] - baseline_summary["yield_at_k"][f"@{k}"]) * 100.0,
            4,
        )
        for k in BUDGETS
    }

    baseline_ids = {int(r["image_id"]) for r in baseline_rows}
    proposed_ids = {int(r["image_id"]) for r in proposed_rows}
    union_ids = sorted(baseline_ids | proposed_ids)
    overlap_ids = sorted(baseline_ids & proposed_ids)
    if len(union_ids) > 60:
        raise ValueError(f"Union of Baseline + Proposed must be <= 60 images, got {len(union_ids)}")

    # Generate CVAT 1.1 XML for union (<= 60 images)
    union_images_info: list[dict[str, Any]] = []
    for img_id in union_ids:
        im = images_by_id[img_id]
        img_path = POOL_IMAGES_DIR / im["file_name"]
        if not img_path.exists():
            raise FileNotFoundError(f"Missing POOL image on disk: {img_path}")
        union_images_info.append(
            {
                "id": img_id,
                "file_name": im["file_name"],
                "width": int(im["width"]),
                "height": int(im["height"]),
                "path": str(img_path),
            }
        )

    cvat_anns = _build_cvat_annotations_for_union(union_ids, gt_by_id, yolo_by_id, aux_by_id, eval_by_id)
    OUT_CVAT_XML.parent.mkdir(parents=True, exist_ok=True)
    build_cvat_xml(
        images_info=union_images_info,
        annotations_by_image=cvat_anns,
        output_xml_path=OUT_CVAT_XML,
        task_name=CVAT_TASK_NAME,
    )

    # Render 4 representative screenshots STRICTLY filtering to share_allowed=yes
    picked_cases = _select_shareable_screenshots(
        union_ids=union_ids,
        baseline_ids=baseline_ids,
        proposed_ids=proposed_ids,
        manifest_policy=manifest_policy,
        eval_by_id=eval_by_id,
        recovery_by_id=recovery_by_id,
        yolo_by_id=yolo_by_id,
        aux_by_id=aux_by_id,
    )
    info_by_id = {int(im["id"]): im for im in union_images_info}
    picked_infos = [info_by_id[img_id] for _, img_id in picked_cases]

    OUT_SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_render_dir = OUT_SCREENSHOTS_DIR / "_tmp_render"
    if tmp_render_dir.exists():
        shutil.rmtree(tmp_render_dir)
    rendered_tmp = render_qc_visualizations(
        images_info=picked_infos,
        annotations_by_image=cvat_anns,
        out_dir=tmp_render_dir,
    )
    screenshot_records: list[dict[str, Any]] = []
    for (target_name, img_id), tmp_png in zip(picked_cases, rendered_tmp):
        dst_png = OUT_SCREENSHOTS_DIR / target_name
        shutil.move(str(tmp_png), str(dst_png))
        screenshot_records.append(
            {
                "file": str(dst_png.relative_to(REPO_ROOT)).replace("\\", "/"),
                "image_id": img_id,
                "share_allowed": manifest_policy[img_id]["share_allowed"],
                "license_ref": manifest_policy[img_id]["license_ref"],
            }
        )
    shutil.rmtree(tmp_render_dir, ignore_errors=True)

    sorted_lt40 = sorted(lt40_counts)
    mid = len(sorted_lt40) // 2
    median_lt40 = (
        float(sorted_lt40[mid])
        if len(sorted_lt40) % 2 == 1
        else 0.5 * (sorted_lt40[mid - 1] + sorted_lt40[mid])
    )

    report: dict[str, Any] = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "30d",
            "owner": "A08-A09",
            "created": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            "expires": "2026-12-30",
        },
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sha256_verified": verified_hashes,
        "selection_hashes_meta": hashes_meta.get("verification", {}),
        "inputs": {
            "pool_gt": str(POOL_GT_PATH),
            "yolo_preds": str(resolved_yolo),
            "aux_preds": str(resolved_aux) if resolved_aux else None,
            "yolo_config_name": yolo_meta.get("config_name"),
            "aux_config_name": aux_meta.get("config_name"),
        },
        "protocol": {
            "conf_thresh": CONF_THRESH,
            "iou_thresh": IOU_THRESH,
            "small_height_range_px": [0, SMALL_PERSON_MAX_HEIGHT],
            "iscrowd": 0,
            "matching_policy": "greedy_conf",
        },
        "pool_overview": {
            "pool_images": pool_images,
            "pool_fn_images": pool_fn_images,
            "base_rate": round(base_rate, 6),
            "height_bin_breakdown": _aggregate_height_bins(list(eval_by_id.values())),
        },
        "curation_bias_disclosure": {
            "curation_rule": "Thinh V2 was curated from COCO 2017 val using GT filtering (>=5 non-crowd person boxes with height < 40 px per image).",
            "pool_images_with_ge5_lt40px": sum(1 for c in lt40_counts if c >= 5),
            "lt40px_per_image_min": min(lt40_counts) if lt40_counts else 0,
            "lt40px_per_image_median": median_lt40,
            "lt40px_per_image_max": max(lt40_counts) if lt40_counts else 0,
            "pool_total_small_lt32_persons": lt32_total_boxes,
            "pool_images_with_small_lt32": lt32_positive_images,
            "max_theoretical_lift": round((1.0 / base_rate), 4) if base_rate > 0 else 0.0,
        },
        "union_unique_images": len(union_ids),
        "overlap_images": len(overlap_ids),
        "overlap_image_ids": overlap_ids,
        "baseline": baseline_summary,
        "proposed": proposed_summary,
        "delta_yield_pp": delta_yield_pp,
        "cvat_export": {
            "xml_path": str(OUT_CVAT_XML.relative_to(REPO_ROOT)).replace("\\", "/"),
            "task_name": CVAT_TASK_NAME,
            "image_count": len(union_images_info),
            "screenshots_dir": str(OUT_SCREENSHOTS_DIR.relative_to(REPO_ROOT)).replace("\\", "/"),
            "screenshots": screenshot_records,
        },
    }

    OUT_RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_RESULTS_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_markdown_report(OUT_RESULTS_MD, report)

    print(
        f"[DONE] Baseline Y@30={baseline_summary['yield_at_k']['@30']:.4f} | "
        f"Proposed Y@30={proposed_summary['yield_at_k']['@30']:.4f} | "
        f"Delta@30={delta_yield_pp['@30']:+.2f} pp | "
        f"XML={OUT_CVAT_XML} | Screenshots={len(screenshot_records)}"
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify locked Thinh V2 POOL lists & export CVAT evidence.")
    parser.add_argument("--yolo-preds", type=Path, default=None, help="Path to POOL baseline YOLO predictions JSON.")
    parser.add_argument("--aux-preds", type=Path, default=None, help="Path to POOL proposed/aux predictions JSON.")
    parser.add_argument(
        "--aux-conf",
        type=float,
        default=0.0,
        help="Optional confidence threshold for aux FN recovery matching (default: 0.0, uses pre-filtered aux).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_verification(
        yolo_preds_path=args.yolo_preds,
        aux_preds_path=args.aux_preds,
        aux_conf_thresh=args.aux_conf,
    )

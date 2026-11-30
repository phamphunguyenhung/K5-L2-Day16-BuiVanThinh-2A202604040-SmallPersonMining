# @status: ACTIVE_SSOT
# @ttl: 30d
# @owner: A03-A05-A06
# @created: 2026-11-30
# @expires: 2026-12-30
"""V2 Dataset Ingestion (Thinh V2) & DEV Benchmark + M00-M07 Tournament."""

from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
import random
import sys
from typing import Any

import cv2
import numpy as np
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.benchmarks.dev_gpu_benchmarks import (  # noqa: E402
    compute_sha256,
    run_full_image_benchmark,
    run_sahi_benchmark,
    warmup_gpu,
)
from src.methods.tournament import (  # noqa: E402
    BASELINE_CONF_THRESH,
    MATCH_IOU_THRESH,
    PERSON_CATEGORY_ID,
    _build_method_summary,
    _evaluate_recovery_for_pool,
    _extract_image_detections,
    _normalized_ranks,
    _rank_records,
    compute_mining_scores,
    compute_pareto_frontier,
    find_unmatched_aux_boxes,
    select_adaptive_tile,
)
from src.metrics.evaluator import DEFAULT_BUDGETS, evaluate_method  # noqa: E402
from src.mine import parse_image_id  # noqa: E402
from src.protocol.dataset_contract import (  # noqa: E402
    DatasetRecord,
    QualityGateConfig,
    run_data_quality_gate,
)
from src.protocol.matching import HEIGHT_BINS, evaluate_image_matching  # noqa: E402

DATASET_ROOT = Path(r"C:\Users\ppnh1\Downloads\DeA_data_coco200_dongnguoi")
WEIGHTS_PATH = Path(r"D:\07-Competitions-Hackathons\vinai20k\yolo26n-seg.pt")
V1_META_PATH = REPO_ROOT / "data" / "selected_200_meta.json"

LOCAL_MANIFEST_PATH = REPO_ROOT / "artifacts" / "thinh_v2_manifest.csv"
ARTIFACTS_DIR = REPO_ROOT / "artifacts" / "thinh_v2_dev"
ACCEPTANCE_MD_PATH = REPO_ROOT / "reports" / "DATASET_ACCEPTANCE_THINH_V2.md"
TOURNAMENT_JSON_PATH = REPO_ROOT / "reports" / "v2_thinh_dev_tournament.json"
TOURNAMENT_MD_PATH = REPO_ROOT / "reports" / "THINH_V2_DEV_TOURNAMENT.md"

THINH_SAHI_TILES: tuple[int, ...] = (160, 224, 320, 480)
SAHI_OVERLAP = 0.20
SAHI_AUX_CONF = 0.25
SAHI_NMS_IOU = 0.50
FULL_IOU_NMS = 0.70


def assert_no_pool_gt_access(path: Path) -> None:
    """Hard anti-leakage guard forbidding any access to labels_pool_LOCKED."""
    norm = str(path.resolve()).replace("\\", "/").lower()
    if "labels_pool_locked" in norm or "instances_pool.json" in norm:
        raise PermissionError(f"ANTI-LEAKAGE VIOLATION: Forbidden POOL GT path {path}")


def prepare_local_manifest(src_csv: Path, dst_csv: Path) -> tuple[list[dict[str, str]], list[DatasetRecord], dict[str, Any]]:
    """Copy manifest locally replacing <NGUOI-KIEM> with Bui Van Thinh and normalize records."""
    assert_no_pool_gt_access(src_csv)
    with src_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = [dict(r) for r in reader]

    updated_rows: list[dict[str, str]] = []
    records: list[DatasetRecord] = []
    nd_counts = {"total": 0, "dev": 0, "pool": 0}
    replaced_count = 0

    for row in rows:
        new_row = dict(row)
        if new_row.get("rights_checked_by") == "<NGUOI-KIEM>":
            new_row["rights_checked_by"] = "Bui Van Thinh"
            replaced_count += 1
        updated_rows.append(new_row)

        split = new_row.get("role", "").strip().lower()
        share_allowed = new_row.get("share_allowed", "").strip().lower()
        if share_allowed == "review":
            nd_counts["total"] += 1
            if split in nd_counts:
                nd_counts[split] += 1

        file_name = new_row["source_item_id"].strip()
        img_id = int(Path(file_name).stem)
        checksum = new_row.get("checksum", "").strip()
        sha256 = checksum.removeprefix("sha256:").strip().lower()
        records.append(
            DatasetRecord(
                image_id=img_id,
                file_name=file_name,
                split=split,
                file_path=f"{split}/{file_name}",
                rights_status=new_row.get("rights_status", "").strip(),
                sha256=sha256,
                extra=new_row,
            )
        )

    dst_csv.parent.mkdir(parents=True, exist_ok=True)
    with dst_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(updated_rows)

    stats = {
        "total_rows": len(updated_rows),
        "replaced_reviewer_count": replaced_count,
        "nd_review_counts": nd_counts,
    }
    return updated_rows, records, stats


def analyze_dev_gt_bias(dev_ann_path: Path) -> dict[str, Any]:
    """Analyze DEV GT person height distribution to document >=5 persons <40px curation bias."""
    assert_no_pool_gt_access(dev_ann_path)
    with dev_ann_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco["annotations"]:
        if ann.get("category_id") == PERSON_CATEGORY_ID and int(ann.get("iscrowd", 0)) == 0:
            by_img[int(ann["image_id"])].append(ann)

    img_ids = [int(im["id"]) for im in coco["images"]]
    small_lt32_per_img: list[int] = []
    small_lt40_per_img: list[int] = []
    total_person_per_img: list[int] = []

    for iid in img_ids:
        anns = by_img[iid]
        total_person_per_img.append(len(anns))
        small_lt32_per_img.append(sum(1 for a in anns if 0.0 < float(a["bbox"][3]) < 32.0))
        small_lt40_per_img.append(sum(1 for a in anns if 0.0 < float(a["bbox"][3]) < 40.0))

    return {
        "dev_images": len(img_ids),
        "total_person_boxes": sum(total_person_per_img),
        "total_lt32_boxes": sum(small_lt32_per_img),
        "total_lt40_boxes": sum(small_lt40_per_img),
        "images_with_lt32": sum(1 for c in small_lt32_per_img if c > 0),
        "images_with_ge5_lt40": sum(1 for c in small_lt40_per_img if c >= 5),
        "min_lt40_per_img": min(small_lt40_per_img) if small_lt40_per_img else 0,
        "median_lt40_per_img": float(np.median(small_lt40_per_img)) if small_lt40_per_img else 0.0,
        "max_lt40_per_img": max(small_lt40_per_img) if small_lt40_per_img else 0,
        "min_lt32_per_img": min(small_lt32_per_img) if small_lt32_per_img else 0,
        "median_lt32_per_img": float(np.median(small_lt32_per_img)) if small_lt32_per_img else 0.0,
        "max_lt32_per_img": max(small_lt32_per_img) if small_lt32_per_img else 0,
    }


def write_acceptance_report(
    out_md: Path,
    gate_res: Any,
    manifest_stats: dict[str, Any],
    gt_bias: dict[str, Any],
) -> None:
    """Write reports/DATASET_ACCEPTANCE_THINH_V2.md."""
    nd = manifest_stats["nd_review_counts"]
    overlap_chk = gate_res.checks["cross_version_overlap"]
    dev_cov_chk = gate_res.checks["dev_small_person_coverage_and_concentration"]

    lines = [
        "---",
        "status: ACTIVE_SSOT",
        "ttl: 30d",
        "owner: A03-A05-A06",
        "created: 2026-11-30",
        "expires: 2026-12-30",
        "---",
        "",
        "# Dataset Acceptance Report — Thinh V2 (`DeA_data_coco200_dongnguoi`)",
        "",
        "## 1. Ingestion & Anti-Leakage Summary",
        f"- **Source Dataset:** `{DATASET_ROOT}`",
        f"- **Local Manifest Copy:** `{LOCAL_MANIFEST_PATH.relative_to(REPO_ROOT)}` (`rights_checked_by`: `<NGUOI-KIEM>` -> `Bui Van Thinh` on {manifest_stats['replaced_reviewer_count']}/{manifest_stats['total_rows']} rows; original folder untouched)",
        "- **Anti-Leakage Guarantee:** `labels_pool_LOCKED/instances_pool.json` was **NEVER** opened or read. Pool checks used only `images/pool/` files and `data_manifest.csv`.",
        f"- **Overall Data Quality Gate:** **{'PASS' if gate_res.passed else 'FAIL'}** ({gate_res.summary['checks_passed']}/{gate_res.summary['checks_run']} checks passed)",
        "",
        "## 2. Data Quality Gate Results",
        "",
        "| Check | Status | Message |",
        "| :--- | :---: | :--- |",
    ]
    for name, chk in gate_res.checks.items():
        status = "PASS" if chk.passed else "FAIL"
        lines.append(f"| `{name}` | **{status}** | {chk.message} |")

    lines.extend(
        [
            "",
            "## 3. Cross-Version Overlap vs V1 (`data/selected_200_meta.json`)",
            f"- **Overlap Count:** `{overlap_chk.details.get('overlap_count', 0)}`",
            f"- **ID Overlaps (sample):** `{overlap_chk.details.get('id_overlap', [])}`",
            f"- **File Name Overlaps (sample):** `{overlap_chk.details.get('file_name_overlap', [])}`",
            f"- **SHA-256 Overlaps (sample):** `{overlap_chk.details.get('sha256_overlap', [])}`",
            f"- **pHash Overlaps (<=4 bits, sample):** `{overlap_chk.details.get('phash_overlap', [])}`",
            "",
            "## 4. License & Sharing Audit (`share_allowed=review` / ND)",
            f"- **Total `share_allowed=review` (NoDerivs) images:** `{nd['total']}` / {manifest_stats['total_rows']} ({100.0 * nd['total'] / max(1, manifest_stats['total_rows']):.1f}%)",
            f"- **DEV `share_allowed=review`:** `{nd['dev']}` / 50",
            f"- **POOL `share_allowed=review`:** `{nd['pool']}` / 150",
            "- **Policy:** Allowed for `lab-noncommercial` evaluation; do not redistribute derived/modified image crops publicly.",
            "",
            "## 5. Explicit Disclosure: GT-Based Curation Bias (`>=5 persons <40px`)",
            "- **Curation Rule:** Thinh V2 was curated from COCO 2017 val using Ground Truth filtering (`>= 5` non-crowd person annotations with `height < 40 px` per image).",
            f"- **Observed DEV GT Stats (50 images):**",
            f"  - Total non-crowd person boxes: `{gt_bias['total_person_boxes']}`",
            f"  - Images with `>=5` persons `<40 px`: `{gt_bias['images_with_ge5_lt40']}/50` (min={gt_bias['min_lt40_per_img']}, median={gt_bias['median_lt40_per_img']:.1f}, max={gt_bias['max_lt40_per_img']})",
            f"  - Small persons `<32 px`: `{gt_bias['total_lt32_boxes']}` boxes across `{gt_bias['images_with_lt32']}/50` images (coverage={dev_cov_chk.details.get('coverage', 0.0):.3f}, concentration={dev_cov_chk.details.get('concentration_ratio', 0.0):.3f})",
            "- **Methodological Implication:** Because nearly every image is pre-enriched with dense small persons, `base_rate` (fraction of images with >=1 FN) on DEV/POOL will be much higher than uncurated wild traffic/street imagery, compressing random-vs-mining lift ceilings. All Yield@K and Lift@K comparisons must be interpreted relative to this enriched base rate.",
            "",
        ]
    )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def preload_thinh_dev_images(dev_images_dir: Path) -> list[dict[str, Any]]:
    """Preload all 50 DEV images into memory for isolated GPU timing."""
    assert_no_pool_gt_access(dev_images_dir)
    image_paths = sorted(
        p for p in dev_images_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if len(image_paths) != 50:
        raise RuntimeError(f"Expected 50 DEV images in {dev_images_dir}, found {len(image_paths)}")

    loaded: list[dict[str, Any]] = []
    for p in image_paths:
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f"Failed to read image: {p}")
        h, w = img.shape[:2]
        loaded.append(
            {
                "image_id": parse_image_id(p),
                "file_name": p.name,
                "width": w,
                "height": h,
                "img": img,
            }
        )
    return loaded


def run_gpu_inference_suite(dev_images_dir: Path, artifacts_dir: Path) -> dict[str, Path]:
    """Run sequential GPU inference on Thinh V2 DEV (50 images)."""
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    images = preload_thinh_dev_images(dev_images_dir)
    weights_sha256 = compute_sha256(WEIGHTS_PATH)
    model = YOLO(str(WEIGHTS_PATH))
    warmup_gpu(model, images[0]["img"], device=device, person_class_id=0)

    artifact_paths: dict[str, Path] = {}

    full_configs = [
        ("v2_dev_res_640", 640, 0.30),
        ("v2_dev_res_960", 960, 0.30),
        ("v2_dev_res_1280", 1280, 0.30),
        ("v2_dev_lowconf_005", 640, 0.05),
    ]
    yolo_by_id: dict[int, list[dict[str, Any]]] = {}

    for name, imgsz, conf in full_configs:
        out_json = artifacts_dir / f"{name}.json"
        payload, _ = run_full_image_benchmark(
            model=model,
            images=images,
            out_json=out_json,
            weights_path=WEIGHTS_PATH,
            weights_sha256=weights_sha256,
            device=device,
            imgsz=imgsz,
            conf=conf,
            iou_nms=FULL_IOU_NMS,
            person_class_id=0,
            min_h=0.0,
            max_h=32.0,
        )
        artifact_paths[name] = out_json
        if name == "v2_dev_res_640":
            for im in payload["images"]:
                yolo_by_id[int(im["image_id"])] = im["detections"]

    for tile in THINH_SAHI_TILES:
        name = f"v2_dev_sahi_t{tile}_o20_c25"
        out_json = artifacts_dir / f"{name}.json"
        run_sahi_benchmark(
            model=model,
            images=images,
            yolo_by_id=yolo_by_id,
            out_json=out_json,
            weights_path=WEIGHTS_PATH,
            weights_sha256=weights_sha256,
            device=device,
            imgsz=640,
            tile_size=tile,
            overlap_ratio=SAHI_OVERLAP,
            aux_conf=SAHI_AUX_CONF,
            nms_iou=SAHI_NMS_IOU,
            match_iou=MATCH_IOU_THRESH,
            person_class_id=0,
            min_h=0.0,
            max_h=32.0,
            stage="dev",
        )
        artifact_paths[name] = out_json

    return artifact_paths


def evaluate_thinh_dev_tournament(dev_ann_path: Path, artifacts_dir: Path) -> dict[str, Any]:
    """Evaluate M00-M07 and S01-S07 on Thinh V2 DEV (50 images)."""
    assert_no_pool_gt_access(dev_ann_path)
    with dev_ann_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    gt_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ann in coco["annotations"]:
        gt_by_img[int(ann["image_id"])].append(ann)

    img_meta_by_id = {int(im["id"]): im for im in coco["images"]}
    image_ids = sorted(img_meta_by_id.keys())

    sahi_names = [f"v2_dev_sahi_t{t}_o20_c25" for t in THINH_SAHI_TILES]
    tile_to_sahi = {t: f"v2_dev_sahi_t{t}_o20_c25" for t in THINH_SAHI_TILES}
    required_names = [
        "v2_dev_res_640",
        "v2_dev_res_960",
        "v2_dev_res_1280",
        "v2_dev_lowconf_005",
        *sahi_names,
    ]

    preds_by_cfg: dict[str, dict[int, list[dict[str, Any]]]] = {}
    latency_by_cfg: dict[str, dict[int, float]] = {}
    tiles_by_cfg: dict[str, dict[int, int]] = {}
    meta_by_cfg: dict[str, dict[str, Any]] = {}

    for name in required_names:
        with (artifacts_dir / f"{name}.json").open("r", encoding="utf-8") as f:
            data = json.load(f)
        meta_by_cfg[name] = data["metadata"]
        preds_by_cfg[name] = {}
        latency_by_cfg[name] = {}
        tiles_by_cfg[name] = {}
        for im in data["images"]:
            iid = int(im["image_id"])
            preds_by_cfg[name][iid] = _extract_image_detections(im)
            latency_by_cfg[name][iid] = float(im["latency_ms"])
            tiles_by_cfg[name][iid] = int(im.get("num_tiles", 1))

    # 1. Baseline res_640 evaluation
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

    ref_sahi_name = "v2_dev_sahi_t160_o20_c25"
    ref_sahi_total_s = float(meta_by_cfg[ref_sahi_name]["total_time_s"])

    # 2. Mining scores S01-S07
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
        ev_s = evaluate_method(s_key, rec, budgets=DEFAULT_BUDGETS, tp_small=tp_small, fn_small=fn_small)
        signal_eval[s_key] = {
            "yield_at_5": ev_s["image_mining"]["yield_at_k"][5],
            "yield_at_10": ev_s["image_mining"]["yield_at_k"][10],
            "yield_at_20": ev_s["image_mining"]["yield_at_k"][20],
            "yield_at_30": ev_s["image_mining"]["yield_at_k"][30],
            "ap_ranking": ev_s["image_mining"]["ap_ranking"],
            "spearman_rho": ev_s["image_mining"]["spearman_rho"],
        }

    methods_summary: list[dict[str, Any]] = []

    # M00: Random
    rng16 = random.Random(16)
    m00_scores = {iid: rng16.random() for iid in image_ids}
    m00_ev = evaluate_method(
        "M00_Random_seed16",
        _rank_records(image_ids, m00_scores, baseline_evals),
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
    seed_aps = []
    seed_y10 = []
    for s in range(20):
        rng_s = random.Random(s)
        sc = {iid: rng_s.random() for iid in image_ids}
        evs = evaluate_method(
            f"M00_seed_{s}",
            _rank_records(image_ids, sc, baseline_evals),
            budgets=DEFAULT_BUDGETS,
            tp_small=tp_small,
            fn_small=fn_small,
        )
        seed_aps.append(evs["image_mining"]["ap_ranking"])
        seed_y10.append(evs["image_mining"]["yield_at_k"][10])

    methods_summary.append(
        _build_method_summary(
            "M00_Random",
            "Baseline",
            f"Random sampling (seed=16; 20-seed mean AP={float(np.mean(seed_aps)):.3f})",
            m00_ev,
            ref_sahi_total_s,
            extra={
                "mean_20seeds_ap": float(np.mean(seed_aps)),
                "mean_20seeds_yield_at_10": float(np.mean(seed_y10)),
            },
        )
    )

    # M01: Person Density (S05)
    m01_scores = {iid: per_img_signals[iid]["S05"] for iid in image_ids}
    m01_lats = [latency_by_cfg["v2_dev_res_640"][i] for i in image_ids]
    m01_ev = evaluate_method(
        "M01_PersonDensity",
        _rank_records(image_ids, m01_scores, baseline_evals),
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

    # M02: Low-confidence Mining
    m02_aux_by_img: dict[int, list[dict[str, Any]]] = {}
    m02_scores: dict[int, float] = {}
    for iid in image_ids:
        low_band = [
            d for d in preds_by_cfg["v2_dev_lowconf_005"][iid]
            if 0.05 <= d["conf"] < BASELINE_CONF_THRESH
        ]
        m02_aux_by_img[iid] = low_band
        unm_small = find_unmatched_aux_boxes(preds_by_cfg["v2_dev_res_640"][iid], low_band, small_only=True)
        m02_scores[iid] = float(sum(d["conf"] for d in unm_small))

    m02_rec_fn, m02_rec_fp = _evaluate_recovery_for_pool(
        image_ids, baseline_evals, gt_by_img, preds_by_cfg["v2_dev_res_640"], m02_aux_by_img
    )
    m02_lats = [latency_by_cfg["v2_dev_lowconf_005"][i] for i in image_ids]
    m02_ev = evaluate_method(
        "M02_LowConf_Small",
        _rank_records(image_ids, m02_scores, baseline_evals),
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

    # M03: Multi-resolution Disagreement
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

    # M04: Fixed SAHI (4 tile configs)
    sahi_sensitivity: list[dict[str, Any]] = []
    for cfg_name in sahi_names:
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
                "aux_conf": float(meta.get("aux_conf", 0.25)),
            },
        )
        sahi_sensitivity.append(row)
        methods_summary.append(row)

    # M05: Adaptive SAHI
    adaptive_preds_by_img: dict[int, list[dict[str, Any]]] = {}
    adaptive_lats: list[float] = []
    adaptive_tiles_total = 0
    adaptive_tile_hist: dict[int, int] = defaultdict(int)
    adaptive_scores: dict[int, float] = {}
    adaptive_peak_vram = 0.0

    for iid in image_ids:
        im_info = img_meta_by_id[iid]
        tile = select_adaptive_tile(int(im_info["width"]), int(im_info["height"]), choices=THINH_SAHI_TILES)
        cfg_name = tile_to_sahi[tile]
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
            "Adaptive SAHI tile={160,224,320,480} o20 c25 via clip(round(0.5*min(w,h)),160,480)",
            m05_ev,
            ref_sahi_total_s,
            extra={"tile_histogram": {str(k): int(v) for k, v in sorted(adaptive_tile_hist.items())}},
        )
    )

    # M06: Hybrid Failure Mining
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
    m06_scores = {iid: 0.5 * r_adap[idx] + 0.5 * r_s05[idx] for idx, iid in enumerate(image_ids)}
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

    m06_3sig_scores = {iid: (r_adap[idx] + r_960[idx] + r_s05[idx]) / 3.0 for idx, iid in enumerate(image_ids)}
    m06_3sig_lats = [m06_lats[idx] + latency_by_cfg["v2_dev_res_960"][iid] for idx, iid in enumerate(image_ids)]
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
        forward_passes=(
            adaptive_tiles_total
            + int(meta_by_cfg["v2_dev_res_640"]["forward_passes"])
            + int(meta_by_cfg["v2_dev_res_960"]["forward_passes"])
        ),
        tiles=(
            adaptive_tiles_total
            + int(meta_by_cfg["v2_dev_res_640"]["total_tiles"])
            + int(meta_by_cfg["v2_dev_res_960"]["total_tiles"])
        ),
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

    # M07: Cost-Aware Cascade
    r_low_small = _normalized_ranks([m02_scores[i] for i in image_ids])
    stage1_risk = {iid: 0.5 * r_low_small[idx] + 0.5 * r_s05[idx] for idx, iid in enumerate(image_ids)}
    zero_pred_ids = sorted([iid for iid in image_ids if per_img_signals[iid]["S05"] == 0.0])
    nonzero_pred_ids = sorted(
        [iid for iid in image_ids if per_img_signals[iid]["S05"] > 0.0],
        key=lambda iid: (-stage1_risk[iid], iid),
    )

    cascade_results: list[dict[str, Any]] = []
    for budget_pct in (25, 50, 75, 100):
        n_stage2 = max(1, int(round(len(image_ids) * (budget_pct / 100.0))))
        n_explore = min(len(zero_pred_ids), max(1, int(round(0.20 * n_stage2)))) if zero_pred_ids else 0
        n_exploit = min(len(nonzero_pred_ids), n_stage2 - n_explore)
        if n_exploit + n_explore < n_stage2:
            n_explore = min(len(zero_pred_ids), n_stage2 - n_exploit)

        explore_selected = zero_pred_ids[:n_explore]
        exploit_selected = nonzero_pred_ids[:n_exploit]
        stage2_set = set(explore_selected + exploit_selected)

        final_scores: dict[int, float] = {}
        cascade_lats: list[float] = []
        cascade_aux_by_img: dict[int, list[dict[str, Any]]] = {}
        cascade_tiles = 0
        cascade_fwd = 0

        for iid in image_ids:
            s1_lat = latency_by_cfg["v2_dev_lowconf_005"][iid]
            cascade_fwd += 1
            cascade_tiles += 1
            if iid in stage2_set:
                im_info = img_meta_by_id[iid]
                tile = select_adaptive_tile(int(im_info["width"]), int(im_info["height"]), choices=THINH_SAHI_TILES)
                cfg_name = tile_to_sahi[tile]
                s2_lat = latency_by_cfg[cfg_name][iid]
                s2_tiles = tiles_by_cfg[cfg_name][iid]
                cascade_lats.append(s1_lat + s2_lat)
                cascade_fwd += s2_tiles
                cascade_tiles += s2_tiles
                cascade_aux_by_img[iid] = adaptive_preds_by_img[iid]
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

    pareto_p50_yield10 = compute_pareto_frontier(methods_summary, x_key="p50_ms", y_key="yield_at_10")
    pareto_totals_yield10 = compute_pareto_frontier(methods_summary, x_key="total_s", y_key="yield_at_10")
    pareto_p50_ap = compute_pareto_frontier(methods_summary, x_key="p50_ms", y_key="ap_ranking")
    pareto_totals_ap = compute_pareto_frontier(methods_summary, x_key="total_s", y_key="ap_ranking")

    per_bin_fn = {
        b_name: {
            "total": bin_counts[b_name]["total"],
            "fn": bin_counts[b_name]["fn"],
            "fn_rate": (bin_counts[b_name]["fn"] / float(bin_counts[b_name]["total"])) if bin_counts[b_name]["total"] > 0 else 0.0,
        }
        for b_name, _, _ in HEIGHT_BINS
    }

    report = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "30d",
            "owner": "A03-A05-A06",
            "created": "2026-11-30",
            "expires": "2026-12-30",
        },
        "dataset": str(dev_ann_path),
        "num_images": len(image_ids),
        "baseline_res_640": {
            "small_person_total": tp_small + fn_small,
            "small_person_tp": tp_small,
            "small_person_fn": fn_small,
            "small_person_recall": tp_small / float(tp_small + fn_small) if (tp_small + fn_small) > 0 else 0.0,
            "small_person_fn_rate": fn_small / float(tp_small + fn_small) if (tp_small + fn_small) > 0 else 0.0,
            "fn_images": sum(1 for iid in image_ids if baseline_evals[iid].small_fn > 0),
            "base_rate": sum(1 for iid in image_ids if baseline_evals[iid].small_fn > 0) / float(len(image_ids)),
            "per_height_bin_fn": per_bin_fn,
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

    TOURNAMENT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TOURNAMENT_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def write_tournament_markdown(out_md: Path, report: dict[str, Any]) -> None:
    """Write reports/THINH_V2_DEV_TOURNAMENT.md with full tables and POOL freeze recommendation."""
    base = report["baseline_res_640"]
    methods = sorted(report["methods"], key=lambda m: (-m["ap_ranking"], -m["yield_at_10"], m["p50_ms"]))

    # Select best Pareto-efficient method (excluding M00_Random) prioritizing AP + Yield@10 + FN recovery + Compute Reduction
    non_rand = [m for m in report["methods"] if m["method_id"] != "M00_Random"]
    pareto_ap_ids = set(report["pareto"]["p50_ms_vs_ap_ranking"])
    pareto_y10_ids = set(report["pareto"]["p50_ms_vs_yield_at_10"])
    pareto_union = [m for m in non_rand if m["method_id"] in (pareto_ap_ids | pareto_y10_ids)]
    best_pareto = max(
        pareto_union or non_rand,
        key=lambda m: (m["ap_ranking"], m["yield_at_10"], m["fn_recovery_rate"], m["compute_reduction_pct"]),
    )

    lines = [
        "---",
        "status: ACTIVE_SSOT",
        "ttl: 30d",
        "owner: A03-A05-A06",
        "created: 2026-11-30",
        "expires: 2026-12-30",
        "---",
        "",
        "# Thinh V2 DEV Tournament Report (`M00–M07`)",
        "",
        "## 1. Baseline (`res_640`, `conf=0.30`) on Thinh V2 DEV (50 images)",
        f"- **Small Persons (`0 < h < 32 px`):** `{base['small_person_total']}` total | `{base['small_person_tp']}` TP | `{base['small_person_fn']}` FN",
        f"- **Small-Person Recall:** `{base['small_person_recall']:.4f}` ({100.0 * base['small_person_recall']:.2f}%)",
        f"- **Small-Person FN Rate:** `{base['small_person_fn_rate']:.4f}` ({100.0 * base['small_person_fn_rate']:.2f}%)",
        f"- **Images with >=1 Small-Person FN:** `{base['fn_images']}/50` (base_rate = `{base['base_rate']:.3f}`)",
        f"- **Reference Fixed SAHI (`{base['reference_sahi_config']}`):** `{base['reference_sahi_total_s']:.3f}s` total wall time",
        "",
        "### Per-Height-Bin Baseline FN Breakdown",
        "| Bin | Height Range (px) | Total GT | FN | FN Rate |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ]
    for b_name, lo, hi in HEIGHT_BINS:
        st = base["per_height_bin_fn"][b_name]
        rng = f"[{int(lo)}, inf)" if hi == float("inf") else f"[{int(lo)}, {int(hi)})"
        lines.append(f"| `{b_name}` | `{rng}` | {st['total']} | {st['fn']} | {100.0 * st['fn_rate']:.2f}% |")

    lines.extend(
        [
            "",
            "## 2. Method Tournament (`M00–M07`, sorted by AP Ranking)",
            "| Method | Family | Y@5 | Y@10 | Y@20 | Y@30 | AP Rank | FN Rec | Rec Prec | p50 (ms) | Total (s) | Compute Red. |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for m in methods:
        lines.append(
            f"| `{m['method_id']}` | {m['family']} | "
            f"{m['yield_at_5']:.3f} | {m['yield_at_10']:.3f} | {m['yield_at_20']:.3f} | {m['yield_at_30']:.3f} | "
            f"{m['ap_ranking']:.3f} | {100.0 * m['fn_recovery_rate']:.1f}% | {100.0 * m['recovery_precision']:.1f}% | "
            f"{m['p50_ms']:.1f} | {m['total_s']:.2f} | {m['compute_reduction_pct']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Mining Scores (`S01–S07`)",
            "| Signal | Y@5 | Y@10 | Y@20 | Y@30 | AP Ranking | Spearman rho |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for s_key, s_val in report["mining_scores_s01_s07"].items():
        lines.append(
            f"| `{s_key}` | {s_val['yield_at_5']:.3f} | {s_val['yield_at_10']:.3f} | "
            f"{s_val['yield_at_20']:.3f} | {s_val['yield_at_30']:.3f} | "
            f"{s_val['ap_ranking']:.3f} | {s_val['spearman_rho']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Pareto Frontier & POOL Freeze Recommendation",
            f"- **Pareto (`p50_ms` vs `AP Ranking`):** `{', '.join(report['pareto']['p50_ms_vs_ap_ranking'])}`",
            f"- **Pareto (`p50_ms` vs `Yield@10`):** `{', '.join(report['pareto']['p50_ms_vs_yield_at_10'])}`",
            f"- **Recommended Method to Freeze for POOL:** **`{best_pareto['method_id']}`**",
            f"  - `Yield@5/10/20/30`: `{best_pareto['yield_at_5']:.3f} / {best_pareto['yield_at_10']:.3f} / {best_pareto['yield_at_20']:.3f} / {best_pareto['yield_at_30']:.3f}`",
            f"  - `AP Ranking`: `{best_pareto['ap_ranking']:.3f}`",
            f"  - `FN Recovery`: `{100.0 * best_pareto['fn_recovery_rate']:.1f}%` (`{best_pareto['recovered_fn_small']}/{base['small_person_fn']}` small FNs)",
            f"  - `p50_ms`: `{best_pareto['p50_ms']:.1f} ms` | `Compute Reduction`: `{best_pareto['compute_reduction_pct']:.1f}%` vs `SAHI t160_o20_c25`",
            "",
        ]
    )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    src_manifest = DATASET_ROOT / "data_manifest.csv"
    dev_ann_path = DATASET_ROOT / "labels_dev" / "instances_dev.json"
    dev_images_dir = DATASET_ROOT / "images" / "dev"

    _, records, manifest_stats = prepare_local_manifest(src_manifest, LOCAL_MANIFEST_PATH)
    cfg = QualityGateConfig(
        expected_total_images=200,
        expected_dev_count=50,
        expected_pool_count=150,
        v1_meta_path=V1_META_PATH,
        public_pool_dir=None,
        check_public_pool_leakage=False,
    )
    gate_res = run_data_quality_gate(
        manifest=records,
        image_root=DATASET_ROOT / "images",
        dev_annotations=dev_ann_path,
        config=cfg,
    )
    gt_bias = analyze_dev_gt_bias(dev_ann_path)
    write_acceptance_report(ACCEPTANCE_MD_PATH, gate_res, manifest_stats, gt_bias)

    run_gpu_inference_suite(dev_images_dir, ARTIFACTS_DIR)
    report = evaluate_thinh_dev_tournament(dev_ann_path, ARTIFACTS_DIR)
    write_tournament_markdown(TOURNAMENT_MD_PATH, report)

    print(f"[DONE] Gate passed={gate_res.passed} | Reports: {ACCEPTANCE_MD_PATH}, {TOURNAMENT_JSON_PATH}, {TOURNAMENT_MD_PATH}")


if __name__ == "__main__":
    main()

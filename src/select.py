# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A04-A05-A07
# @created: 2026-11-30
# @expires: never
"""Deterministic POOL selection and protocol freeze for Day 16 Lab A.

CRITICAL ANTI-LEAKAGE: This script MUST ONLY read:
  - public_pool/metadata.json
  - artifacts/pool_yolo_preds.json
  - artifacts/pool_sahi_480.json
It NEVER touches private_gt/annotations_pool.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> Any:
    """Load JSON file with UTF-8 encoding."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: Any) -> None:
    """Write JSON file with UTF-8 encoding and stable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def run_selection(
    metadata_path: Path,
    yolo_preds_path: Path,
    sahi_path: Path,
    protocol_doc_path: Path,
    out_dir: Path,
    k: int = 30,
    seed: int = 16,
) -> dict[str, Any]:
    """Select K=30 images for Baseline and Proposed, lock CSVs, and record hashes."""
    pool_meta: list[dict[str, Any]] = load_json(metadata_path)
    yolo_data: dict[str, Any] = load_json(yolo_preds_path)
    sahi_data: dict[str, Any] = load_json(sahi_path)

    meta_by_id: dict[int, dict[str, Any]] = {int(item["image_id"]): item for item in pool_meta}
    if len(meta_by_id) != len(pool_meta):
        raise ValueError("Duplicate image_id found in public_pool/metadata.json")

    yolo_by_id: dict[int, dict[str, Any]] = {int(item["image_id"]): item for item in yolo_data["images"]}
    sahi_by_id: dict[int, dict[str, Any]] = {int(item["image_id"]): item for item in sahi_data["images"]}

    pool_ids = sorted(meta_by_id.keys())
    if set(yolo_by_id.keys()) != set(pool_ids):
        raise ValueError("Mismatch between metadata.json and pool_yolo_preds.json image_ids")
    if set(sahi_by_id.keys()) != set(pool_ids):
        raise ValueError("Mismatch between metadata.json and pool_sahi_480.json image_ids")

    # 1. Baseline: random.Random(16).sample on sorted image_ids
    rng = random.Random(seed)
    baseline_ids = rng.sample(pool_ids, k)

    baseline_csv = out_dir / "baseline_locked.csv"
    out_dir.mkdir(parents=True, exist_ok=True)
    with baseline_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "sample_id", "image_id", "seed"])
        for rank, img_id in enumerate(baseline_ids, start=1):
            sample_id = Path(meta_by_id[img_id]["file_name"]).stem
            writer.writerow([rank, sample_id, img_id, seed])

    # 2. Proposed: sort by (-sahi_score, -yolo_person_count, image_id)
    candidates: list[dict[str, Any]] = []
    for img_id in pool_ids:
        sahi_entry = sahi_by_id[img_id]
        yolo_entry = yolo_by_id[img_id]
        yolo_count = len(yolo_entry["detections"])
        if "yolo_person_count" in sahi_entry and int(sahi_entry["yolo_person_count"]) != yolo_count:
            raise ValueError(f"YOLO count mismatch for image_id={img_id}")
        candidates.append(
            {
                "image_id": img_id,
                "sample_id": Path(meta_by_id[img_id]["file_name"]).stem,
                "sahi_score": float(sahi_entry["mining_score"]),
                "disagreement_count": int(sahi_entry["disagreement_count"]),
                "yolo_person_count": yolo_count,
            }
        )

    candidates.sort(key=lambda r: (-r["sahi_score"], -r["yolo_person_count"], r["image_id"]))
    proposed_rows = candidates[:k]
    proposed_ids = [r["image_id"] for r in proposed_rows]

    proposed_csv = out_dir / "proposed_locked.csv"
    with proposed_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["rank", "sample_id", "image_id", "sahi_score", "disagreement_count", "yolo_person_count"]
        )
        for rank, row in enumerate(proposed_rows, start=1):
            writer.writerow(
                [
                    rank,
                    row["sample_id"],
                    row["image_id"],
                    f"{row['sahi_score']:.6f}",
                    row["disagreement_count"],
                    row["yolo_person_count"],
                ]
            )

    # 3. Verify uniqueness and pool membership
    assert len(baseline_ids) == k and len(set(baseline_ids)) == k, "Baseline must have K unique images"
    assert len(proposed_ids) == k and len(set(proposed_ids)) == k, "Proposed must have K unique images"
    assert set(baseline_ids).issubset(set(pool_ids)), "Baseline contains non-POOL image"
    assert set(proposed_ids).issubset(set(pool_ids)), "Proposed contains non-POOL image"

    overlap_ids = sorted(set(baseline_ids) & set(proposed_ids))
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 4. Write frozen_protocol.json
    frozen_protocol_path = out_dir / "frozen_protocol.json"
    frozen_protocol = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "permanent",
            "owner": "A04-A05-A07",
            "created": "2026-11-30",
            "expires": "never",
        },
        "frozen_at_utc": timestamp_utc,
        "team_id": "T048",
        "lab": "Day 16 Lab A",
        "dataset": {
            "name": "COCO 2017 val",
            "total_images": 200,
            "dev_count": 40,
            "pool_count": len(pool_ids),
            "split_seed": seed,
            "duplicates": 0,
        },
        "small_person_definition": {
            "category_id": 1,
            "category_name": "person",
            "iscrowd": 0,
            "height_px_gt": 0,
            "height_px_lt": 32,
        },
        "detector": {
            "weights": "yolo26n-seg.pt",
            "weights_sha256": yolo_data["metadata"]["weights_sha256"],
            "imgsz": 640,
            "conf_threshold": 0.30,
            "iou_verify": 0.50,
            "matching": "one-to-one",
        },
        "baseline": {
            "method": "random_without_replacement",
            "k": k,
            "seed": seed,
            "input_order": "sorted image_id ascending",
        },
        "proposed": {
            "method": "sahi_480_disagreement_mining",
            "tile_size": 480,
            "overlap_ratio": 0.20,
            "aux_conf": 0.25,
            "match_iou": 0.50,
            "dev_justification": {
                "f1": 0.8000,
                "spearman_rho": 0.8260,
                "tie_breaker": "yolo_detected_persons",
                "tie_breaker_dev_rho": 0.4833,
                "final_tie_breaker": "image_id ascending",
            },
            "sort_key": "(-sahi_score, -yolo_person_count, image_id)",
            "k": k,
        },
        "anti_leakage": {
            "private_gt_accessed": False,
            "inputs_read": [
                str(metadata_path).replace("\\", "/"),
                str(yolo_preds_path).replace("\\", "/"),
                str(sahi_path).replace("\\", "/"),
            ],
        },
    }
    write_json(frozen_protocol_path, frozen_protocol)

    # 5. Write selection_hashes.json
    hashes = {
        "artifacts/baseline_locked.csv": compute_sha256(baseline_csv),
        "artifacts/proposed_locked.csv": compute_sha256(proposed_csv),
        "public_pool/metadata.json": compute_sha256(metadata_path),
        "docs/PROTOCOL.md": compute_sha256(protocol_doc_path),
    }
    selection_hashes_path = out_dir / "selection_hashes.json"
    selection_hashes = {
        "_meta": {
            "status": "ACTIVE_SSOT",
            "ttl": "permanent",
            "owner": "A04-A05-A07",
            "created": "2026-11-30",
            "expires": "never",
        },
        "timestamp_utc": timestamp_utc,
        "hashes": hashes,
        "verification": {
            "pool_count": len(pool_ids),
            "k": k,
            "baseline_unique_count": len(set(baseline_ids)),
            "proposed_unique_count": len(set(proposed_ids)),
            "overlap_count": len(overlap_ids),
            "overlap_image_ids": overlap_ids,
        },
    }
    write_json(selection_hashes_path, selection_hashes)

    print(f"[select] Baseline locked: {baseline_csv} ({len(baseline_ids)} unique)")
    print(f"[select] Proposed locked: {proposed_csv} ({len(proposed_ids)} unique)")
    print(f"[select] Overlap between Baseline & Proposed: {len(overlap_ids)} {overlap_ids}")
    for path_key, digest in hashes.items():
        print(f"[select] SHA-256 {path_key}: {digest}")
    return selection_hashes


def main() -> None:
    parser = argparse.ArgumentParser(description="Lock Baseline & Proposed K=30 POOL selections.")
    parser.add_argument("--metadata", type=Path, default=Path("public_pool/metadata.json"))
    parser.add_argument("--yolo-preds", type=Path, default=Path("artifacts/pool_yolo_preds.json"))
    parser.add_argument("--sahi-preds", type=Path, default=Path("artifacts/pool_sahi_480.json"))
    parser.add_argument("--protocol-doc", type=Path, default=Path("docs/PROTOCOL.md"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--k", type=int, default=30)
    parser.add_argument("--seed", type=int, default=16)
    args = parser.parse_args()

    run_selection(
        metadata_path=args.metadata,
        yolo_preds_path=args.yolo_preds,
        sahi_path=args.sahi_preds,
        protocol_doc_path=args.protocol_doc,
        out_dir=args.out_dir,
        k=args.k,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

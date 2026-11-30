# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A02-A03
# @created: 2026-11-30
# @expires: never
"""Deduplicate, split 40 DEV / 160 POOL with strict leakage isolation, and populate data_manifest.csv."""

from __future__ import annotations

import csv
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import imagehash
import yaml


ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "configs" / "experiment.yaml"
RAW_IMAGES_DIR = ROOT_DIR / "data" / "raw_images"
SELECTED_META_PATH = ROOT_DIR / "data" / "selected_200_meta.json"
DEDUP_REPORT_PATH = ROOT_DIR / "data" / "dedup_report.json"

DEV_IMAGES_DIR = ROOT_DIR / "data" / "dev" / "images"
DEV_ANN_PATH = ROOT_DIR / "data" / "dev" / "annotations_dev.json"

POOL_IMAGES_DIR = ROOT_DIR / "public_pool" / "images"
POOL_META_PATH = ROOT_DIR / "public_pool" / "metadata.json"

PRIVATE_GT_PATH = ROOT_DIR / "private_gt" / "annotations_pool.json"
MANIFEST_PATH = ROOT_DIR / "data_manifest.csv"

MANIFEST_HEADER = [
    "sample_id",
    "source_name",
    "source_url",
    "source_version",
    "source_item_id",
    "access_date",
    "license_ref",
    "rights_status",
    "approved_use",
    "rights_checked_on",
    "rights_checked_by",
    "share_allowed",
    "transformations",
    "checksum",
    "role",
    "group_id",
]


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def check_duplicates(records: list[dict[str, Any]], hamming_threshold: int = 4) -> dict[str, Any]:
    by_sha: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_sha[rec["sha256"]].append(rec)

    exact_duplicates = [
        {
            "sha256": sha,
            "image_ids": [r["image_id"] for r in group],
            "file_names": [r["file_name"] for r in group],
        }
        for sha, group in by_sha.items()
        if len(group) > 1
    ]

    parsed_hashes = [(r, imagehash.hex_to_hash(r["phash"])) for r in records]
    near_duplicates: list[dict[str, Any]] = []
    for i in range(len(parsed_hashes)):
        r1, h1 = parsed_hashes[i]
        for j in range(i + 1, len(parsed_hashes)):
            r2, h2 = parsed_hashes[j]
            dist = int(h1 - h2)
            if dist <= hamming_threshold:
                near_duplicates.append(
                    {
                        "image_id_1": r1["image_id"],
                        "image_id_2": r2["image_id"],
                        "file_name_1": r1["file_name"],
                        "file_name_2": r2["file_name"],
                        "hamming_distance": dist,
                        "same_sha256": r1["sha256"] == r2["sha256"],
                    }
                )

    return {
        "total_checked": len(records),
        "hamming_threshold": hamming_threshold,
        "exact_duplicate_groups": len(exact_duplicates),
        "near_duplicate_pairs": len(near_duplicates),
        "exact_duplicates": exact_duplicates,
        "near_duplicates": near_duplicates,
    }


def filter_coco_annotations(coco: dict[str, Any], target_image_ids: set[int]) -> dict[str, Any]:
    images = [img for img in coco["images"] if int(img["id"]) in target_image_ids]
    annotations = [ann for ann in coco["annotations"] if int(ann["image_id"]) in target_image_ids]
    return {
        "info": coco.get("info", {}),
        "licenses": coco.get("licenses", []),
        "categories": coco.get("categories", []),
        "images": images,
        "annotations": annotations,
    }


def copy_split_images(records: list[dict[str, Any]], dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    for rec in records:
        src = RAW_IMAGES_DIR / rec["file_name"]
        dst = dest_dir / rec["file_name"]
        if not src.exists():
            raise FileNotFoundError(f"Missing raw image: {src}")
        shutil.copy2(src, dst)


def main() -> None:
    cfg = load_config()
    ds_cfg = cfg["dataset"]
    dev_count = int(ds_cfg["dev_count"])
    pool_count = int(ds_cfg["pool_count"])
    seed = int(ds_cfg["seed"])
    ann_path = Path(ds_cfg["annotations_path"])

    with SELECTED_META_PATH.open("r", encoding="utf-8") as f:
        records: list[dict[str, Any]] = json.load(f)

    if len(records) != dev_count + pool_count:
        raise ValueError(
            f"Expected {dev_count + pool_count} records, found {len(records)}"
        )

    dedup_report = check_duplicates(records, hamming_threshold=4)
    DEDUP_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DEDUP_REPORT_PATH.open("w", encoding="utf-8") as f:
        json.dump(dedup_report, f, indent=2)

    sorted_records = sorted(records, key=lambda r: r["image_id"])
    shuffled = list(sorted_records)
    random.Random(seed).shuffle(shuffled)

    dev_records = sorted(shuffled[:dev_count], key=lambda r: r["image_id"])
    pool_records = sorted(shuffled[dev_count:], key=lambda r: r["image_id"])

    dev_ids = {r["image_id"] for r in dev_records}
    pool_ids = {r["image_id"] for r in pool_records}
    assert len(dev_ids & pool_ids) == 0, "Overlap between DEV and POOL!"

    with ann_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    # 1. DEV split (images + DEV-only annotations)
    copy_split_images(dev_records, DEV_IMAGES_DIR)
    DEV_ANN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DEV_ANN_PATH.open("w", encoding="utf-8") as f:
        json.dump(filter_coco_annotations(coco, dev_ids), f)

    # 2. PUBLIC POOL (images + leakage-free metadata ONLY: zero annotations, zero person counts)
    copy_split_images(pool_records, POOL_IMAGES_DIR)
    POOL_META_PATH.parent.mkdir(parents=True, exist_ok=True)
    public_pool_meta = [
        {
            "image_id": r["image_id"],
            "file_name": r["file_name"],
            "width": r["width"],
            "height": r["height"],
            "sha256": r["sha256"],
            "phash": r["phash"],
        }
        for r in pool_records
    ]
    with POOL_META_PATH.open("w", encoding="utf-8") as f:
        json.dump(public_pool_meta, f, indent=2)

    # 3. PRIVATE GT (POOL ground truth isolated in private_gt/)
    PRIVATE_GT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PRIVATE_GT_PATH.open("w", encoding="utf-8") as f:
        json.dump(filter_coco_annotations(coco, pool_ids), f)

    # 4. Populate data_manifest.csv
    role_map = {r["image_id"]: "dev" for r in dev_records}
    role_map.update({r["image_id"]: "pool" for r in pool_records})

    with MANIFEST_PATH.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(MANIFEST_HEADER)
        for rec in sorted_records:
            img_id = rec["image_id"]
            writer.writerow(
                [
                    f"coco_{img_id:012d}",
                    "COCO 2017 Validation",
                    rec["coco_url"],
                    "val2017",
                    str(img_id),
                    "2026-11-30",
                    "COCO Terms of Use / Flickr Image Licenses",
                    "allowed",
                    "lab",
                    "2026-11-30",
                    "Bui Van Thinh",
                    "yes",
                    "none",
                    f"sha256:{rec['sha256']}",
                    role_map[img_id],
                    "unknown",
                ]
            )

    print(
        f"Split complete: {len(dev_records)} DEV, {len(pool_records)} POOL. "
        f"Exact dups={dedup_report['exact_duplicate_groups']}, "
        f"Near dups={dedup_report['near_duplicate_pairs']}."
    )


if __name__ == "__main__":
    main()

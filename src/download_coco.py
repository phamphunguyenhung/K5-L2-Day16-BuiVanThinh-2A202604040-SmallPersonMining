# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A02-A03
# @created: 2026-11-30
# @expires: never
"""Download 200 deterministically sampled COCO val2017 images and record metadata."""

from __future__ import annotations

import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import imagehash
import requests
import yaml
from PIL import Image


ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "configs" / "experiment.yaml"
RAW_IMAGES_DIR = ROOT_DIR / "data" / "raw_images"
SELECTED_META_PATH = ROOT_DIR / "data" / "selected_200_meta.json"


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_and_hash_image(file_path: Path) -> tuple[int, int, str, str]:
    with Image.open(file_path) as img:
        img.load()
        width, height = img.size
        phash = str(imagehash.phash(img))
    sha256 = compute_sha256(file_path)
    return width, height, sha256, phash


def download_one(img_info: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    file_name = img_info["file_name"]
    dest_path = out_dir / file_name
    url = img_info["coco_url"]

    needs_download = True
    if dest_path.exists() and dest_path.stat().st_size > 0:
        try:
            width, height, sha256, phash = verify_and_hash_image(dest_path)
            needs_download = False
        except Exception:
            needs_download = True

    if needs_download:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
        tmp_path.write_bytes(resp.content)
        tmp_path.replace(dest_path)
        width, height, sha256, phash = verify_and_hash_image(dest_path)

    return {
        "image_id": int(img_info["id"]),
        "file_name": file_name,
        "coco_url": url,
        "width": int(width),
        "height": int(height),
        "sha256": sha256,
        "phash": phash,
        "license": img_info.get("license"),
        "date_captured": img_info.get("date_captured"),
    }


def main() -> None:
    cfg = load_config()
    ds_cfg = cfg["dataset"]
    ann_path = Path(ds_cfg["annotations_path"])
    total_images = int(ds_cfg["total_images"])
    seed = int(ds_cfg["seed"])

    RAW_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    SELECTED_META_PATH.parent.mkdir(parents=True, exist_ok=True)

    with ann_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    images_by_id = {int(img["id"]): img for img in coco["images"]}
    sorted_ids = sorted(images_by_id.keys())
    sampled_ids = sorted(random.Random(seed).sample(sorted_ids, total_images))
    selected_infos = [images_by_id[i] for i in sampled_ids]

    results: list[dict[str, Any]] = []
    errors: list[tuple[int, str]] = []

    with ThreadPoolExecutor(max_workers=16) as executor:
        future_map = {
            executor.submit(download_one, info, RAW_IMAGES_DIR): int(info["id"])
            for info in selected_infos
        }
        for fut in as_completed(future_map):
            img_id = future_map[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                errors.append((img_id, repr(exc)))

    if errors:
        raise RuntimeError(f"Failed to download {len(errors)} images: {errors[:5]}")

    results.sort(key=lambda r: r["image_id"])
    with SELECTED_META_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(
        f"Downloaded and verified {len(results)}/{total_images} images "
        f"(seed={seed}) -> {SELECTED_META_PATH}"
    )


if __name__ == "__main__":
    main()

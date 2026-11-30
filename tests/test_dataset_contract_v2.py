# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A03-A04
# @created: 2026-11-30
# @expires: never
"""Unit tests for Protocol V2 Dataset Contract & Data Quality Gate."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from src.protocol.dataset_contract import (
    QualityGateConfig,
    compute_phash_hex,
    compute_sha256_file,
    hamming_distance_hex,
    load_manifest,
    run_data_quality_gate,
)

ROOT = Path(__file__).resolve().parent.parent
V1_META_PATH = ROOT / "data" / "selected_200_meta.json"


def _make_distinct_image(path: Path, seed: int, width: int = 64, height: int = 64) -> tuple[str, str]:
    rng = np.random.default_rng(seed)
    # Create structured multi-frequency pattern so pHash values are well separated
    y, x = np.mgrid[0:height, 0:width]
    freq_x = 1.0 + (seed % 7) * 0.7
    freq_y = 1.0 + ((seed // 7) % 7) * 0.7
    phase = (seed * 1.37) % (2.0 * np.pi)
    base = 127.5 + 80.0 * np.sin(x / freq_x + phase) * np.cos(y / freq_y - phase)
    noise = rng.normal(0.0, 25.0, size=(height, width))
    gray = np.clip(base + noise, 0, 255).astype(np.uint8)
    rgb = np.stack([gray, np.roll(gray, seed % 5 + 1, axis=0), np.roll(gray, seed % 3 + 1, axis=1)], axis=-1)
    img = Image.fromarray(rgb, mode="RGB")
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return compute_sha256_file(path), compute_phash_hex(img)


class TestDatasetContractV2(unittest.TestCase):
    def _build_synthetic_dataset(
        self,
        tmp_dir: Path,
        total_images: int = 20,
        dev_count: int = 4,
        pool_count: int = 16,
    ) -> tuple[list[dict], Path, dict, QualityGateConfig]:
        img_root = tmp_dir / "images"
        public_pool = tmp_dir / "public_pool"
        public_pool.mkdir(parents=True, exist_ok=True)
        (public_pool / "pool_manifest.json").write_text(
            json.dumps({"images": [{"file_name": "p_0.png"}]}), encoding="utf-8"
        )

        records: list[dict] = []
        dev_annotations: dict = {
            "categories": [{"id": 1, "name": "person"}],
            "annotations": [],
        }

        for idx in range(total_images):
            split = "dev" if idx < dev_count else "pool"
            fname = f"v2_{split}_{idx:04d}.png"
            fpath = img_root / split / fname
            sha, ph = _make_distinct_image(fpath, seed=1000 + idx * 13)
            img_id = 9_000_000 + idx
            records.append(
                {
                    "image_id": img_id,
                    "file_name": fname,
                    "split": split,
                    "width": 64,
                    "height": 64,
                    "rights_status": "cc-by-4.0",
                    "sha256": sha,
                    "phash": ph,
                }
            )
            if split == "dev":
                # Give every dev image 2 small persons so coverage=1.0, concentration=0.25
                for b in range(2):
                    dev_annotations["annotations"].append(
                        {
                            "image_id": img_id,
                            "category_id": 1,
                            "iscrowd": 0,
                            "bbox": [5.0 + b * 15, 5.0, 10.0, 20.0],
                        }
                    )

        cfg = QualityGateConfig(
            expected_total_images=total_images,
            expected_dev_count=dev_count,
            expected_pool_count=pool_count,
            v1_meta_path=V1_META_PATH if V1_META_PATH.exists() else None,
            public_pool_dir=public_pool,
            phash_hamming_threshold=2,
            min_dev_small_person_coverage=0.50,
            max_dev_concentration_ratio=0.40,
        )
        return records, img_root, dev_annotations, cfg

    def test_valid_dataset_passes_gate_csv_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            records, img_root, dev_anns, cfg = self._build_synthetic_dataset(tmp)

            csv_path = tmp / "manifest.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
                writer.writeheader()
                writer.writerows(records)

            loaded = load_manifest(csv_path)
            self.assertEqual(len(loaded), 20)

            res = run_data_quality_gate(csv_path, image_root=img_root, dev_annotations=dev_anns, config=cfg)
            self.assertTrue(res.passed, msg=f"Unexpected gate errors: {res.errors}")
            self.assertEqual(res.summary["checks_failed"], 0)

    def test_200_image_count_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            records, img_root, dev_anns, cfg = self._build_synthetic_dataset(tmp)
            cfg.expected_total_images = 200
            cfg.expected_dev_count = 40
            cfg.expected_pool_count = 160
            res = run_data_quality_gate(records, image_root=img_root, dev_annotations=dev_anns, config=cfg)
            self.assertFalse(res.passed)
            self.assertFalse(res.checks["image_count"].passed)

    def test_missing_file_corrupt_pil_and_bad_rights(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            records, img_root, dev_anns, cfg = self._build_synthetic_dataset(tmp)
            # Remove one file
            (img_root / "pool" / records[5]["file_name"]).unlink()
            # Corrupt another file
            (img_root / "pool" / records[6]["file_name"]).write_bytes(b"not_an_image")
            # Invalid rights_status
            records[7]["rights_status"] = "restricted"

            res = run_data_quality_gate(records, image_root=img_root, dev_annotations=dev_anns, config=cfg)
            self.assertFalse(res.passed)
            self.assertFalse(res.checks["missing_files"].passed)
            self.assertFalse(res.checks["pil_integrity_and_dimensions"].passed)
            self.assertFalse(res.checks["rights_status"].passed)

    def test_duplicate_sha256_and_cross_split_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            records, img_root, dev_anns, cfg = self._build_synthetic_dataset(tmp)
            # Make pool image identical to dev image 0
            src = img_root / "dev" / records[0]["file_name"]
            dst = img_root / "pool" / records[4]["file_name"]
            dst.write_bytes(src.read_bytes())
            records[4]["sha256"] = records[0]["sha256"]
            records[4]["phash"] = records[0]["phash"]

            res = run_data_quality_gate(records, image_root=img_root, dev_annotations=dev_anns, config=cfg)
            self.assertFalse(res.passed)
            self.assertFalse(res.checks["duplicate_rate"].passed)
            self.assertFalse(res.checks["cross_split_overlap"].passed)

    def test_cross_version_overlap_with_v1(self) -> None:
        if not V1_META_PATH.exists():
            self.skipTest("data/selected_200_meta.json not present")
        with V1_META_PATH.open("r", encoding="utf-8") as f:
            v1_first = json.load(f)[0]

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            records, img_root, dev_anns, cfg = self._build_synthetic_dataset(tmp)
            records[5]["image_id"] = v1_first["image_id"]
            res = run_data_quality_gate(records, image_root=img_root, dev_annotations=dev_anns, config=cfg)
            self.assertFalse(res.passed)
            self.assertFalse(res.checks["cross_version_overlap"].passed)

    def test_dev_concentration_and_public_pool_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            records, img_root, _, cfg = self._build_synthetic_dataset(tmp)
            # Put all small persons into a single dev image -> concentration = 1.0 > 0.40, coverage = 0.25 < 0.50
            concentrated_anns = {
                "categories": [{"id": 1, "name": "person"}],
                "annotations": [
                    {
                        "image_id": records[0]["image_id"],
                        "category_id": 1,
                        "iscrowd": 0,
                        "bbox": [5.0, 5.0, 10.0, 18.0],
                    }
                    for _ in range(5)
                ],
            }
            # Inject GT leakage into public_pool
            (cfg.public_pool_dir / "leaked_annotations.json").write_text(
                json.dumps({"annotations": [{"bbox": [1, 2, 3, 4]}]}),
                encoding="utf-8",
            )
            res = run_data_quality_gate(
                records, image_root=img_root, dev_annotations=concentrated_anns, config=cfg
            )
            self.assertFalse(res.passed)
            self.assertFalse(res.checks["dev_small_person_coverage_and_concentration"].passed)
            self.assertFalse(res.checks["public_pool_zero_gt_leakage"].passed)

    def test_hamming_distance_helper(self) -> None:
        self.assertEqual(hamming_distance_hex("0000000000000000", "000000000000000f"), 4)
        self.assertEqual(hamming_distance_hex("ffffffffffffffff", "ffffffffffffffff"), 0)


if __name__ == "__main__":
    unittest.main()

# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A03-A04
# @created: 2026-11-30
# @expires: never
"""Dataset Contract and Data Quality Gate for Protocol V2."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_V1_META_PATH = ROOT / "data" / "selected_200_meta.json"
DEFAULT_PUBLIC_POOL_DIR = ROOT / "public_pool"

FORBIDDEN_RIGHTS_STATUSES = frozenset(
    {
        "restricted",
        "unknown",
        "rejected",
        "violation",
        "copyright_claimed",
    }
)

GT_LEAKAGE_KEYS = frozenset(
    {
        "annotations",
        "gt_boxes",
        "ground_truth",
        "small_person_count",
        "iscrowd",
        "gt_count",
        "fn_count",
    }
)

GT_LEAKAGE_FILENAME_TOKENS = (
    "annotation",
    "annotations",
    "ground_truth",
    "private_gt",
    "instances_",
    "_gt",
    "gt_",
)


@dataclass
class DatasetRecord:
    """Normalized manifest record for one dataset image."""

    image_id: str | int
    file_name: str
    split: str = ""
    file_path: str | None = None
    width: int | None = None
    height: int | None = None
    rights_status: str = ""
    sha256: str = ""
    phash: str = ""
    small_person_count: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class QualityGateConfig:
    """Thresholds and rules for the Protocol V2 Data Quality Gate."""

    expected_total_images: int = 200
    expected_dev_count: int | None = 40
    expected_pool_count: int | None = 160
    v1_meta_path: Path | None = DEFAULT_V1_META_PATH
    public_pool_dir: Path | None = DEFAULT_PUBLIC_POOL_DIR
    phash_hamming_threshold: int = 4
    max_duplicate_rate: float = 0.0
    max_cross_split_overlap: int = 0
    max_cross_version_overlap: int = 0
    min_dev_small_person_coverage: float = 0.20
    max_dev_concentration_ratio: float = 0.35
    forbidden_rights_statuses: frozenset[str] = FORBIDDEN_RIGHTS_STATUSES
    check_files_on_disk: bool = True
    check_pil_integrity: bool = True
    check_public_pool_leakage: bool = True


@dataclass
class CheckResult:
    """Outcome of a single Data Quality Gate check."""

    name: str
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)
    message: str = ""


@dataclass
class QualityGateResult:
    """Aggregated outcome of all Data Quality Gate checks."""

    passed: bool
    checks: dict[str, CheckResult] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "summary": self.summary,
            "errors": self.errors,
            "warnings": self.warnings,
            "checks": {
                name: {
                    "passed": chk.passed,
                    "message": chk.message,
                    "details": chk.details,
                }
                for name, chk in self.checks.items()
            },
        }


def compute_sha256_file(path: Path) -> str:
    """Compute lowercase hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash_hex(image: Image.Image, hash_size: int = 8) -> str:
    """Compute 64-bit difference hash (dHash) as a 16-char hex string."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    val = 0
    for bit in bits:
        val = (val << 1) | int(bool(bit))
    return f"{val:0{hash_size * hash_size // 4}x}"


def compute_phash_hex(image: Image.Image, hash_size: int = 8, highfreq_factor: int = 4) -> str:
    """Compute 64-bit perceptual DCT hash (pHash) as a 16-char hex string."""
    img_size = hash_size * highfreq_factor
    gray = image.convert("L").resize((img_size, img_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float64)

    # 2D DCT-II via separable cosine basis (no external imagehash dependency)
    n = img_size
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    basis = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    dct = basis @ pixels @ basis.T
    dct_low = dct[:hash_size, :hash_size]
    # Exclude DC component at [0, 0] when computing median
    ac_vals = dct_low.flatten()[1:]
    med = float(np.median(ac_vals)) if ac_vals.size > 0 else 0.0
    bits = (dct_low.flatten() > med)
    val = 0
    for bit in bits:
        val = (val << 1) | int(bool(bit))
    return f"{val:0{hash_size * hash_size // 4}x}"


def hamming_distance_hex(hex_a: str, hex_b: str) -> int:
    """Compute Hamming distance between two hex hash strings."""
    if not hex_a or not hex_b:
        return 64
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def _parse_optional_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    return int(val)


def _normalize_record(raw: dict[str, Any]) -> DatasetRecord:
    image_id = raw.get("image_id", raw.get("id", raw.get("file_name", "")))
    file_name = str(raw.get("file_name") or Path(str(raw.get("file_path", ""))).name or "")
    file_path = raw.get("file_path") or raw.get("path")
    split = str(raw.get("split", "")).strip().lower()
    rights_status = str(raw.get("rights_status", raw.get("license_status", raw.get("license", "")))).strip()
    sha256 = str(raw.get("sha256", "")).strip().lower()
    phash = str(raw.get("phash", "")).strip().lower()
    width = _parse_optional_int(raw.get("width"))
    height = _parse_optional_int(raw.get("height"))
    small_person_count = _parse_optional_int(raw.get("small_person_count"))
    return DatasetRecord(
        image_id=image_id,
        file_name=file_name,
        split=split,
        file_path=str(file_path) if file_path is not None else None,
        width=width,
        height=height,
        rights_status=rights_status,
        sha256=sha256,
        phash=phash,
        small_person_count=small_person_count,
        extra={k: v for k, v in raw.items() if k not in {
            "image_id", "id", "file_name", "file_path", "path", "split",
            "rights_status", "license_status", "license", "sha256", "phash",
            "width", "height", "small_person_count",
        }},
    )


def load_manifest(manifest: Path | str | Sequence[dict[str, Any]] | Sequence[DatasetRecord]) -> list[DatasetRecord]:
    """Ingest a dataset manifest from CSV, JSON, or in-memory sequence of dicts/DatasetRecord."""
    if isinstance(manifest, (list, tuple)):
        records: list[DatasetRecord] = []
        for item in manifest:
            if isinstance(item, DatasetRecord):
                records.append(item)
            elif isinstance(item, dict):
                records.append(_normalize_record(item))
            else:
                raise TypeError(f"Unsupported manifest item type: {type(item)!r}")
        return records

    path = Path(manifest)
    if not path.exists():
        raise FileNotFoundError(f"Manifest file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            return [_normalize_record(dict(row)) for row in reader]
    if suffix == ".json":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            rows = data.get("images", data.get("records", []))
        elif isinstance(data, list):
            rows = data
        else:
            raise ValueError(f"Unsupported JSON manifest structure in {path}")
        return [_normalize_record(row) for row in rows]

    raise ValueError(f"Unsupported manifest format: {path.suffix}")


def _resolve_image_path(record: DatasetRecord, image_root: Path | None) -> Path | None:
    candidates: list[Path] = []
    if record.file_path:
        p = Path(record.file_path)
        candidates.append(p if p.is_absolute() or image_root is None else image_root / p)
        if image_root is not None and not p.is_absolute():
            candidates.append(p)
    if record.file_name:
        if image_root is not None:
            if record.split:
                candidates.append(image_root / record.split / record.file_name)
            candidates.append(image_root / record.file_name)
        candidates.append(Path(record.file_name))

    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    return candidates[0] if candidates else None


def _check_image_count(records: Sequence[DatasetRecord], cfg: QualityGateConfig) -> CheckResult:
    total = len(records)
    dev_count = sum(1 for r in records if r.split == "dev")
    pool_count = sum(1 for r in records if r.split == "pool")
    has_splits = any(r.split in {"dev", "pool"} for r in records)

    errors: list[str] = []
    if total != cfg.expected_total_images:
        errors.append(f"Expected {cfg.expected_total_images} images, found {total}")
    if has_splits:
        if cfg.expected_dev_count is not None and dev_count != cfg.expected_dev_count:
            errors.append(f"Expected {cfg.expected_dev_count} dev images, found {dev_count}")
        if cfg.expected_pool_count is not None and pool_count != cfg.expected_pool_count:
            errors.append(f"Expected {cfg.expected_pool_count} pool images, found {pool_count}")

    return CheckResult(
        name="image_count",
        passed=len(errors) == 0,
        message="; ".join(errors) if errors else f"OK ({total} images)",
        details={
            "total": total,
            "expected_total": cfg.expected_total_images,
            "dev_count": dev_count,
            "pool_count": pool_count,
        },
    )


def _check_files_and_pil(
    records: Sequence[DatasetRecord],
    image_root: Path | None,
    cfg: QualityGateConfig,
) -> tuple[CheckResult, CheckResult, dict[int, str], dict[int, str]]:
    missing: list[str] = []
    corrupt: list[str] = []
    dim_mismatch: list[str] = []
    computed_sha256: dict[int, str] = {}
    computed_phash: dict[int, str] = {}

    for idx, rec in enumerate(records):
        resolved = _resolve_image_path(rec, image_root)
        if resolved is None or not resolved.exists():
            missing.append(rec.file_name or str(rec.image_id))
            continue

        if not rec.sha256:
            computed_sha256[idx] = compute_sha256_file(resolved)
        else:
            computed_sha256[idx] = rec.sha256

        if cfg.check_pil_integrity:
            try:
                with Image.open(resolved) as img:
                    img.verify()
                with Image.open(resolved) as img:
                    img.load()
                    w, h = img.size
                    if w <= 0 or h <= 0:
                        corrupt.append(f"{rec.file_name}: non-positive size {(w, h)}")
                        continue
                    if rec.width is not None and rec.width != w:
                        dim_mismatch.append(f"{rec.file_name}: width {rec.width} != {w}")
                    if rec.height is not None and rec.height != h:
                        dim_mismatch.append(f"{rec.file_name}: height {rec.height} != {h}")
                    computed_phash[idx] = rec.phash or compute_phash_hex(img)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                corrupt.append(f"{rec.file_name}: {exc}")
        elif rec.phash:
            computed_phash[idx] = rec.phash

    missing_chk = CheckResult(
        name="missing_files",
        passed=len(missing) == 0,
        message="OK (0 missing)" if not missing else f"{len(missing)} missing files",
        details={"missing_count": len(missing), "missing_files": missing[:20]},
    )
    pil_issues = corrupt + dim_mismatch
    pil_chk = CheckResult(
        name="pil_integrity_and_dimensions",
        passed=len(pil_issues) == 0,
        message="OK" if not pil_issues else f"{len(pil_issues)} PIL/dimension issues",
        details={
            "corrupt_count": len(corrupt),
            "dimension_mismatch_count": len(dim_mismatch),
            "issues": pil_issues[:20],
        },
    )
    return missing_chk, pil_chk, computed_sha256, computed_phash


def _check_rights_status(records: Sequence[DatasetRecord], cfg: QualityGateConfig) -> CheckResult:
    invalid: list[str] = []
    for rec in records:
        status = rec.rights_status.strip().lower()
        if not status or status in cfg.forbidden_rights_statuses:
            invalid.append(f"{rec.file_name or rec.image_id}: rights_status={rec.rights_status!r}")
    return CheckResult(
        name="rights_status",
        passed=len(invalid) == 0,
        message="OK" if not invalid else f"{len(invalid)} invalid rights_status entries",
        details={"invalid_count": len(invalid), "invalid_entries": invalid[:20]},
    )


def _check_duplicates(
    records: Sequence[DatasetRecord],
    sha_map: dict[int, str],
    phash_map: dict[int, str],
    cfg: QualityGateConfig,
) -> CheckResult:
    seen_sha: dict[str, int] = {}
    exact_dup_pairs: list[tuple[str, str]] = []
    for idx, rec in enumerate(records):
        sha = sha_map.get(idx) or rec.sha256
        if not sha:
            continue
        if sha in seen_sha:
            prev = records[seen_sha[sha]]
            exact_dup_pairs.append((prev.file_name or str(prev.image_id), rec.file_name or str(rec.image_id)))
        else:
            seen_sha[sha] = idx

    near_dup_pairs: list[dict[str, Any]] = []
    phash_items = [(idx, phash_map.get(idx) or records[idx].phash) for idx in range(len(records))]
    phash_items = [(idx, ph) for idx, ph in phash_items if ph]
    for i in range(len(phash_items)):
        idx_a, ph_a = phash_items[i]
        for j in range(i + 1, len(phash_items)):
            idx_b, ph_b = phash_items[j]
            dist = hamming_distance_hex(ph_a, ph_b)
            if dist <= cfg.phash_hamming_threshold:
                near_dup_pairs.append(
                    {
                        "a": records[idx_a].file_name or str(records[idx_a].image_id),
                        "b": records[idx_b].file_name or str(records[idx_b].image_id),
                        "hamming": dist,
                    }
                )

    dup_items = {pair[1] for pair in exact_dup_pairs} | {pair["b"] for pair in near_dup_pairs}
    dup_rate = (len(dup_items) / len(records)) if records else 0.0
    passed = dup_rate <= cfg.max_duplicate_rate and len(exact_dup_pairs) == 0 and len(near_dup_pairs) == 0
    return CheckResult(
        name="duplicate_rate",
        passed=passed,
        message=f"duplicate_rate={dup_rate:.4f} (exact={len(exact_dup_pairs)}, near={len(near_dup_pairs)})",
        details={
            "duplicate_rate": dup_rate,
            "exact_duplicate_count": len(exact_dup_pairs),
            "near_duplicate_count": len(near_dup_pairs),
            "exact_duplicates": exact_dup_pairs[:20],
            "near_duplicates": near_dup_pairs[:20],
        },
    )


def _check_cross_split_overlap(
    records: Sequence[DatasetRecord],
    sha_map: dict[int, str],
    phash_map: dict[int, str],
    cfg: QualityGateConfig,
) -> CheckResult:
    dev_indices = [i for i, r in enumerate(records) if r.split == "dev"]
    pool_indices = [i for i, r in enumerate(records) if r.split == "pool"]

    dev_ids = {str(records[i].image_id) for i in dev_indices if records[i].image_id != ""}
    pool_ids = {str(records[i].image_id) for i in pool_indices if records[i].image_id != ""}
    id_overlap = sorted(dev_ids & pool_ids)

    dev_names = {records[i].file_name for i in dev_indices if records[i].file_name}
    pool_names = {records[i].file_name for i in pool_indices if records[i].file_name}
    name_overlap = sorted(dev_names & pool_names)

    dev_shas = {sha_map.get(i) or records[i].sha256 for i in dev_indices if (sha_map.get(i) or records[i].sha256)}
    pool_shas = {sha_map.get(i) or records[i].sha256 for i in pool_indices if (sha_map.get(i) or records[i].sha256)}
    sha_overlap = sorted(dev_shas & pool_shas)

    phash_overlap: list[dict[str, Any]] = []
    for i in dev_indices:
        ph_i = phash_map.get(i) or records[i].phash
        if not ph_i:
            continue
        for j in pool_indices:
            ph_j = phash_map.get(j) or records[j].phash
            if not ph_j:
                continue
            dist = hamming_distance_hex(ph_i, ph_j)
            if dist <= cfg.phash_hamming_threshold:
                phash_overlap.append(
                    {"dev": records[i].file_name, "pool": records[j].file_name, "hamming": dist}
                )

    total_overlaps = len(id_overlap) + len(name_overlap) + len(sha_overlap) + len(phash_overlap)
    return CheckResult(
        name="cross_split_overlap",
        passed=total_overlaps <= cfg.max_cross_split_overlap,
        message=f"cross_split_overlaps={total_overlaps}",
        details={
            "id_overlap": id_overlap,
            "file_name_overlap": name_overlap,
            "sha256_overlap": sha_overlap,
            "phash_overlap": phash_overlap[:20],
        },
    )


def _check_cross_version_overlap(
    records: Sequence[DatasetRecord],
    sha_map: dict[int, str],
    phash_map: dict[int, str],
    cfg: QualityGateConfig,
) -> CheckResult:
    if cfg.v1_meta_path is None or not Path(cfg.v1_meta_path).exists():
        return CheckResult(
            name="cross_version_overlap",
            passed=True,
            message="V1 metadata path not provided/found; skipped",
            details={"skipped": True},
        )

    with Path(cfg.v1_meta_path).open("r", encoding="utf-8") as f:
        v1_meta: list[dict[str, Any]] = json.load(f)

    v1_ids = {str(item.get("image_id")) for item in v1_meta if item.get("image_id") is not None}
    v1_names = {str(item.get("file_name")) for item in v1_meta if item.get("file_name")}
    v1_shas = {str(item.get("sha256", "")).lower() for item in v1_meta if item.get("sha256")}
    v1_phashes = [(str(item.get("file_name", "")), str(item.get("phash", "")).lower()) for item in v1_meta if item.get("phash")]

    id_hits: list[str] = []
    name_hits: list[str] = []
    sha_hits: list[str] = []
    phash_hits: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        if str(rec.image_id) in v1_ids:
            id_hits.append(str(rec.image_id))
        if rec.file_name in v1_names:
            name_hits.append(rec.file_name)
        sha = sha_map.get(idx) or rec.sha256
        if sha and sha in v1_shas:
            sha_hits.append(rec.file_name or str(rec.image_id))
        ph = phash_map.get(idx) or rec.phash
        if ph:
            for v1_name, v1_ph in v1_phashes:
                dist = hamming_distance_hex(ph, v1_ph)
                if dist <= cfg.phash_hamming_threshold:
                    phash_hits.append({"v2": rec.file_name, "v1": v1_name, "hamming": dist})

    unique_overlapping_records = set(id_hits) | set(name_hits) | set(sha_hits) | {h["v2"] for h in phash_hits}
    overlap_count = len(unique_overlapping_records)
    return CheckResult(
        name="cross_version_overlap",
        passed=overlap_count <= cfg.max_cross_version_overlap,
        message=f"cross_version_overlaps={overlap_count}",
        details={
            "overlap_count": overlap_count,
            "id_overlap": id_hits[:20],
            "file_name_overlap": name_hits[:20],
            "sha256_overlap": sha_hits[:20],
            "phash_overlap": phash_hits[:20],
        },
    )


def _extract_dev_small_person_counts(
    records: Sequence[DatasetRecord],
    dev_annotations: dict[str, Any] | Path | str | None,
) -> dict[str, int]:
    dev_records = [r for r in records if r.split == "dev"]
    counts: dict[str, int] = {str(r.image_id): 0 for r in dev_records}

    if dev_annotations is not None:
        if isinstance(dev_annotations, (str, Path)):
            with Path(dev_annotations).open("r", encoding="utf-8") as f:
                coco_data = json.load(f)
        else:
            coco_data = dev_annotations

        person_cat_ids = {
            cat["id"]
            for cat in coco_data.get("categories", [])
            if str(cat.get("name", "")).lower() == "person"
        }
        if not person_cat_ids:
            person_cat_ids = {1}

        for ann in coco_data.get("annotations", []):
            if int(ann.get("iscrowd", 0)) == 1:
                continue
            if ann.get("category_id") not in person_cat_ids:
                continue
            bbox = ann.get("bbox", [])
            if len(bbox) != 4:
                continue
            h = float(bbox[3])
            if 0.0 < h < 32.0:
                img_id = str(ann.get("image_id"))
                if img_id in counts:
                    counts[img_id] += 1
        return counts

    for rec in dev_records:
        if rec.small_person_count is not None:
            counts[str(rec.image_id)] = max(0, int(rec.small_person_count))
    return counts


def _check_dev_coverage_and_concentration(
    records: Sequence[DatasetRecord],
    dev_annotations: dict[str, Any] | Path | str | None,
    cfg: QualityGateConfig,
) -> CheckResult:
    dev_records = [r for r in records if r.split == "dev"]
    if not dev_records:
        return CheckResult(
            name="dev_small_person_coverage_and_concentration",
            passed=False,
            message="No dev split records found",
            details={"dev_count": 0},
        )

    counts = _extract_dev_small_person_counts(records, dev_annotations)
    total_boxes = sum(counts.values())
    images_with_small = sum(1 for c in counts.values() if c > 0)
    coverage = images_with_small / len(dev_records)
    max_boxes_single_img = max(counts.values()) if counts else 0
    concentration_ratio = (max_boxes_single_img / total_boxes) if total_boxes > 0 else 1.0

    passed = (
        coverage >= cfg.min_dev_small_person_coverage
        and concentration_ratio <= cfg.max_dev_concentration_ratio
        and total_boxes > 0
    )
    return CheckResult(
        name="dev_small_person_coverage_and_concentration",
        passed=passed,
        message=(
            f"coverage={coverage:.3f} (min={cfg.min_dev_small_person_coverage}), "
            f"concentration={concentration_ratio:.3f} (max={cfg.max_dev_concentration_ratio})"
        ),
        details={
            "dev_count": len(dev_records),
            "images_with_small_person": images_with_small,
            "total_small_person_boxes": total_boxes,
            "coverage": coverage,
            "max_boxes_in_single_image": max_boxes_single_img,
            "concentration_ratio": concentration_ratio,
        },
    )


def _scan_json_for_gt_keys(obj: Any) -> list[str]:
    found: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in GT_LEAKAGE_KEYS:
                found.append(str(k))
            found.extend(_scan_json_for_gt_keys(v))
    elif isinstance(obj, list):
        for item in obj[:200]:
            found.extend(_scan_json_for_gt_keys(item))
    return sorted(set(found))


def _check_public_pool_zero_gt_leakage(cfg: QualityGateConfig) -> CheckResult:
    pool_dir = cfg.public_pool_dir
    if pool_dir is None or not Path(pool_dir).exists():
        return CheckResult(
            name="public_pool_zero_gt_leakage",
            passed=True,
            message="public_pool directory not present/configured; skipped",
            details={"skipped": True},
        )

    pool_path = Path(pool_dir)
    suspicious_files: list[str] = []
    leaked_json_keys: dict[str, list[str]] = {}

    for p in pool_path.rglob("*"):
        if not p.is_file():
            continue
        lower_name = p.name.lower()
        if any(tok in lower_name for tok in GT_LEAKAGE_FILENAME_TOKENS):
            suspicious_files.append(str(p.relative_to(pool_path)))
        if p.suffix.lower() == ".json":
            try:
                with p.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                keys = _scan_json_for_gt_keys(data)
                if keys:
                    leaked_json_keys[str(p.relative_to(pool_path))] = keys
            except Exception as exc:
                suspicious_files.append(f"{p.relative_to(pool_path)} (unreadable json: {exc})")

    passed = len(suspicious_files) == 0 and len(leaked_json_keys) == 0
    return CheckResult(
        name="public_pool_zero_gt_leakage",
        passed=passed,
        message="OK (zero GT leakage)" if passed else "GT leakage detected in public_pool",
        details={
            "suspicious_files": suspicious_files,
            "leaked_json_keys": leaked_json_keys,
        },
    )


def run_data_quality_gate(
    manifest: Path | str | Sequence[dict[str, Any]] | Sequence[DatasetRecord],
    image_root: Path | str | None = None,
    dev_annotations: dict[str, Any] | Path | str | None = None,
    config: QualityGateConfig | None = None,
) -> QualityGateResult:
    """Ingest a dataset manifest and run all Protocol V2 Data Quality Gate checks."""
    cfg = config or QualityGateConfig()
    root_path = Path(image_root) if image_root is not None else None
    records = load_manifest(manifest)

    checks: dict[str, CheckResult] = {}
    errors: list[str] = []
    warnings: list[str] = []

    checks["image_count"] = _check_image_count(records, cfg)

    if cfg.check_files_on_disk:
        missing_chk, pil_chk, sha_map, phash_map = _check_files_and_pil(records, root_path, cfg)
        checks["missing_files"] = missing_chk
        checks["pil_integrity_and_dimensions"] = pil_chk
    else:
        sha_map = {i: r.sha256 for i, r in enumerate(records) if r.sha256}
        phash_map = {i: r.phash for i, r in enumerate(records) if r.phash}

    checks["rights_status"] = _check_rights_status(records, cfg)
    checks["duplicate_rate"] = _check_duplicates(records, sha_map, phash_map, cfg)
    checks["cross_split_overlap"] = _check_cross_split_overlap(records, sha_map, phash_map, cfg)
    checks["cross_version_overlap"] = _check_cross_version_overlap(records, sha_map, phash_map, cfg)
    checks["dev_small_person_coverage_and_concentration"] = _check_dev_coverage_and_concentration(
        records, dev_annotations, cfg
    )

    if cfg.check_public_pool_leakage:
        checks["public_pool_zero_gt_leakage"] = _check_public_pool_zero_gt_leakage(cfg)

    for name, chk in checks.items():
        if not chk.passed:
            errors.append(f"[{name}] {chk.message}")

    passed = len(errors) == 0
    summary = {
        "total_records": len(records),
        "checks_run": len(checks),
        "checks_passed": sum(1 for c in checks.values() if c.passed),
        "checks_failed": sum(1 for c in checks.values() if not c.passed),
    }

    return QualityGateResult(
        passed=passed,
        checks=checks,
        summary=summary,
        errors=errors,
        warnings=warnings,
    )

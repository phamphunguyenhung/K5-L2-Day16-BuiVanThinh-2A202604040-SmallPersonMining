# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A03-A04
# @created: 2026-11-30
# @expires: never
"""Protocol V2 package: dataset contract, quality gate, and matching engine."""

from src.protocol.dataset_contract import (
    CheckResult,
    DatasetRecord,
    QualityGateConfig,
    QualityGateResult,
    compute_dhash_hex,
    compute_phash_hex,
    compute_sha256_file,
    hamming_distance_hex,
    load_manifest,
    run_data_quality_gate,
)
from src.protocol.matching import (
    HEIGHT_BINS,
    ImageMatchingEvaluation,
    MatchPair,
    MatchResult,
    classify_height_bin,
    compute_iou_xywh,
    compute_iou_xyxy,
    evaluate_image_matching,
    is_valid_bbox_xywh,
    match_greedy_conf,
    match_hungarian,
)

__all__ = [
    "CheckResult",
    "DatasetRecord",
    "HEIGHT_BINS",
    "ImageMatchingEvaluation",
    "MatchPair",
    "MatchResult",
    "QualityGateConfig",
    "QualityGateResult",
    "classify_height_bin",
    "compute_dhash_hex",
    "compute_iou_xywh",
    "compute_iou_xyxy",
    "compute_phash_hex",
    "compute_sha256_file",
    "evaluate_image_matching",
    "hamming_distance_hex",
    "is_valid_bbox_xywh",
    "load_manifest",
    "match_greedy_conf",
    "match_hungarian",
    "run_data_quality_gate",
]

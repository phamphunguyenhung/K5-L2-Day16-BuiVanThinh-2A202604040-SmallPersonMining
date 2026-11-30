# @status: ACTIVE_SSOT
# @ttl: permanent
# @owner: A05-A06
# @created: 2026-11-30
# @expires: never
"""Mining scores (S01-S07) and Method Tournament (M00-M07) for Protocol V2."""

from src.methods.tournament import (
    ADAPTIVE_TILE_CHOICES,
    SAHI_CONFIG_NAMES,
    compute_mining_scores,
    compute_pareto_frontier,
    run_dev_tournament,
    select_adaptive_tile,
)

__all__ = [
    "ADAPTIVE_TILE_CHOICES",
    "SAHI_CONFIG_NAMES",
    "compute_mining_scores",
    "compute_pareto_frontier",
    "run_dev_tournament",
    "select_adaptive_tile",
]

"""Kết hợp nhiều bảng xếp hạng truy hồi.

Mặc định dùng Reciprocal Rank Fusion (RRF):

    RRF(d) = Σ_i w_i / (k + rank_i(d)),  k = 60

RRF không cần chuẩn hoá điểm giữa BM25 và cosine — phù hợp khi hai bộ truy hồi
có thang điểm khác nhau. Ngoài ra hỗ trợ weighted fusion sau khi min-max
chuẩn hoá để thử nghiệm.
"""

from __future__ import annotations

from collections import defaultdict


def reciprocal_rank_fusion(
    rankings: dict[str, list[tuple[int, float]]],
    *,
    k: int = 60,
    weights: dict[str, float] | None = None,
) -> list[tuple[int, float]]:
    """``rankings``: {tên_bộ_truy_hồi: [(doc_idx, score), ...]} đã sắp giảm dần."""
    weights = weights or {}
    fused: dict[int, float] = defaultdict(float)
    best: dict[int, float] = {}
    for name, ranked in rankings.items():
        w = weights.get(name, 1.0)
        for rank, (doc_id, score) in enumerate(ranked, start=1):
            fused[doc_id] += w / (k + rank)
            best[doc_id] = max(best.get(doc_id, float("-inf")), score)
    # Sắp theo RRF, tie-break bằng điểm gốc lớn nhất.
    return sorted(fused.items(), key=lambda kv: (-kv[1], -best[kv[0]]))


def weighted_fusion(
    rankings: dict[str, list[tuple[int, float]]],
    *,
    weights: dict[str, float] | None = None,
) -> list[tuple[int, float]]:
    """Cộng điểm sau min-max normalization (nhạy với phân phối điểm)."""
    weights = weights or {}
    fused: dict[int, float] = defaultdict(float)
    for name, ranked in rankings.items():
        if not ranked:
            continue
        w = weights.get(name, 1.0)
        scores = [s for _, s in ranked]
        lo, hi = min(scores), max(scores)
        span = (hi - lo) or 1.0
        for doc_id, score in ranked:
            fused[doc_id] += w * (score - lo) / span
    return sorted(fused.items(), key=lambda kv: -kv[1])


def fuse(
    rankings: dict[str, list[tuple[int, float]]],
    *,
    method: str = "rrf",
    k: int = 60,
    weights: dict[str, float] | None = None,
) -> list[tuple[int, float]]:
    if method == "weighted":
        return weighted_fusion(rankings, weights=weights)
    return reciprocal_rank_fusion(rankings, k=k, weights=weights)

"""Kiểm thử Reciprocal Rank Fusion và weighted fusion."""

import pytest

from legal_rag.index.fusion import fuse, reciprocal_rank_fusion, weighted_fusion


def test_rrf_prefers_document_present_in_both_rankings():
    rankings = {
        "bm25": [(0, 10.0), (1, 8.0)],
        "dense": [(1, 0.9), (2, 0.8)],
    }
    fused = reciprocal_rank_fusion(rankings, k=60)
    assert fused[0][0] == 1
    assert [doc for doc, _ in fused] == [1, 0, 2]


def test_rrf_weights_can_favour_one_retriever():
    rankings = {
        "bm25": [(0, 10.0), (1, 8.0)],
        "dense": [(2, 0.9), (3, 0.8)],
    }
    fused = dict(reciprocal_rank_fusion(rankings, k=60, weights={"dense": 10.0}))
    assert fused[2] > fused[0]


def test_weighted_fusion_normalises_scores():
    rankings = {
        "a": [(0, 100.0), (1, 0.0)],
        "b": [(1, 1.0), (0, 0.0)],
    }
    fused = weighted_fusion(rankings)
    # Mỗi tài liệu thắng một bảng; trọng số mặc định bằng nhau.
    assert {doc for doc, _ in fused} == {0, 1}
    assert fused[0][1] == pytest.approx(1.0)
    assert fused[1][1] == pytest.approx(1.0)


def test_weighted_fusion_respects_weights():
    rankings = {"a": [(0, 1.0), (1, 0.0)], "b": [(1, 1.0), (0, 0.0)]}
    fused = dict(weighted_fusion(rankings, weights={"a": 3.0}))
    assert fused[0] > fused[1]


def test_fuse_dispatches_by_method():
    rankings = {"a": [(0, 1.0)], "b": [(0, 0.5)]}
    assert fuse(rankings, method="rrf")[0][0] == 0
    assert fuse(rankings, method="weighted")[0][0] == 0
    assert fuse(rankings, method="unknown")[0][0] == 0

"""Kiểm thử heuristic reranker và MMR."""

import numpy as np

from legal_rag.index.query import analyze_query
from legal_rag.index.rerank import heuristic_rerank, mmr
from legal_rag.types import ScoredChunk


def _candidate(chunk, *, dense=0.5, bm25=5.0):
    return ScoredChunk(
        chunk=chunk,
        score=0.0,
        components={"dense": dense, "bm25": bm25},
    )


def test_heuristic_rerank_prefers_matching_qualifier(make_chunk):
    one = make_chunk(
        chunk_id="dn::a1::c0",
        article_title="Công ty trách nhiệm hữu hạn một thành viên",
        text="Công ty trách nhiệm hữu hạn một thành viên do một cá nhân làm chủ sở hữu.",
        raw_text="Công ty trách nhiệm hữu hạn một thành viên do một cá nhân làm chủ sở hữu.",
    )
    two = make_chunk(
        chunk_id="dn::a2::c0",
        article_no="2",
        article_title="Công ty trách nhiệm hữu hạn hai thành viên trở lên",
        text="Công ty trách nhiệm hữu hạn hai thành viên trở lên có từ hai thành viên.",
        raw_text="Công ty trách nhiệm hữu hạn hai thành viên trở lên có từ hai thành viên.",
    )
    analysis = analyze_query("công ty TNHH một thành viên")
    ranked = heuristic_rerank(
        analysis,
        [_candidate(two), _candidate(one)],
        top_k=2,
    )
    assert ranked[0].chunk.chunk_id == one.chunk_id
    assert "coverage" in ranked[0].components
    assert "qualifier" in ranked[0].components


def test_heuristic_rerank_bonus_for_explicit_article_reference(make_chunk):
    target = make_chunk(chunk_id="x::a139::c0", article_no="139")
    other = make_chunk(chunk_id="x::a1::c0", article_no="1")
    analysis = analyze_query("Điều 139 quy định gì?")
    ranked = heuristic_rerank(
        analysis,
        [_candidate(other), _candidate(target)],
        top_k=2,
    )
    assert ranked[0].chunk.article_no == "139"


def test_mmr_selects_diverse_candidates(make_chunk):
    a = make_chunk(chunk_id="a::a1::c0", text="alpha", raw_text="alpha")
    b = make_chunk(chunk_id="b::a2::c0", text="alpha", raw_text="alpha")
    c = make_chunk(chunk_id="c::a3::c0", text="beta", raw_text="beta")
    candidates = [
        ScoredChunk(chunk=a, score=1.0, components={}),
        ScoredChunk(chunk=b, score=0.9, components={}),
        ScoredChunk(chunk=c, score=0.8, components={}),
    ]
    vectors = {
        a.chunk_id: np.array([1.0, 0.0], dtype=np.float32),
        b.chunk_id: np.array([1.0, 0.0], dtype=np.float32),
        c.chunk_id: np.array([0.0, 1.0], dtype=np.float32),
    }
    selected = mmr(candidates, vectors, lambda_=0.5, top_k=2)
    assert [s.chunk.chunk_id for s in selected] == [a.chunk_id, c.chunk_id]

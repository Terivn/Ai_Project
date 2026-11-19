"""Kiểm thử sinh truy vấn tổng hợp (rule-based, offline)."""

import json

from legal_rag.synthetic import (
    build_training_pairs,
    generate_dataset,
    generate_for_chunk,
    load_doc2query,
    write_dataset,
)


def test_generate_for_chunk_uses_title_templates(make_chunk):
    chunk = make_chunk(
        article_no="26",
        article_title="Thời hạn góp vốn",
        raw_text="Chủ sở hữu phải góp vốn trong thời hạn 90 ngày kể từ ngày được cấp Giấy chứng nhận.",
    )
    queries = generate_for_chunk(chunk, per_chunk=10)
    assert "thời hạn góp vốn là bao lâu?" in queries
    assert any("bao nhiêu ngày?" in q for q in queries)
    assert any("được quy định như thế nào?" in q for q in queries)
    assert len(queries) == len(set(queries))


def test_generate_for_chunk_condition_title(make_chunk):
    chunk = make_chunk(
        article_title="Điều kiện hưởng lương hưu",
        raw_text="Người lao động có đủ 20 năm đóng bảo hiểm xã hội thì được hưởng lương hưu.",
    )
    queries = generate_for_chunk(chunk, per_chunk=1)
    assert queries == ["điều kiện hưởng lương hưu là gì?"]


def test_generate_for_chunk_respects_per_chunk_and_short_filter(make_chunk):
    chunk = make_chunk(article_title="Quyền của người sử dụng đất")
    assert len(generate_for_chunk(chunk, per_chunk=2)) <= 2
    # Tiêu đề quá ngắn vẫn có thể sinh câu hỏi dài hơn 12 ký tự.
    short = make_chunk(article_title="Đất")
    assert all(len(q) >= 12 for q in generate_for_chunk(short, per_chunk=5))


def test_generate_dataset_and_write_doc2query(tmp_path, make_chunk):
    chunks_path = tmp_path / "chunks.jsonl"
    rows = [
        make_chunk(
            chunk_id="d::a1::c0",
            article_no="1",
            article_title="Phạm vi điều chỉnh",
            raw_text="Luật này quy định về đất đai.",
        ),
        make_chunk(
            chunk_id="d::a2::c0",
            article_no="2",
            article_title="Thời hạn góp vốn",
            raw_text="Thời hạn góp vốn là 90 ngày.",
        ),
    ]
    with chunks_path.open("w", encoding="utf-8") as fh:
        for chunk in rows:
            fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")

    dataset = generate_dataset(chunks_path, per_chunk=3)
    assert {row["chunk_id"] for row in dataset} == {"d::a1::c0", "d::a2::c0"}

    out = tmp_path / "synthetic" / "queries.jsonl"
    doc2query = tmp_path / "corpus" / "doc2query.jsonl"
    write_dataset(dataset, out, doc2query_path=doc2query)
    assert out.exists() and doc2query.exists()

    mapping = load_doc2query(doc2query)
    assert set(mapping) == {"d::a1::c0", "d::a2::c0"}
    assert all(1 <= len(qs) <= 3 for qs in mapping.values())

    pairs = build_training_pairs(out, chunks_path)
    assert pairs
    assert {"anchor", "positive"} == set(pairs[0])


def test_load_doc2query_missing_file_returns_empty(tmp_path):
    assert load_doc2query(tmp_path / "khong-ton-tai.jsonl") == {}

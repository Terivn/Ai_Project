"""Kiểm thử chọn câu, ghép câu trả lời và điểm tin cậy (chế độ offline)."""

from legal_rag.generate import extractive


def test_select_sentences_prefers_duration_sentence(make_chunk, make_scored):
    target = make_chunk(
        chunk_id="ld::a139::c0",
        doc_id="ld",
        doc_title="Bộ luật Lao động 2019",
        article_no="139",
        article_title="Nghỉ thai sản",
        raw_text=(
            "1. Lao động nữ được nghỉ thai sản trước và sau khi sinh con là 06 tháng; "
            "thời gian nghỉ trước khi sinh không quá 02 tháng.\n"
            "2. Trong thời gian nghỉ thai sản, lao động nữ được hưởng chế độ thai sản "
            "theo quy định của pháp luật về bảo hiểm xã hội."
        ),
    )
    distractor = make_chunk(
        chunk_id="ld::a90::c0",
        doc_id="ld",
        doc_title="Bộ luật Lao động 2019",
        article_no="90",
        article_title="Trả lương",
        raw_text="1. Người sử dụng lao động phải trả lương cho người lao động đúng hạn.",
    )
    question = "Lao động nữ được nghỉ thai sản bao lâu?"
    selected = extractive.select_sentences(
        question,
        [make_scored(target), make_scored(distractor, score=0.5)],
        qtype="duration",
        max_sentences=4,
    )
    assert selected
    assert any("06 tháng" in sent for _, sent, _ in selected)

    text, citations = extractive.compose_answer(selected)
    assert "Điều 139" in text
    assert len(citations) == 1
    assert citations[0].article_no == "139"
    assert citations[0].doc_id == "ld"
    assert "[1]" in text


def test_enumeration_keeps_lead_in_and_list_items(make_chunk, make_scored):
    chunk = make_chunk(
        chunk_id="dd::a10::c0",
        doc_id="dd",
        doc_title="Luật Đất đai 2024",
        article_no="10",
        article_title="Các loại đất",
        raw_text=(
            "1. Đất ở bao gồm:\n"
            "a) Đất xây dựng nhà ở;\n"
            "b) Đất xây dựng công trình phục vụ đời sống;\n"
            "c) Đất vườn, ao gắn liền với nhà ở."
        ),
    )
    selected = extractive.select_sentences(
        "Đất ở gồm những loại đất nào?",
        [make_scored(chunk)],
        qtype="general",
        max_sentences=4,
    )
    sentences = [sent for _, sent, _ in selected]
    assert len(sentences) >= 2
    assert any(s.startswith(("a)", "b)", "c)")) for s in sentences)
    assert extra_idiomatic_lead_in(sentences)


def extra_idiomatic_lead_in(sentences: list[str]) -> bool:
    """Câu dẫn nhập "bao gồm:" phải đứng trước các điểm liệt kê."""
    lead = next((i for i, s in enumerate(sentences) if s.rstrip().endswith(":")), None)
    first_item = next(
        (i for i, s in enumerate(sentences) if s.startswith(("a)", "b)", "c)"))),
        None,
    )
    return lead is None or first_item is None or lead < first_item


def test_compose_answer_limits_to_two_article_groups(make_chunk, make_scored):
    chunks = []
    for i in range(1, 4):
        chunk = make_chunk(
            chunk_id=f"d::a{i}::c0",
            article_no=str(i),
            article_title=f"Điều thử {i}",
            raw_text=f"1. Nội dung liên quan đến thời hạn góp vốn là {i * 10} ngày.",
        )
        chunks.append(make_scored(chunk, score=1.0 - i * 0.01))
    selected = extractive.select_sentences(
        "Thời hạn góp vốn là bao lâu?",
        chunks,
        qtype="duration",
    )
    _, citations = extractive.compose_answer(selected)
    assert 1 <= len(citations) <= 2


def test_confidence_score_rejects_empty_evidence(make_scored):
    assert extractive.confidence_score("Câu hỏi?", [], []) == 0.0
    chunk = make_scored(score=1.0, coverage=0.9, bm25=10.0, phrase=0.6, title=0.5)
    selected = [(chunk, "Thời hạn là 90 ngày.", 0.9)]
    assert extractive.confidence_score("Thời hạn là bao lâu?", [chunk], selected) > 0.5


def test_body_without_heading_removes_article_title_line(make_chunk):
    raw = "Điều 5. Tiêu đề\n1. Nội dung thứ nhất.\n2. Nội dung thứ hai."
    body = extractive._body_without_heading(raw)
    assert body.startswith("1. Nội dung thứ nhất.")
    assert "Điều 5" not in body

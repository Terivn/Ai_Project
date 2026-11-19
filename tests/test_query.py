"""Kiểm thử phân tích câu hỏi: loại câu hỏi, điều khoản, tên văn bản."""

from legal_rag.index.query import analyze_query, detect_question_type


def test_detect_question_type_variants():
    assert detect_question_type("Lao động nữ được nghỉ thai sản bao lâu?") == "duration"
    assert detect_question_type("Độ tuổi kết hôn là bao nhiêu tuổi?") == "age"
    assert detect_question_type("Mức lương tối thiểu là bao nhiêu?") == "amount"
    assert detect_question_type("Thủ tục đăng ký kết hôn gồm những gì?") == "procedure"
    assert detect_question_type("Đất ở là gì?") == "definition"
    assert detect_question_type("Có được chuyển nhượng đất không?") == "yesno"
    assert detect_question_type("Quy định về nghĩa vụ của người sử dụng đất") == "general"


def test_analyze_query_finds_article_and_document_hint():
    analysis = analyze_query(
        "Theo Điều 139 Bộ luật Lao động 2019, lao động nữ được nghỉ thai sản bao lâu?"
    )
    assert analysis.article_ref == "139"
    assert analysis.doc_hint == "bo-luat-lao-dong-2019"
    assert analysis.question_type == "duration"


def test_analyze_query_expands_synonyms_and_keeps_original_query():
    analysis = analyze_query("Sổ đỏ bị mất thì làm thế nào?")
    assert analysis.search_query.startswith(analysis.normalized)
    assert any("giấy chứng nhận quyền sử dụng đất" in e for e in analysis.expansions)


def test_analyze_query_adds_condition_intent():
    analysis = analyze_query("Cần đóng đủ bao nhiêu năm để được hưởng lương hưu?")
    assert any(e.startswith("điều kiện hưởng") for e in analysis.expansions)


def test_analyze_query_can_disable_expansion():
    analysis = analyze_query("Sổ đỏ bị mất", expand=False)
    assert analysis.expansions == []
    assert analysis.search_query == analysis.normalized


def test_detect_document_hint_from_corpus_title():
    class Doc:
        doc_id = "custom-law"
        title = "Luật Thử Nghiệm Đặc Biệt 2025"

    analysis = analyze_query("Theo Luật Thử Nghiệm Đặc Biệt, thời hạn là bao lâu?", [Doc()])
    assert analysis.doc_hint == "custom-law"

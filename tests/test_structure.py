"""Kiểm thử bộ phân tích cấu trúc Chương/Mục/Điều/Khoản."""

from legal_rag.ingest.structure import (
    is_toc_like,
    parse_legal_structure,
    split_clauses,
)

SAMPLE = """Chương I. NHỮNG QUY ĐỊNH CHUNG
Điều 1. Phạm vi điều chỉnh
1. Luật này quy định về đất đai.
2. Luật này áp dụng với tổ chức, cá nhân.
Điều 2. Đối tượng áp dụng
Cơ quan nhà nước, tổ chức kinh tế.
"""


def test_parse_chapters_and_articles():
    doc = parse_legal_structure(SAMPLE)
    assert doc.has_structure
    assert doc.chapters == ["Chương I. NHỮNG QUY ĐỊNH CHUNG"]
    assert [a.number for a in doc.articles] == ["1", "2"]
    assert doc.articles[0].title == "Phạm vi điều chỉnh"
    assert doc.articles[0].chapter.startswith("Chương I")
    assert "quy định về đất đai" in doc.articles[0].text


def test_parse_ignores_cross_references_broken_across_lines():
    text = """Điều 1. Phạm vi điều chỉnh
Nội dung của Điều 1.
Theo quy định tại khoản 7
Điều 124 của Luật này.
Điều 2. Đối tượng áp dụng
Nội dung của Điều 2.
"""
    doc = parse_legal_structure(text)
    assert [a.number for a in doc.articles] == ["1", "2"]


def test_parse_does_not_create_duplicate_articles_from_references():
    text = """Điều 1. Quy định A
Nội dung A.
Điều 2. Quy định B
Nội dung B viện dẫn Điều 1.
"""
    doc = parse_legal_structure(text)
    assert [a.number for a in doc.articles] == ["1", "2"]


def test_is_toc_like_detects_leader_lines():
    toc = "MỤC LỤC\nĐiều 1. Phạm vi ........ 3\nĐiều 2. Đối tượng ...... 5"
    assert is_toc_like(toc)
    assert not is_toc_like("Điều 1. Phạm vi điều chỉnh\nNội dung bình thường.")


def test_split_clauses_returns_each_numbered_clause():
    text = "1. Khoản một.\nNội dung thêm.\n2. Khoản hai.\n3. Khoản ba."
    clauses = split_clauses(text)
    assert [num for num, _ in clauses] == ["1", "2", "3"]
    assert clauses[0][1].startswith("1. Khoản một.")
    assert "Nội dung thêm." in clauses[0][1]


def test_split_clauses_without_numbering_returns_single_part():
    clauses = split_clauses("Chỉ là một đoạn văn không chia khoản.")
    assert clauses == [("", "Chỉ là một đoạn văn không chia khoản.")]

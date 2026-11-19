"""Kiểm thử chuẩn hoá văn bản và tách câu theo cấu trúc khoản/điểm."""

from legal_rag.text.normalize import (
    clean_legal_text,
    collapse_whitespace,
    dehyphenate,
    join_broken_lines,
    normalize_unicode,
    sentence_split,
    strip_page_furniture,
    word_count,
)


def test_normalize_unicode_fixes_fullwidth_and_zero_width():
    text = "Điều\u200b １． Nội dung\u00a0thử"
    out = normalize_unicode(text)
    assert "\u200b" not in out
    assert "1. Nội dung thử" in out


def test_dehyphenate_joins_word_broken_at_line_end():
    assert dehyphenate("quy-\nđịnh") == "quy định"
    assert dehyphenate("quy- định") == "quy- định"


def test_strip_page_furniture_removes_headers_and_page_numbers():
    text = "CÔNG BÁO/Số 12/Ngày 01-01-2024\nNội dung\nTrang 2\n- 3 -\n45"
    out = strip_page_furniture(text)
    assert "CÔNG BÁO" not in out
    assert "Trang 2" not in out
    assert "- 3 -" not in out
    assert out.strip() == "Nội dung"


def test_join_broken_lines_keeps_headings_and_joins_sentences():
    text = (
        "Điều 1. Phạm vi điều chỉnh\n"
        "Luật này quy định chi tiết về quyền sử dụng đất đai và\n"
        "các hoạt động liên quan."
    )
    out = join_broken_lines(text)
    assert "đất đai và các hoạt động" in out
    assert out.splitlines()[0] == "Điều 1. Phạm vi điều chỉnh"


def test_collapse_whitespace_and_word_count():
    assert collapse_whitespace("  a   b \n\n\n c  ") == "a b\n\nc"
    assert word_count("một hai ba") == 3


def test_clean_legal_text_end_to_end():
    text = "Chương I\r\n\r\nĐiều 1.  Nội dung\r\nTrang 1\r\n"
    out = clean_legal_text(text)
    assert "\r" not in out
    assert "Trang 1" not in out
    assert "Điều 1. Nội dung" in out


def test_sentence_split_keeps_clause_markers_attached():
    text = (
        "1. Đất ở là đất để xây dựng nhà ở.\n"
        "a) Đất xây dựng nhà ở;\n"
        "b) Đất xây dựng công trình phục vụ đời sống."
    )
    parts = sentence_split(text)
    assert parts[0] == "1. Đất ở là đất để xây dựng nhà ở."
    assert parts[1] == "a) Đất xây dựng nhà ở;"
    assert parts[2] == "b) Đất xây dựng công trình phục vụ đời sống."


def test_sentence_split_joins_line_breaks_inside_a_clause():
    parts = sentence_split("1. Người lao động được nghỉ\nthai sản 06 tháng.")
    assert parts == ["1. Người lao động được nghỉ thai sản 06 tháng."]


def test_sentence_split_breaks_very_long_sentences():
    long = "1. " + ("Nội dung rất dài; " * 40) + "hết."
    parts = sentence_split(long)
    assert len(parts) > 1
    assert all(len(p) <= 420 for p in parts)

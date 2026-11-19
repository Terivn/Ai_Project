"""Kiểm thử tokenizer tiếng Việt (giữ dấu + bỏ dấu + bigram)."""

from legal_rag.text.tokenizer import (
    content_terms,
    expand_query_terms,
    fold_diacritics,
    has_negation,
    snippet,
    tokenize,
)


def test_fold_diacritics_handles_d_and_tone_marks():
    assert fold_diacritics("Đất đai") == "Dat dai"
    assert fold_diacritics("Bảo hiểm xã hội") == "Bao hiem xa hoi"
    assert fold_diacritics("") == ""


def test_tokenize_adds_diacritic_folded_and_bigram_forms():
    tokens = tokenize("Đất đai", ngrams=2)
    assert "w:đất" in tokens
    assert "f:dat" in tokens
    assert "b:dat_dai" in tokens


def test_tokenize_drops_stopwords_but_keeps_negation():
    tokens = tokenize("không được nghỉ và hưởng", ngrams=1)
    assert "w:không" in tokens
    assert "w:được" in tokens
    assert "w:và" not in tokens


def test_tokenize_can_disable_diacritics_or_folded_forms():
    with_diacritics = tokenize("đất", ngrams=1, add_folded=False)
    assert with_diacritics == ["w:đất"]
    only_folded = tokenize("đất", ngrams=1, with_diacritics=False)
    assert only_folded == ["f:dat"]


def test_content_terms_are_folded_and_ignore_digits_and_stopwords():
    terms = content_terms("Thời hạn góp vốn là 90 ngày của công ty")
    assert "thoi" in terms
    assert "han" in terms
    assert "90" not in terms
    assert "cua" not in terms


def test_has_negation_distinguishes_negated_text():
    assert has_negation("Không được chuyển nhượng")
    assert not has_negation("Được chuyển nhượng")


def test_expand_query_terms_uses_synonyms_and_abbreviations():
    assert "căn cước công dân" in expand_query_terms("CCCD bị mất")
    assert "giấy chứng nhận quyền sử dụng đất" in expand_query_terms("sổ đỏ")
    # Mở rộng giữ thứ tự và không trùng lặp.
    expanded = expand_query_terms("sổ đỏ và sổ hồng")
    assert expanded.count("giấy chứng nhận quyền sử dụng đất") == 1


def test_snippet_truncates_on_word_boundary():
    text = "một hai ba bốn năm sáu bảy tám chín mười"
    out = snippet(text, max_chars=14)
    assert out.endswith("…")
    assert len(out) <= 15

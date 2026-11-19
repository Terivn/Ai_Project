"""Chuyển HTML (dữ liệu văn bản luật tải từ web) thành text có cấu trúc."""

from __future__ import annotations

import re
from html import unescape
from html.parser import HTMLParser

_BLOCK_TAGS = {
    "p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6",
    "table", "section", "article", "blockquote", "pre",
}
_CELL_TAGS = {"td", "th"}
_SKIP_TAGS = {"script", "style", "head"}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip_depth = 0
        self._in_cell = False

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")
        if tag in _CELL_TAGS:
            self._in_cell = True
            self.parts.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
            return
        if tag in _CELL_TAGS:
            self._in_cell = False
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        self.parts.append(data)

    def text(self) -> str:
        raw = "".join(self.parts)
        raw = unescape(raw)
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        raw = re.sub(r"\|\s*\n", "\n", raw)
        return raw.strip()


def html_to_text(html: str) -> str:
    if not html:
        return ""
    if "<" not in html:
        return html
    parser = _TextExtractor()
    try:
        parser.feed(html)
        return parser.text()
    except Exception:  # HTML hỏng vẫn cố lấy phần đọc được
        stripped = re.sub(r"<[^>]+>", "\n", html)
        return unescape(re.sub(r"\n{3,}", "\n\n", stripped)).strip()


def looks_like_html(text: str) -> bool:
    return bool(re.search(r"<\s*(p|div|table|span|br)\b", text[:5000], re.IGNORECASE))

"""Lệnh eval chuẩn: tham số nào được coi là "khác chuẩn" (#1, review #33 R-04/R-04a).

``data/eval/results.json|md`` là nguồn số chính thức. Một lần chạy chỉ được ghi
vào đó khi cấu hình **hiệu lực** trùng lệnh chuẩn. CLI kiểm tra tham số dòng
lệnh (``--questions``, ``--llm``, ``--k``, ``--embedder``, ``--reranker``); module
này kiểm tra phần còn lại mà ``Settings`` nhận từ biến môi trường ``LEGAL_RAG_*``:
biến nào đổi một tham số quyết định kết quả khỏi mặc định của ``Settings`` thì
lần chạy là khác chuẩn.
"""

from __future__ import annotations

import os
from dataclasses import fields
from pathlib import Path
from typing import Any

from ..config import Settings

# Tham số quyết định kết quả truy hồi/trả lời, hoặc chỉ mục được đo.
PROTECTED_FIELDS: tuple[str, ...] = (
    "index_dir",
    "corpus_dir",
    "embedder",
    "st_model",
    "hashing_dim",
    "top_k_bm25",
    "top_k_dense",
    "top_k_fused",
    "top_k_final",
    "rrf_k",
    "fusion",
    "reranker",
    "cross_encoder_model",
    "mmr_lambda",
    "expand_parent",
    "article_ranking",
    "allow_soft_filter",
    "max_context_chars",
    "max_context_tokens",
    "query_expansion",
    "min_confidence",
    "answer_max_sentences",
    "doc2query",
    "doc2query_path",
)


def _same(value: Any, default: Any) -> bool:
    if isinstance(default, Path):
        return Path(value).expanduser().resolve() == default.resolve()
    return value == default


def env_deviations(settings: Settings, environ: dict[str, str] | None = None) -> list[str]:
    """Biến ``LEGAL_RAG_*`` đang làm tham số được bảo vệ khác mặc định của ``Settings``.

    So **giá trị hiệu lực** trong ``settings`` với mặc định khai báo của dataclass,
    chỉ với các tham số có biến môi trường tương ứng đang được đặt. Biến đặt đúng
    bằng giá trị mặc định không bị tính là khác chuẩn.
    """
    env = os.environ if environ is None else environ
    defaults = {f.name: f.default for f in fields(Settings)}
    out: list[str] = []
    for name in PROTECTED_FIELDS:
        var = f"LEGAL_RAG_{name.upper()}"
        if var not in env:
            continue
        if not _same(getattr(settings, name), defaults[name]):
            out.append(f"{var}={env[var]}")
    return out

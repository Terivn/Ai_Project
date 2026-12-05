"""Tokenizer-only utilities used by the ingestion chunker.

The embedder model itself is deliberately not loaded here: chunk boundaries only
need the model's tokenizer and its effective sequence limit.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class TokenizerUnavailableError(RuntimeError):
    """The configured SentenceTransformer tokenizer cannot be used locally."""


@dataclass(frozen=True)
class SentenceTransformerTokenCounter:
    """Count and split text with the exact cached ``tokenizer.json`` pipeline."""

    tokenizer: object
    model_id: str
    runtime_limit: int

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=True).ids)

    def content_offsets(self, text: str) -> list[tuple[int, int]]:
        """Return source offsets for content tokens without decode/re-encoding text."""
        encoding = self.tokenizer.encode(text, add_special_tokens=False)
        return [(start, end) for start, end in encoding.offsets if end > start]


def _cache_root() -> Path:
    return Path(
        os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub")
    )


def _snapshot_dir(model_id: str, revision: str | None = None) -> Path:
    snapshots = _cache_root() / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if not snapshots.is_dir():
        raise TokenizerUnavailableError(
            f"Không có tokenizer cache cho {model_id}. Cần tokenizer.json và "
            "sentence_bert_config.json; không được fallback sang hashing."
        )
    candidates = [snapshots / revision] if revision else sorted(p for p in snapshots.iterdir() if p.is_dir())
    complete = [
        path for path in candidates
        if path.is_dir()
        and (path / "tokenizer.json").is_file()
        and (path / "sentence_bert_config.json").is_file()
    ]
    if len(complete) != 1:
        selector = f"revision {revision}" if revision else "một snapshot hoàn chỉnh"
        raise TokenizerUnavailableError(
            f"Không xác định được {selector} cho {model_id}; tìm thấy {len(complete)} snapshot hợp lệ."
        )
    return complete[0]


def load_sentence_transformer_token_counter(
    model_id: str, *, revision: str | None = None
) -> SentenceTransformerTokenCounter:
    """Load only tokenizer/config from the local HF cache; never load model weights."""
    try:
        from tokenizers import Tokenizer
    except ImportError as error:  # pragma: no cover - dependency availability
        raise TokenizerUnavailableError("Thiếu dependency tokenizers") from error
    import json

    snapshot = _snapshot_dir(model_id, revision)
    try:
        config = json.loads((snapshot / "sentence_bert_config.json").read_text(encoding="utf-8"))
        limit = config["max_seq_length"]
        if not isinstance(limit, int) or limit <= 0:
            raise ValueError("max_seq_length không hợp lệ")
        tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
        tokenizer.no_truncation()
        tokenizer.no_padding()
    except Exception as error:
        raise TokenizerUnavailableError(f"Tokenizer/config không hợp lệ cho {model_id}: {error}") from error
    return SentenceTransformerTokenCounter(tokenizer, model_id, limit)

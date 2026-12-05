"""Cấu hình hệ thống Legal-RAG.

Mọi tham số có thể ghi đè bằng biến môi trường với tiền tố ``LEGAL_RAG_``
(ví dụ ``LEGAL_RAG_EMBEDDER=st``, ``LEGAL_RAG_LLM_PROVIDER=openai``).
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: Any) -> Any:
    raw = os.getenv(f"LEGAL_RAG_{name.upper()}")
    if raw is None:
        return default
    if isinstance(default, bool):
        return raw.strip().lower() in {"1", "true", "yes", "y", "on"}
    if isinstance(default, int):
        return int(raw)
    if isinstance(default, float):
        return float(raw)
    if isinstance(default, Path):
        return Path(raw).expanduser()
    return raw


@dataclass
class Settings:
    """Toàn bộ tham số của pipeline (ingest → index → retrieve → generate)."""

    # ---- Đường dẫn ----
    root_dir: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    corpus_dir: Path = PROJECT_ROOT / "data" / "corpus"
    index_dir: Path = PROJECT_ROOT / "data" / "index"
    eval_dir: Path = PROJECT_ROOT / "data" / "eval"

    # ---- Embedding ----
    # auto có thể fallback khi serving; ingest/build candidate MiniLM là strict.
    embedder: str = "auto"
    st_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embed_batch_size: int = 32
    embed_device: str = "cpu"
    hashing_dim: int = 512
    openai_embedding_model: str = "text-embedding-3-small"

    # ---- Chunking ----
    chunk_max_chars: int = 900
    chunk_min_chars: int = 80
    chunk_overlap_clauses: int = 1
    chunk_token_budget: int = 120
    chunk_overlap_tokens: int = 16
    chunk_tokenizer_revision: str = ""
    context_header: bool = True

    # ---- Truy hồi ----
    top_k_bm25: int = 60
    top_k_dense: int = 100
    top_k_fused: int = 60
    top_k_final: int = 6
    rrf_k: int = 60
    fusion: str = "rrf"  # rrf | weighted
    reranker: str = "heuristic"  # none | heuristic | late | cross
    cross_encoder_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    mmr_lambda: float = 0.0
    # Hai cờ độc lập (#12/#13): article_ranking xếp hạng lại theo Điều,
    # expand_parent mở rộng evidence lên toàn Điều khi trả lời. Cấu hình demo
    # đã chọn (ablation #13) bật cả hai.
    expand_parent: bool = True
    article_ranking: bool = True
    allow_soft_filter: bool = True
    max_context_chars: int = 9000
    max_context_tokens: int = 0
    query_expansion: bool = True

    # ---- Sinh câu trả lời ----
    llm_provider: str = "extractive"  # extractive | openai | ollama
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_temperature: float = 0.1
    llm_max_tokens: int = 700
    # #4 (W1-C4): timeout mỗi request + ngân sách tổng (gồm retry/backoff).
    llm_timeout: int = 20
    llm_total_budget: float = 25.0
    llm_max_retries: int = 1
    llm_retry_backoff: float = 0.5
    llm_fail_fast: bool = True
    min_confidence: float = 0.60
    answer_max_sentences: int = 4

    # ---- API ----
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    cache_max_size: int = 100
    rate_limit_per_minute: int = 60

    # ---- Tuỳ chọn thực nghiệm ----
    doc2query: bool = False
    doc2query_path: Path = PROJECT_ROOT / "data" / "corpus" / "doc2query.jsonl"
    log_level: str = "INFO"

    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for f in fields(self):
            if f.name == "extra":
                continue
            default = getattr(self, f.name)
            value = _env(f.name, default)
            if isinstance(default, Path) and not isinstance(value, Path):
                value = Path(value)
            object.__setattr__(self, f.name, value)

        # Miền giá trị của cache/rate limit phải rõ ràng ngay khi tạo settings:
        # không để lỗi chỉ xuất hiện sau khi đã truy hồi/LLM ở request đầu.
        if self.cache_max_size < 0:
            raise ValueError(
                "cache_max_size phải >= 0 (0 = tắt cache), "
                f"nhận {self.cache_max_size}"
            )
        if self.rate_limit_per_minute < 1:
            raise ValueError(
                "rate_limit_per_minute phải >= 1, "
                f"nhận {self.rate_limit_per_minute}"
            )

    def resolve_paths(self) -> "Settings":
        """Chuyển các đường dẫn tương đối thành tuyệt đối (theo root_dir)."""
        for name in (
            "root_dir",
            "data_dir",
            "raw_dir",
            "corpus_dir",
            "index_dir",
            "eval_dir",
            "doc2query_path",
        ):
            p = Path(getattr(self, name))
            if not p.is_absolute():
                p = (self.root_dir / p).resolve()
            object.__setattr__(self, name, p)
        return self

    def ensure_dirs(self) -> None:
        for name in ("data_dir", "corpus_dir", "index_dir", "eval_dir"):
            Path(getattr(self, name)).mkdir(parents=True, exist_ok=True)

    @property
    def chunks_path(self) -> Path:
        return self.corpus_dir / "chunks.jsonl"

    @property
    def documents_path(self) -> Path:
        return self.corpus_dir / "documents.jsonl"

    @property
    def parents_path(self) -> Path:
        return self.index_dir / "parents.jsonl"

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        for k, v in list(out.items()):
            if isinstance(v, Path):
                out[k] = str(v)
        return out

    @classmethod
    def load(cls, path: str | Path | None = None, **overrides: Any) -> "Settings":
        """Nạp cấu hình từ JSON (tuỳ chọn) và ghi đè bằng kwargs."""
        import json

        data: dict[str, Any] = {}
        if path and Path(path).exists():
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        data = {k: v for k, v in data.items() if k in known}
        data.update({k: v for k, v in overrides.items() if k in known})
        return cls(**data).resolve_paths()


def default_settings(**overrides: Any) -> Settings:
    return Settings(**overrides).resolve_paths()

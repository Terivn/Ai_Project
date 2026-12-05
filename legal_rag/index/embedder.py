"""Các bộ embedding có thể hoán đổi.

Thiết kế pluggable để hệ thống chạy được trong nhiều môi trường:

* ``st``       — sentence-transformers (đa ngữ, khuyến nghị);
* ``hashing``  — fallback thuần numpy, không cần mô hình/tải mạng;
* ``openai``   — embedding API tương thích OpenAI (gồm cả self-hosted).

Index lưu ``signature`` của embedder; nếu signature khác khi nạp, hệ thống
cảnh báo thay vì trả kết quả sai thầm lặng.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import zlib
from typing import Protocol, Sequence

import numpy as np

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

_E5_PREFIX = {
    "query": "query: ",
    "passage": "passage: ",
}


class Embedder(Protocol):
    name: str
    dim: int

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray: ...
    def encode_queries(self, texts: Sequence[str]) -> np.ndarray: ...


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype(np.float32, copy=False)


class HashingEmbedder:
    """Embedding hashing của word unigram + bigram + char n-gram.

    Không có khả năng ngữ nghĩa như neural embedding nhưng là baseline lexical
    mạnh, deterministic và không cần tải mô hình — hữu ích cho CI/offline.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    @property
    def signature(self) -> str:
        return self.name

    def _features(self, text: str) -> list[str]:
        words = _TOKEN_RE.findall(text.lower())
        feats: list[str] = []
        for w in words:
            feats.append("w:" + w)
            padded = f"_{w}_"
            for n in (3, 4, 5):
                for i in range(0, max(0, len(padded) - n + 1)):
                    feats.append("c:" + padded[i : i + n])
        for a, b in zip(words, words[1:]):
            feats.append("b:" + a + "_" + b)
        return feats

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        counts: dict[str, int] = {}
        for f in self._features(text):
            counts[f] = counts.get(f, 0) + 1
        for f, tf in counts.items():
            h = zlib.crc32(f.encode("utf-8"))
            idx = h % self.dim
            sign = 1.0 if (h >> 16) & 1 else -1.0
            vec[idx] += sign * (1.0 + np.log(tf))
        return vec

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _l2_normalize(np.vstack([self._encode_one(t) for t in texts]))

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self.encode_documents(texts)


class SentenceTransformerEmbedder:
    """Bọc sentence-transformers, tự thêm tiền tố cho họ mô hình E5/BGE."""

    def __init__(
        self,
        model_name: str,
        *,
        device: str = "cpu",
        batch_size: int = 32,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device=device)
        # sentence-transformers ≥ 3 đổi tên; giữ fallback cho bản cũ.
        get_dim = getattr(self._model, "get_embedding_dimension", None)
        if get_dim is None:  # pragma: no cover - bản sentence-transformers cũ
            get_dim = self._model.get_sentence_embedding_dimension
        self.dim = int(get_dim())
        self.name = f"st-{model_name}"
        self.batch_size = batch_size
        self._is_e5 = "e5" in model_name.lower()
        self._is_bge = "bge" in model_name.lower() and "m3" not in model_name.lower()

    @property
    def signature(self) -> str:
        return self.name

    @property
    def runtime_limit(self) -> int:
        """Effective sequence limit of the loaded SentenceTransformer."""
        return int(self._model.max_seq_length)

    @property
    def document_prefix(self) -> str:
        return self._prefix("passage")

    def _prefix(self, kind: str) -> str:
        if self._is_e5:
            return _E5_PREFIX["query" if kind == "query" else "passage"]
        if self._is_bge and kind == "query":
            return "Represent this sentence for searching relevant passages: "
        return ""

    def _encode(self, texts: Sequence[str], kind: str) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        prefixed = [self._prefix(kind) + t for t in texts]
        emb = self._model.encode(
            prefixed,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(emb, dtype=np.float32)

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, "passage")

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts, "query")


class OpenAIEmbedder:
    """Embedding qua endpoint ``/embeddings`` tương thích OpenAI."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        batch_size: int = 64,
    ) -> None:
        import requests

        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.batch_size = batch_size
        self.name = f"openai-{model}"
        self.dim = int(os.getenv("LEGAL_RAG_EMBED_DIM", "1536"))
        self._requests = requests

    @property
    def signature(self) -> str:
        return self.name

    def _encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        rows: list[list[float]] = []
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        for i in range(0, len(texts), self.batch_size):
            batch = list(texts[i : i + self.batch_size])
            resp = self._requests.post(
                f"{self.base_url}/embeddings",
                headers=headers,
                json={"model": self.model, "input": batch},
                timeout=120,
            )
            resp.raise_for_status()
            data = sorted(resp.json()["data"], key=lambda x: x["index"])
            rows.extend(item["embedding"] for item in data)
        mat = np.asarray(rows, dtype=np.float32)
        self.dim = mat.shape[1]
        return _l2_normalize(mat)

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts)

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode(texts)


def get_embedder(settings, kind: str | None = None) -> Embedder:
    """Khởi tạo embedder theo cấu hình, có fallback an toàn."""
    choice = (kind or settings.embedder).lower()
    if choice in {"auto", "st", "sentence-transformers"}:
        try:
            return SentenceTransformerEmbedder(
                settings.st_model,
                device=settings.embed_device,
                batch_size=settings.embed_batch_size,
            )
        except Exception as exc:  # thiếu mô hình / thiếu torch / không có mạng
            if choice != "auto":
                raise
            logger.warning(
                "Không nạp được sentence-transformers (%s); dùng hashing embedding.",
                exc,
            )
    if choice == "openai":
        return OpenAIEmbedder(
            settings.openai_embedding_model,
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key or os.getenv("OPENAI_API_KEY", ""),
        )
    return HashingEmbedder(settings.hashing_dim)


def embedder_signature(embedder: Embedder) -> str:
    return getattr(embedder, "signature", embedder.name)


def content_hash(texts: Sequence[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]

"""Lưu trữ vector dense bằng numpy (brute-force cosine).

Với corpus demo vài nghìn chunk, tìm kiếm tuyến tính rất nhanh và không cần
phụ thuộc FAISS. Với corpus lớn hơn, có thể thay ``search`` bằng FAISS/HNSW
mà giữ nguyên interface.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


@dataclass
class DenseIndex:
    vectors: np.ndarray
    chunk_ids: list[str]
    signature: str = ""
    text_hash: str = ""

    @property
    def dim(self) -> int:
        return int(self.vectors.shape[1]) if self.vectors.ndim == 2 else 0

    @property
    def n(self) -> int:
        return int(self.vectors.shape[0]) if self.vectors.ndim == 2 else 0

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int = 40,
        allowed: np.ndarray | None = None,
    ) -> list[tuple[int, float]]:
        if self.n == 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            raise ValueError(f"Query dim {q.shape[0]} != index dim {self.dim}")
        scores = self.vectors @ q
        if allowed is not None:
            scores = np.where(allowed, scores, -np.inf)
        k = min(top_k, self.n)
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [
            (int(i), float(scores[i]))
            for i in idx
            if np.isfinite(scores[i]) and scores[i] > -1.0
        ]

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.vectors)
        manifest = {
            "n": self.n,
            "dim": self.dim,
            "signature": self.signature,
            "text_hash": self.text_hash,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        (directory / "embeddings_meta.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (directory / "chunk_ids.json").write_text(
            json.dumps(self.chunk_ids, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path) -> "DenseIndex":
        directory = Path(directory)
        vectors = np.load(directory / "embeddings.npy", allow_pickle=False)
        meta = json.loads((directory / "embeddings_meta.json").read_text(encoding="utf-8"))
        ids = json.loads((directory / "chunk_ids.json").read_text(encoding="utf-8"))
        return cls(
            vectors=np.asarray(vectors, dtype=np.float32),
            chunk_ids=list(ids),
            signature=meta.get("signature", ""),
            text_hash=meta.get("text_hash", ""),
        )

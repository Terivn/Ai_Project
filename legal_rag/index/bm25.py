"""Chỉ mục BM25 (Okapi) tự cài đặt — không phụ thuộc rank_bm25.

Công thức (Robertson & Zaragoza, cũng là nội dung Chương 11 của
*Introduction to Information Retrieval*):

    score(q, d) = Σ_{t∈q} idf(t) · tf(t,d)(k1+1)
                  / ( tf(t,d) + k1(1 - b + b·|d|/avgdl) )

    idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

Chỉ mục dùng token đã chuẩn hoá từ ``text.tokenizer`` (unigram giữ dấu, unigram
bỏ dấu, bigram) nên truy vấn không dấu vẫn khớp được văn bản có dấu.
"""

from __future__ import annotations

import json
import math
import pickle
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..text.tokenizer import tokenize


@dataclass
class BM25:
    k1: float = 1.5
    b: float = 0.75
    n_docs: int = 0
    avgdl: float = 0.0
    doc_len: list[int] = field(default_factory=list)
    postings: dict[str, list[tuple[int, int]]] = field(default_factory=dict)
    idf: dict[str, float] = field(default_factory=dict)
    n_tokens: int = 0

    # ---------- build / persist ----------
    @classmethod
    def from_texts(
        cls, texts: list[str], *, k1: float = 1.5, b: float = 0.75
    ) -> "BM25":
        index = cls(k1=k1, b=b)
        index._build(texts)
        return index

    def _build(self, texts: list[str]) -> None:
        self.n_docs = len(texts)
        self.doc_len = []
        self.postings = {}
        df: Counter[str] = Counter()
        total = 0
        for doc_id, text in enumerate(texts):
            toks = tokenize(text)
            self.doc_len.append(len(toks))
            total += len(toks)
            counts = Counter(toks)
            for tok, tf in counts.items():
                self.postings.setdefault(tok, []).append((doc_id, tf))
                df[tok] += 1
        self.avgdl = total / max(1, self.n_docs)
        self.idf = {
            tok: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }
        self.n_tokens = len(self.postings)

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "bm25.pkl").open("wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        (directory / "bm25_meta.json").write_text(
            json.dumps(
                {
                    "n_docs": self.n_docs,
                    "avgdl": round(self.avgdl, 3),
                    "n_tokens": self.n_tokens,
                    "k1": self.k1,
                    "b": self.b,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: str | Path) -> "BM25":
        with (Path(directory) / "bm25.pkl").open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):  # pragma: no cover
            raise TypeError("File BM25 không hợp lệ")
        return obj

    # ---------- query ----------
    def scores(self, query: str) -> np.ndarray:
        """Điểm BM25 cho toàn bộ tài liệu (vector thưa → dense numpy)."""
        scores = np.zeros(self.n_docs, dtype=np.float32)
        if self.n_docs == 0:
            return scores
        toks = tokenize(query)
        q_counts = Counter(toks)
        for tok, qtf in q_counts.items():
            plist = self.postings.get(tok)
            if not plist:
                continue
            idf = self.idf[tok]
            # Hệ số qtf nhẹ, tránh lặp từ làm lệch điểm.
            q_weight = 1.0 + math.log(qtf) if qtf > 1 else 1.0
            for doc_id, tf in plist:
                dl = self.doc_len[doc_id]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / max(1e-6, self.avgdl))
                scores[doc_id] += q_weight * idf * (tf * (self.k1 + 1.0)) / denom
        return scores

    def search(self, query: str, top_k: int = 40, allowed: np.ndarray | None = None) -> list[tuple[int, float]]:
        scores = self.scores(query)
        if not len(scores):
            return []
        if allowed is not None:
            scores = np.where(allowed, scores, -np.inf)
        k = min(top_k, len(scores))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [
            (int(i), float(scores[i]))
            for i in idx
            if np.isfinite(scores[i]) and scores[i] > 0
        ]

"""Reranking và chọn ngữ cảnh.

Ba lựa chọn:

1. ``heuristic`` (mặc định): kết hợp cosine, BM25, độ phủ từ khoá, khớp tiêu
   đề Điều và đặc trưng loại câu hỏi (thời hạn/số tiền/độ tuổi...).
2. ``late``: ColBERT-style MaxSim trên token embedding (tái hiện ý tưởng
   late-interaction của Khattab & Zaharia, được dùng trong nghiên cứu truy hồi
   văn bản pháp luật Việt Nam với synthetic queries).
3. ``cross``: cross-encoder có sẵn (nếu mô hình đã tải).
"""

from __future__ import annotations

import logging
import re
from typing import Callable

import numpy as np

from ..text.tokenizer import basic_tokens, content_terms, fold_diacritics
from ..types import QuestionType, ScoredChunk

logger = logging.getLogger(__name__)

_GENERIC = {
    "quy", "dinh", "phap", "luat", "theo", "nao", "gi", "bao", "nhieu", "ra", "sao",
    "co", "khong", "duoc", "la", "cua", "va", "thi", "khi", "cho", "trong", "tai",
    "tu", "den", "ve", "mot", "cac", "nhung", "nay", "do", "nao", "hoi", "hay",
    "biet", "cho", "toi", "minh", "vay", "a", "nhe", "giup", "can", "phai",
}


def _minmax(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    lo = min(values.values())
    hi = max(values.values())
    span = (hi - lo) or 1.0
    return {k: (v - lo) / span for k, v in values.items()}


def _terms(text: str) -> set[str]:
    return {t for t in content_terms(text) if t not in _GENERIC and len(t) > 1}


_NUMBER_WORDS = "mot|hai|ba|bon|nam|sau|bay|tam|chin|muoi"
_NUMBER_RE = re.compile(rf"\b({_NUMBER_WORDS})\s+([a-z]{{3,}})")


def _qualifier_bonus(query_f: str, title_f: str) -> float:
    """Ưu tiên đúng biến thể được hỏi (``một thành viên`` ≠ ``hai thành viên``).

    Câu hỏi pháp luật thường khác nhau chỉ ở một định ngữ số lượng. Nếu tiêu đề
    Điều chứa đúng định ngữ thì cộng điểm, nếu chứa định ngữ số lượng khác cùng
    danh từ thì trừ điểm. Nhờ vậy truy vấn "công ty TNHH một thành viên" không
    bị kéo sang Điều quy định về công ty TNHH hai thành viên.
    """
    bonus = 0.0
    for match in _NUMBER_RE.finditer(query_f):
        number, noun = match.group(1), match.group(2)
        if noun in _GENERIC:
            continue
        if re.search(rf"\b{number}\s+{re.escape(noun)}", title_f):
            bonus += 1.0
        elif re.search(rf"\b(?:{_NUMBER_WORDS})\s+{re.escape(noun)}", title_f):
            bonus -= 1.0
    return max(-1.0, min(1.0, bonus))


def _type_bonus(qtype: str, text: str) -> float:
    low = text.lower()
    if qtype == "duration":
        has_unit = bool(re.search(r"\d+\s*(ngày|tháng|năm|tuần|giờ)", low))
        has_frame = any(w in low for w in ("thời hạn", "thời gian", "thời hiệu", "bao lâu"))
        return 1.0 if (has_unit and has_frame) else (0.5 if has_unit else 0.0)
    if qtype == "amount":
        has_money = bool(
            re.search(r"\d[\d\.,]*\s*(đồng|triệu|tỷ|%|lần|tháng lương)", low)
        )
        return 1.0 if has_money else (0.4 if re.search(r"\d", low) else 0.0)
    if qtype == "age":
        return 1.0 if re.search(r"\d+\s*tuổi", low) else (0.4 if "tuổi" in low else 0.0)
    if qtype == "procedure":
        return 1.0 if any(w in low for w in ("hồ sơ", "thủ tục", "trình tự")) else 0.0
    if qtype == "yesno":
        return 1.0 if any(w in low for w in ("không được", "được phép", "có trách nhiệm", "phải")) else 0.0
    if qtype == "definition":
        # Câu hỏi định nghĩa xuất hiện ở hầu hết điều khoản ("... là ..."),
        # nên tín hiệu này quá nhiễu để dùng làm điểm cộng.
        return 0.0
    return 0.0


def article_title_signals(analysis, title: str) -> dict[str, float]:
    """Tín hiệu khớp tiêu đề Điều dùng cho xếp hạng ở mức Article.

    ``expansion_cover`` đo độ phủ của các cụm mở rộng truy vấn (ví dụ
    "điều kiện hưởng lương hưu") trong tiêu đề Điều. ``condition_hit`` bật khi
    câu hỏi hỏi *điều kiện* hưởng và tiêu đề Điều nêu đúng cụm điều kiện đó —
    tín hiệu này giúp phân biệt "Đối tượng và điều kiện hưởng lương hưu" với
    "Mức lương hưu hằng tháng".
    """
    title_terms = _terms(title)
    expansions = list(getattr(analysis, "expansions", []) or [])
    expansion_terms = _terms(" ".join(expansions))
    expansion_cover = (
        len(expansion_terms & title_terms) / len(expansion_terms)
        if expansion_terms
        else 0.0
    )
    condition = next((e for e in expansions if e.startswith("điều kiện ")), "")
    condition_hit = (
        1.0
        if condition and fold_diacritics(condition.lower()) in fold_diacritics(title.lower())
        else 0.0
    )
    return {"expansion_cover": expansion_cover, "condition_hit": condition_hit}


def heuristic_rerank(
    analysis,
    candidates: list[ScoredChunk],
    *,
    top_k: int = 6,
    mmr_lambda: float = 0.0,
    vectors: dict[str, np.ndarray] | None = None,
) -> list[ScoredChunk]:
    if not candidates:
        return []
    q_terms = _terms(analysis.raw)
    q_bigram = set()
    raw_terms = [t for t in content_terms(analysis.raw) if t not in _GENERIC]
    for a, b in zip(raw_terms, raw_terms[1:]):
        q_bigram.add(f"{a} {b}")

    # Bigram giữ cả định ngữ số lượng ("một thành viên", "hai thành viên") để
    # so khớp với tiêu đề Điều.
    query_f = fold_diacritics(analysis.raw.lower())
    q_tokens_f = [fold_diacritics(t) for t in basic_tokens(analysis.raw.lower())]
    q_title_bigram = {f"{a} {b}" for a, b in zip(q_tokens_f, q_tokens_f[1:])}

    dense_norm = _minmax({c.chunk.chunk_id: c.components.get("dense", 0.0) for c in candidates})
    bm25_norm = _minmax({c.chunk.chunk_id: c.components.get("bm25", 0.0) for c in candidates})

    for cand in candidates:
        chunk = cand.chunk
        text_f = fold_diacritics(chunk.raw_text or chunk.text).lower()
        c_terms = _terms(chunk.text)
        coverage = len(q_terms & c_terms) / max(1, len(q_terms))
        phrase_hits = sum(1 for bg in q_bigram if bg in text_f)
        phrase = phrase_hits / max(1, len(q_bigram))
        title_overlap = len(q_terms & _terms(chunk.article_title)) / max(1, len(q_terms))
        title_f = fold_diacritics(chunk.article_title.lower())
        title_terms = _terms(chunk.article_title)
        # Độ phủ của tiêu đề Điều bởi câu hỏi: câu hỏi càng "gọi tên" đúng
        # điều luật thì tiêu đề càng được phủ đầy.
        title_cover = len(q_terms & title_terms) / max(1, len(title_terms))
        title_phrase = sum(1 for bg in q_title_bigram if bg in title_f) / max(
            1, len(q_title_bigram)
        )
        qualifier = _qualifier_bonus(query_f, title_f)
        t_bonus = _type_bonus(analysis.question_type, chunk.text)
        dense = dense_norm.get(chunk.chunk_id, 0.0)
        bm = bm25_norm.get(chunk.chunk_id, 0.0)

        score = (
            0.24 * dense
            + 0.22 * bm
            + 0.20 * coverage
            + 0.05 * phrase
            + 0.04 * title_overlap
            + 0.08 * title_phrase
            + 0.09 * title_cover
            + 0.08 * t_bonus
            + 0.10 * qualifier
        )
        # Câu hỏi có tham chiếu Điều cụ thể → ưu tiên đúng Điều.
        if analysis.article_ref and chunk.article_no == analysis.article_ref:
            score += 0.10
        cand.components.update(
            {
                "coverage": round(coverage, 4),
                "phrase": round(phrase, 4),
                "title": round(title_overlap, 4),
                "title_cover": round(title_cover, 4),
                "title_phrase": round(title_phrase, 4),
                "qualifier": round(qualifier, 4),
                "type": round(t_bonus, 4),
            }
        )
        cand.score = float(score)
        cand.source = "rerank"

    ranked = sorted(candidates, key=lambda c: -c.score)
    if mmr_lambda > 0 and vectors:
        ranked = mmr(ranked, vectors, lambda_=mmr_lambda, top_k=top_k)
    return ranked[:top_k]


def mmr(
    candidates: list[ScoredChunk],
    vectors: dict[str, np.ndarray],
    *,
    lambda_: float = 0.7,
    top_k: int = 6,
) -> list[ScoredChunk]:
    """Maximal Marginal Relevance để tránh trùng lặp giữa các chunk."""
    if not candidates:
        return []
    sims = _minmax({c.chunk.chunk_id: c.score for c in candidates})
    for c in candidates:
        c.components["rel_norm"] = sims[c.chunk.chunk_id]
    selected: list[ScoredChunk] = []
    pool = list(candidates)
    while pool and len(selected) < top_k:
        best = None
        best_val = -1e9
        for cand in pool:
            rel = sims.get(cand.chunk.chunk_id, 0.0)
            div = 0.0
            if selected:
                v = vectors.get(cand.chunk.chunk_id)
                if v is not None:
                    div = max(
                        float(np.dot(v, vectors[s.chunk.chunk_id]))
                        for s in selected
                        if s.chunk.chunk_id in vectors
                    )
            val = lambda_ * rel - (1 - lambda_) * div
            if val > best_val:
                best_val = val
                best = cand
        if best is None:
            break
        selected.append(best)
        pool.remove(best)
    return selected


class LateInteractionReranker:
    """MaxSim (ColBERT-style) trên token embedding của một bi-encoder.

    Chỉ dùng cho top-N ứng viên vì chi phí mã hoá token cao hơn nhiều so với
    bi-encoder thường.
    """

    def __init__(self, embedder) -> None:
        self.embedder = embedder
        self._cache: dict[str, np.ndarray] = {}
        model = getattr(embedder, "_model", None)
        if model is None:
            raise ValueError("Late interaction yêu cầu SentenceTransformerEmbedder")
        self._model = model

    def _encode_tokens(self, texts: list[str], kind: str = "passage") -> list[np.ndarray]:
        prefix = self.embedder._prefix(kind)  # noqa: SLF001
        prefixed = [prefix + t for t in texts]
        embs = self._model.encode(
            prefixed,
            output_value="token_embeddings",
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        out = []
        for emb in embs:
            arr = np.asarray(emb, dtype=np.float32)
            arr = arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-6)
            out.append(arr)
        return out

    def score(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        if not candidates:
            return []
        q_tok = self._encode_tokens([query], kind="query")[0]
        need = [c for c in candidates if c.chunk.chunk_id not in self._cache]
        if need:
            docs = self._encode_tokens([c.chunk.text for c in need], kind="passage")
            for cand, emb in zip(need, docs):
                self._cache[cand.chunk.chunk_id] = emb
        for cand in candidates:
            d_tok = self._cache[cand.chunk.chunk_id]
            sim = q_tok @ d_tok.T  # [q_len, d_len]
            cand.score = float(sim.max(axis=1).mean())
            cand.source = "late"
        return sorted(candidates, key=lambda c: -c.score)


class CrossEncoderReranker:
    def __init__(self, model_name: str, device: str = "cpu") -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=device)

    def score(self, query: str, candidates: list[ScoredChunk]) -> list[ScoredChunk]:
        pairs = [(query, c.chunk.text) for c in candidates]
        scores = self.model.predict(pairs, show_progress_bar=False)
        for cand, s in zip(candidates, scores):
            cand.score = float(s)
            cand.source = "cross"
        return sorted(candidates, key=lambda c: -c.score)

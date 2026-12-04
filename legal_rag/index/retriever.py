"""Bộ truy hồi lai (BM25 + dense) với fusion, rerank và mở rộng ngữ cảnh."""

from __future__ import annotations

import json
import hashlib
import logging
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..config import Settings
from ..ingest.pipeline import read_chunks, read_documents, read_parents
from ..ingest.token_counter import load_sentence_transformer_token_counter
from ..text.tokenizer import content_terms, fold_diacritics
from ..types import Chunk, LegalDocument, RetrievalTrace, ScoredChunk
from .bm25 import BM25
from .embedder import Embedder, content_hash, embedder_signature, get_embedder
from .fusion import fuse
from .query import QueryAnalysis, analyze_query
from .rerank import (
    CrossEncoderReranker,
    LateInteractionReranker,
    heuristic_rerank,
    mmr,
)
from .store import DenseIndex

logger = logging.getLogger(__name__)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _build_revision() -> str:
    root = Path(__file__).resolve().parents[2]
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError("Không xác định được git_commit để ghi provenance index.") from exc


@dataclass
class SearchResult:
    chunks: list[ScoredChunk]
    trace: RetrievalTrace
    analysis: QueryAnalysis


class LegalIndex:
    """Chỉ mục tìm kiếm được nạp từ đĩa và dùng chung cho CLI/API/eval."""

    def __init__(
        self,
        *,
        chunks: list[Chunk],
        docs: list[LegalDocument],
        parents: dict[str, Chunk],
        bm25: BM25,
        dense: DenseIndex | None,
        embedder: Embedder,
        settings: Settings,
    ) -> None:
        self.chunks = chunks
        self.docs = docs
        self.parents = parents
        self.bm25 = bm25
        self.dense = dense
        self.embedder = embedder
        self.settings = settings
        self.chunk_by_id = {c.chunk_id: c for c in chunks}
        self.doc_by_id = {d.doc_id: d for d in docs}
        self._pos = {c.chunk_id: i for i, c in enumerate(chunks)}
        self._late: LateInteractionReranker | None = None
        self._cross: CrossEncoderReranker | None = None

    # ------------------------------------------------------------------ load
    @classmethod
    def load(
        cls,
        settings: Settings,
        *,
        embedder: Embedder | None = None,
        require_dense: bool = False,
    ) -> "LegalIndex":
        index_dir = settings.index_dir
        if not (index_dir / "bm25.pkl").exists():
            raise FileNotFoundError(
                f"Chưa có chỉ mục tại {index_dir}. Chạy: python -m legal_rag build-index"
            )
        chunks = read_chunks(index_dir / "chunks.jsonl") if (index_dir / "chunks.jsonl").exists() else read_chunks(settings.chunks_path)
        if not chunks:
            raise RuntimeError("Không có chunk nào trong chỉ mục.")
        docs = read_documents(settings.documents_path)
        parents = read_parents(index_dir / "parents.jsonl")
        bm25 = BM25.load(index_dir)

        dense: DenseIndex | None = None
        if (index_dir / "embeddings.npy").exists():
            dense = DenseIndex.load(index_dir)
            if dense.n != len(chunks):
                raise RuntimeError(
                    "Số vector không khớp số chunk — cần build lại chỉ mục."
                )
        if embedder is None:
            embedder = get_embedder(settings)
        sig = embedder_signature(embedder)
        if dense is not None and dense.signature and dense.signature != sig:
            msg = (
                f"Embedder hiện tại ({sig}) khác lúc build ({dense.signature}). "
                "Dense search sẽ bị tắt; dùng LEGAL_RAG_EMBEDDER đúng hoặc build lại."
            )
            if require_dense:
                raise RuntimeError(msg)
            logger.warning(msg)
            dense = None
        return cls(
            chunks=chunks,
            docs=docs,
            parents=parents,
            bm25=bm25,
            dense=dense,
            embedder=embedder,
            settings=settings,
        )

    # ----------------------------------------------------------------- build
    @classmethod
    def build(
        cls,
        settings: Settings,
        *,
        embedder: Embedder | None = None,
        chunks: list[Chunk] | None = None,
        doc2query: dict[str, list[str]] | None = None,
        progress: bool = True,
    ) -> "LegalIndex":
        settings.ensure_dirs()
        index_dir = settings.index_dir
        index_dir.mkdir(parents=True, exist_ok=True)
        chunks_supplied = chunks is not None
        chunks = chunks if chunks is not None else read_chunks(settings.chunks_path)
        if not chunks:
            raise RuntimeError(
                f"Không có chunk tại {settings.chunks_path}. Chạy ingest trước."
            )
        docs = read_documents(settings.documents_path)
        parents = read_parents(settings.parents_path)
        requested_embedder = settings.embedder.lower()
        requires_sentence_transformer = requested_embedder in {
            "auto", "st", "sentence-transformers"
        }
        token_counter = None
        if requires_sentence_transformer:
            token_counter = load_sentence_transformer_token_counter(
                settings.st_model,
                revision=settings.chunk_tokenizer_revision or None,
            )
            if settings.chunk_token_budget <= 0 or settings.chunk_token_budget > token_counter.runtime_limit:
                raise RuntimeError(
                    "chunk_token_budget phải trong khoảng "
                    f"1..{token_counter.runtime_limit}; nhận {settings.chunk_token_budget}."
                )
        embedder = embedder or get_embedder(settings)
        if requires_sentence_transformer and not embedder_signature(embedder).startswith(
            f"st-{settings.st_model}"
        ):
            raise RuntimeError(
                "Không nạp được SentenceTransformer đã cấu hình; từ chối fallback hashing "
                "cho build MiniLM candidate index."
            )

        index_texts = [c.text for c in chunks]
        applied_queries: dict[str, list[str]] = {}
        if doc2query:
            augmented = []
            for c in chunks:
                extra = (doc2query.get(c.chunk_id) or [])[:3]
                if extra:
                    applied_queries[c.chunk_id] = extra
                augmented.append(c.text + "\n" + "\n".join(extra) if extra else c.text)
            index_texts = augmented

        prefix = ""
        token_counts: list[int] = []
        if requires_sentence_transformer:
            runtime_limit = getattr(embedder, "runtime_limit", None)
            if not isinstance(runtime_limit, int) or runtime_limit <= 0:
                raise RuntimeError("Không xác định được runtime limit của SentenceTransformer đã nạp.")
            if runtime_limit != token_counter.runtime_limit:
                raise RuntimeError(
                    "SentenceTransformer runtime limit không khớp tokenizer cache "
                    f"({runtime_limit}!={token_counter.runtime_limit}); từ chối build."
                )
            prefix = getattr(embedder, "document_prefix", None)
            if not isinstance(prefix, str):
                raise RuntimeError("Không xác định được document prefix của SentenceTransformer đã nạp.")
            for chunk, text in zip(chunks, index_texts):
                final_count = token_counter.count(prefix + text)
                token_counts.append(final_count)
                if final_count > settings.chunk_token_budget or final_count > runtime_limit:
                    raise RuntimeError(
                        f"Chunk {chunk.chunk_id} có final embedding input {final_count} token, "
                        f"vượt budget {settings.chunk_token_budget} hoặc runtime limit {runtime_limit}."
                    )

        if progress:
            print(f"• BM25: lập chỉ mục {len(chunks):,} chunk …")
        bm25 = BM25.from_texts(index_texts)

        if progress:
            print(f"• Dense: mã hoá {len(chunks):,} chunk bằng {embedder.name} …")
        vectors = embedder.encode_documents(index_texts)
        dense = DenseIndex(
            vectors=vectors,
            chunk_ids=[c.chunk_id for c in chunks],
            signature=embedder_signature(embedder),
            text_hash=content_hash([prefix + text for text in index_texts]),
        )

        # Lưu chunk/parent vào thư mục index để chỉ mục tự chứa.
        _write_jsonl(index_dir / "chunks.jsonl", [c.to_dict() for c in chunks])
        _write_jsonl(index_dir / "parents.jsonl", [c.to_dict() for c in parents.values()])
        bm25.save(index_dir)
        dense.save(index_dir)
        if applied_queries:
            (index_dir / "doc2query_applied.json").write_text(
                json.dumps(applied_queries, ensure_ascii=False), encoding="utf-8"
            )
        elif (index_dir / "doc2query_applied.json").exists():
            (index_dir / "doc2query_applied.json").unlink()
        corpus_source = "injected_chunks" if chunks_supplied else "corpus_chunks_file"
        corpus_path = index_dir / "chunks.jsonl" if chunks_supplied else settings.chunks_path
        signature = embedder_signature(embedder)
        config_snapshot = {
            "requested_embedder": settings.embedder,
            "embedder_signature": signature,
            "st_model": settings.st_model if requires_sentence_transformer else "",
            "chunk_tokenizer_revision": settings.chunk_tokenizer_revision if requires_sentence_transformer else "",
            "chunk_token_budget": settings.chunk_token_budget if requires_sentence_transformer else 0,
            "embed_batch_size": settings.embed_batch_size if requires_sentence_transformer else 0,
            "embed_device": settings.embed_device if requires_sentence_transformer else "",
            "hashing_dim": settings.hashing_dim if signature.startswith("hashing-") else 0,
            "openai_embedding_model": settings.openai_embedding_model if signature.startswith("openai-") else "",
            "doc2query": bool(applied_queries),
            "document_prefix": prefix,
            "runtime_token_limit": runtime_limit if requires_sentence_transformer else 0,
        }
        token_stats = (
            {"method": "exact_tokenizer", "min": min(token_counts), "max": max(token_counts),
             "mean": round(sum(token_counts) / len(token_counts), 2)}
            if token_counts else {"method": "not_measured", "min": None, "max": None, "mean": None}
        )
        manifest = {
            "n_chunks": len(chunks),
            "n_docs": len(docs),
            "n_parents": len(parents),
            "embedder": embedder_signature(embedder),
            "doc2query": bool(applied_queries),
            "avgdl": round(bm25.avgdl, 3),
            "vocab": bm25.n_tokens,
            "tokenizer_model": token_counter.model_id if token_counter else "",
            "runtime_token_limit": token_counter.runtime_limit if token_counter else 0,
            "chunk_token_budget": settings.chunk_token_budget if token_counter else 0,
            "document_prefix": prefix,
            "text_hash": dense.text_hash,
            "corpus_sha256": _sha256(corpus_path),
            "corpus_source": corpus_source,
            "config_snapshot": config_snapshot,
            "git_commit": _build_revision(),
            "build_time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "token_stats": token_stats,
            "embedder_signature": signature,
        }
        (index_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return cls(
            chunks=chunks,
            docs=docs,
            parents=parents,
            bm25=bm25,
            dense=dense,
            embedder=embedder,
            settings=settings,
        )

    # ---------------------------------------------------------------- search
    def _allowed_mask(
        self, doc_ids: set[str] | None, doc_type: str | None
    ) -> np.ndarray | None:
        if not doc_ids and not doc_type:
            return None
        mask = np.zeros(len(self.chunks), dtype=bool)
        for i, c in enumerate(self.chunks):
            if doc_ids and c.doc_id not in doc_ids:
                continue
            if doc_type and c.doc_type != doc_type:
                continue
            mask[i] = True
        return mask

    def _dense_vectors_by_id(self, scored: list[ScoredChunk]) -> dict[str, np.ndarray]:
        if self.dense is None:
            return {}
        return {
            c.chunk.chunk_id: self.dense.vectors[self._pos[c.chunk.chunk_id]]
            for c in scored
        }

    def lookup_article(
        self, doc_id: str, article_no: str, limit: int = 4
    ) -> list[ScoredChunk]:
        out: list[ScoredChunk] = []
        for c in self.chunks:
            if c.doc_id == doc_id and c.article_no == article_no:
                out.append(
                    ScoredChunk(
                        chunk=c,
                        score=1.0,
                        source="lookup",
                        components={"lookup": 1.0},
                    )
                )
        out.sort(key=lambda s: s.chunk.order)
        return out[:limit]

    def search(
        self,
        question: str,
        *,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
        doc_type: str | None = None,
        method: str = "hybrid",
        reranker: str | None = None,
        expand_parent: bool | None = None,
        use_query_expansion: bool | None = None,
    ) -> SearchResult:
        t0 = time.perf_counter()
        top_k = top_k or self.settings.top_k_final
        reranker = reranker or self.settings.reranker
        expand_parent = (
            self.settings.expand_parent if expand_parent is None else expand_parent
        )
        use_exp = (
            self.settings.query_expansion if use_query_expansion is None else use_query_expansion
        )
        analysis = analyze_query(question, self.docs, expand=use_exp)

        explicit_docs = set(doc_ids) if doc_ids else None
        if explicit_docs is None and analysis.doc_hint:
            explicit_docs = {analysis.doc_hint}
        allowed = self._allowed_mask(explicit_docs, doc_type)

        trace = RetrievalTrace(
            method=method,
            query_terms=[t for t in content_terms(question)][:20],
            expanded_terms=analysis.expansions,
            filters={"doc_ids": sorted(explicit_docs) if explicit_docs else [], "doc_type": doc_type or ""},
        )

        # --- 1. Tra cứu trực tiếp theo Điều (độ chính xác cao cho câu hỏi có số Điều)
        direct: list[ScoredChunk] = []
        if analysis.article_ref and analysis.doc_hint:
            direct = self.lookup_article(analysis.doc_hint, analysis.article_ref, limit=top_k)
        elif analysis.article_ref:
            cand_docs = []
            for c in self.chunks:
                if c.article_no == analysis.article_ref:
                    cand_docs.append(c)
            if cand_docs:
                q_terms = set(content_terms(question))
                scored = []
                for c in cand_docs:
                    title_terms = set(content_terms(c.article_title))
                    score = len(q_terms & title_terms) / max(1, len(q_terms))
                    scored.append((score, c))
                scored.sort(key=lambda x: -x[0])
                if scored and scored[0][0] > 0:
                    direct = [
                        ScoredChunk(chunk=c, score=1.0, source="lookup", components={"lookup": 1.0})
                        for s, c in scored[:top_k]
                    ]
        if direct:
            trace.direct_hit = f"{direct[0].chunk.doc_id}#Điều {analysis.article_ref}"
            trace.took_ms = (time.perf_counter() - t0) * 1000
            trace.reranked = "lookup"
            return SearchResult(chunks=direct, trace=trace, analysis=analysis)

        rankings: dict[str, list[tuple[int, float]]] = {}
        bm25_scores: dict[str, float] = {}
        dense_scores: dict[str, float] = {}

        if method in {"hybrid", "bm25"}:
            bm_ranked = self.bm25.search(
                analysis.search_query,
                top_k=self.settings.top_k_bm25,
                allowed=allowed,
            )
            rankings["bm25"] = bm_ranked
            bm25_scores = {self.chunks[i].chunk_id: s for i, s in bm_ranked}
            trace.candidates_bm25 = len(bm_ranked)

        if method in {"hybrid", "dense"} and self.dense is not None:
            qvec = self.embedder.encode_queries([question])[0]
            dn_ranked = self.dense.search(qvec, top_k=self.settings.top_k_dense, allowed=allowed)
            rankings["dense"] = dn_ranked
            dense_scores = {self.chunks[i].chunk_id: s for i, s in dn_ranked}
            trace.candidates_dense = len(dn_ranked)

        if not rankings:
            trace.took_ms = (time.perf_counter() - t0) * 1000
            return SearchResult(chunks=[], trace=trace, analysis=analysis)

        if len(rankings) > 1:
            fused = fuse(rankings, method=self.settings.fusion, k=self.settings.rrf_k)
        else:
            fused = next(iter(rankings.values()))

        # Nếu lọc theo văn bản cho kết quả quá ít, thử lại không lọc (soft filter).
        if allowed is not None and len(fused) < 3 and not doc_ids:
            logger.info("Lọc theo văn bản '%s' quá ít kết quả, mở rộng tìm kiếm.", analysis.doc_hint)
            return self.search(
                question,
                top_k=top_k,
                doc_ids=None,
                doc_type=doc_type,
                method=method,
                reranker=reranker,
                expand_parent=expand_parent,
                use_query_expansion=use_query_expansion,
            )

        candidates: list[ScoredChunk] = []
        for doc_idx, fused_score in fused[: self.settings.top_k_fused]:
            chunk = self.chunks[doc_idx]
            candidates.append(
                ScoredChunk(
                    chunk=chunk,
                    score=float(fused_score),
                    source="fused",
                    components={
                        "fused": float(fused_score),
                        "bm25": bm25_scores.get(chunk.chunk_id, 0.0),
                        "dense": dense_scores.get(chunk.chunk_id, 0.0),
                    },
                )
            )

        trace.reranked = reranker
        if reranker == "heuristic":
            vectors = self._dense_vectors_by_id(candidates) if self.settings.mmr_lambda > 0 else None
            ranked = heuristic_rerank(
                analysis,
                candidates,
                top_k=self.settings.top_k_fused,
                mmr_lambda=self.settings.mmr_lambda,
                vectors=vectors,
            )
        elif reranker == "late" and self.embedder.__class__.__name__ == "SentenceTransformerEmbedder":
            try:
                if self._late is None:
                    self._late = LateInteractionReranker(self.embedder)
                ranked = self._late.score(question, candidates)
            except Exception as exc:  # pragma: no cover - phụ thuộc mô hình
                logger.warning("Late interaction lỗi (%s); fallback heuristic.", exc)
                ranked = heuristic_rerank(analysis, candidates, top_k=self.settings.top_k_fused)
                trace.reranked = "heuristic-fallback"
        elif reranker == "cross":
            try:
                if self._cross is None:
                    self._cross = CrossEncoderReranker(
                        self.settings.cross_encoder_model,
                        device=self.settings.embed_device,
                    )
                ranked = self._cross.score(question, candidates)
            except Exception as exc:
                logger.warning("Cross-encoder lỗi (%s); fallback heuristic.", exc)
                ranked = heuristic_rerank(analysis, candidates, top_k=self.settings.top_k_fused)
                trace.reranked = "heuristic-fallback"
        else:
            ranked = sorted(candidates, key=lambda c: -c.score)[: self.settings.top_k_fused]

        # MMR trên top sau rerank (chỉ khi bật).
        if self.settings.mmr_lambda > 0 and reranker != "heuristic":
            vecs = self._dense_vectors_by_id(ranked)
            ranked = mmr(ranked, vecs, lambda_=self.settings.mmr_lambda, top_k=self.settings.top_k_fused)

        # --- Mở rộng lên toàn bộ Điều (small-to-big), khử trùng theo Điều.
        if expand_parent:
            seen: set[str] = set()
            expanded: list[ScoredChunk] = []
            for cand in ranked:
                key = cand.chunk.parent_id or cand.chunk.chunk_id
                if key in seen:
                    continue
                seen.add(key)
                parent = self.parents.get(key)
                if parent is None:
                    expanded.append(cand)
                else:
                    expanded.append(
                        ScoredChunk(
                            chunk=parent,
                            score=cand.score,
                            source=cand.source,
                            components={**cand.components, "expanded": 1.0},
                        )
                    )
            ranked = expanded

        final = ranked[:top_k]
        trace.took_ms = (time.perf_counter() - t0) * 1000
        return SearchResult(chunks=final, trace=trace, analysis=analysis)

    # ----------------------------------------------------------------- stats
    def stats(self) -> dict:
        doc_stats = []
        for doc in self.docs:
            n = sum(1 for c in self.chunks if c.doc_id == doc.doc_id)
            doc_stats.append(
                {
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "doc_number": doc.doc_number,
                    "doc_type": doc.doc_type,
                    "chunks": n,
                }
            )
        return {
            "documents": len(self.docs),
            "chunks": len(self.chunks),
            "parents": len(self.parents),
            "bm25_vocab": self.bm25.n_tokens,
            "avgdl": round(self.bm25.avgdl, 2),
            "embedder": embedder_signature(self.embedder),
            "dense": self.dense is not None,
            "dim": self.dense.dim if self.dense else 0,
            "docs": doc_stats,
        }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

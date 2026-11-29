"""Dịch vụ HTTP cho Legal-RAG.

Chạy::

    python -m legal_rag serve --port 8000

Các endpoint:

* ``GET  /``           — giao diện hỏi đáp (tiếng Việt, không cần build frontend);
* ``GET  /health``     — trạng thái dịch vụ/chỉ mục;
* ``GET  /stats``      — thống kê corpus và chỉ mục;
* ``GET  /documents``  — danh sách văn bản trong corpus;
* ``GET  /examples``   — vài câu hỏi mẫu cho giao diện;
* ``POST /ask``        — hỏi đáp kèm trích dẫn;
* ``GET|POST /search`` — tìm kiếm đoạn văn liên quan.

Chỉ mục được nạp **lười** ở request đầu tiên để ``import`` module không tốn
15–20 giây khởi động mô hình embedding.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from .. import __version__
from ..config import Settings, default_settings

logger = logging.getLogger(__name__)

_HTML_PATH = Path(__file__).with_name("index.html")


# --------------------------------------------------------------- request models
class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    doc_ids: list[str] | None = None
    method: str = Field(default="hybrid", pattern="^(hybrid|bm25|dense)$")
    reranker: str | None = Field(default=None, pattern="^(none|heuristic|late|cross)$")


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=6, ge=1, le=50)
    doc_ids: list[str] | None = None
    method: str = Field(default="hybrid", pattern="^(hybrid|bm25|dense)$")


class _State:
    """Trạng thái dùng chung: chỉ mục + answerer được nạp một lần."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        # RLock để một luồng có thể tái nhập khóa (ví dụ ``answerer`` cần
        # ``index``). Dù vậy, ``answerer`` vẫn nạp index *trước* khi giữ khóa
        # để không block các request khác trong lúc tải model/embedding.
        self._lock = threading.RLock()
        self._index = None
        self._answerer = None

    def ensure_index(self):
        """Nạp chỉ mục một lần, an toàn khi nhiều request đồng thời."""
        if self._index is None:
            with self._lock:
                if self._index is None:
                    from ..index import LegalIndex

                    try:
                        self._index = LegalIndex.load(self.settings)
                    except Exception as exc:
                        logger.warning("Không nạp được chỉ mục: %s", exc)
                        raise
        return self._index

    @property
    def index(self):
        return self.ensure_index()

    @property
    def answerer(self):
        if self._answerer is None:
            # Nạp index ngoài khóa answerer: tránh giữ khóa rồi gọi property
            # ``index`` (nguyên nhân deadlock request ``/ask`` đầu tiên).
            index = self.ensure_index()
            with self._lock:
                if self._answerer is None:
                    from ..generate.answerer import RAGAnswerer

                    self._answerer = RAGAnswerer(self.settings, index=index)
        return self._answerer


def _index_ready(settings: Settings) -> bool:
    return (settings.index_dir / "bm25.pkl").exists()


# ------------------------------------------------------------------- app factory
def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or default_settings()
    state = _State(settings)

    app = FastAPI(
        title="Legal-RAG API",
        version=__version__,
        description=(
            "Hỏi đáp văn bản pháp luật Việt Nam bằng RAG: truy hồi lai "
            "(BM25 + dense), trích dẫn theo Điều, chạy offline không cần API key."
        ),
    )
    app.state.legal = state

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home() -> HTMLResponse:
        if _HTML_PATH.exists():
            return HTMLResponse(_HTML_PATH.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>Legal-RAG</h1><p>Thiếu giao diện index.html.</p>")

    @app.get("/health")
    def health() -> dict:
        ready = _index_ready(settings)
        info = {
            "status": "ok" if ready else "index-missing",
            "version": __version__,
            "index_ready": ready,
            "llm_provider": settings.llm_provider,
            "embedder": settings.embedder,
            "mode": settings.llm_provider,
        }
        if ready:
            try:
                info.update(
                    {
                        "documents": state.index.stats()["documents"],
                        "chunks": state.index.stats()["chunks"],
                    }
                )
            except Exception as exc:  # pragma: no cover - lỗi đĩa/mô hình
                info["status"] = "degraded"
                info["error"] = str(exc)
        return info

    @app.get("/stats")
    def stats() -> dict:
        try:
            return state.index.stats()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/documents")
    def documents() -> list[dict]:
        try:
            index = state.index
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        out = []
        for doc in index.docs:
            n_chunks = sum(1 for c in index.chunks if c.doc_id == doc.doc_id)
            articles = {c.article_no for c in index.chunks if c.doc_id == doc.doc_id and c.article_no}
            out.append(
                {
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "doc_number": doc.doc_number,
                    "doc_type": doc.doc_type,
                    "chunks": n_chunks,
                    "articles": len(articles),
                    "source_url": doc.source_url,
                }
            )
        return out

    @app.get("/examples")
    def examples(limit: int = Query(default=6, ge=1, le=20)) -> list[str]:
        path = settings.eval_dir / "demo_questions.jsonl"
        if not path.exists():
            path = settings.eval_dir / "questions.jsonl"
        if not path.exists():
            return []
        out: list[str] = []
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("answerable", True):
                    out.append(row["question"])
                if len(out) >= limit:
                    break
        return out

    @app.post("/ask")
    def ask(req: AskRequest, offline: bool = Query(default=False)) -> dict:
        try:
            answerer = state.answerer
            if offline:
                orig_provider = answerer.settings.llm_provider
                if orig_provider != "extractive":
                    import copy
                    overridden = copy.copy(answerer.settings)
                    overridden.llm_provider = "extractive"
                    from ..generate.answerer import RAGAnswerer
                    answerer = RAGAnswerer(overridden, index=state.index)
            answer = answerer.ask(
                req.question,
                top_k=req.top_k,
                doc_ids=req.doc_ids,
                method=req.method,
                reranker=req.reranker,
            )
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Chưa có chỉ mục: {exc}. Chạy 'python -m legal_rag build-index'.",
            ) from exc
        return answer.to_dict()

    @app.get("/search")
    def search_get(
        q: str = Query(..., min_length=1, max_length=1000),
        top_k: int = Query(default=6, ge=1, le=50),
        doc_id: list[str] | None = Query(default=None),
        method: str = Query(default="hybrid", pattern="^(hybrid|bm25|dense)$"),
    ) -> dict:
        return _search(state, q, top_k, doc_id, method)

    @app.post("/search")
    def search_post(req: SearchRequest) -> dict:
        return _search(state, req.query, req.top_k, req.doc_ids, req.method)

    @app.exception_handler(FileNotFoundError)
    def _missing_index(_request, exc: FileNotFoundError):  # pragma: no cover
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    return app


def _search(state: _State, query: str, top_k: int, doc_ids, method: str) -> dict:
    try:
        result = state.index.search(
            query,
            top_k=top_k,
            doc_ids=list(doc_ids) if doc_ids else None,
            method=method,
            expand_parent=False,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "query": query,
        "trace": result.trace.to_dict(),
        "analysis": {
            "question_type": result.analysis.question_type,
            "doc_hint": result.analysis.doc_hint,
            "article_ref": result.analysis.article_ref,
            "expansions": result.analysis.expansions,
        },
        "results": [c.to_dict() for c in result.chunks],
    }


# uvicorn legal_rag.api.app:app
app = create_app()

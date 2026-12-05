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

import collections
import copy
import hashlib
import json
import logging
import subprocess
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from .. import __version__
from ..config import Settings, default_settings
from ..generate.llm import effective_api_key, effective_base_url

logger = logging.getLogger(__name__)

_HTML_PATH = Path(__file__).with_name("index.html")
_GIT_COMMIT: str | None = None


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
        self._offline_answerer = None
        # Ảnh chụp manifest/identity tại thời điểm load thành công. Health
        # đọc snapshot này thay vì đọc lại manifest trên đĩa — nếu build/thay
        # index khi server đang chạy, /ask vẫn dùng index cũ và /health cũng
        # phải báo đúng index cũ đó.
        self._snapshot: dict | None = None

    @property
    def snapshot(self) -> dict | None:
        return self._snapshot

    def ensure_index(self):
        """Nạp chỉ mục một lần, an toàn khi nhiều request đồng thời."""
        if self._index is None:
            with self._lock:
                if self._index is None:
                    from ..index import LegalIndex

                    try:
                        index = LegalIndex.load(self.settings)
                    except Exception as exc:
                        logger.warning("Không nạp được chỉ mục: %s", exc)
                        raise
                    manifest = _read_index_manifest(self.settings)
                    self._snapshot = {
                        "identity": _identity_from_manifest(manifest),
                        "manifest": manifest,
                        "manifest_ok": bool(manifest),
                        "error": (
                            ""
                            if manifest
                            else "manifest.json thiếu hoặc không đọc được"
                        ),
                    }
                    self._index = index
        return self._index

    def prewarm(self) -> None:
        """Nạp index + answerer trước khi server nhận request.

        Gọi trong startup/lifespan để ``/ask`` đầu tiên không phải trả giá
        lazy-load model embedding (10+ giây). Lỗi được nuốt để server vẫn
        khởi động và trả lỗi rõ ràng ở request (ví dụ thiếu index).
        """
        try:
            self.ensure_index()
            _ = self.answerer
            logger.info("Prewarm chỉ mục/answerer hoàn tất")
        except Exception as exc:  # pragma: no cover - phụ thuộc môi trường
            logger.warning("Prewarm thất bại, sẽ thử lại khi có request: %s", exc)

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

    @property
    def offline_answerer(self):
        """Answerer extractive dùng cho ``/ask?offline=1``.

        Tạo **trước** khi chạm tới answerer LLM mặc định để request offline
        không phụ thuộc việc khởi tạo provider (có thể lỗi/thiếu key). Cache
        riêng để không dựng lại mỗi request; settings gốc không bị sửa.
        """
        if self._offline_answerer is None:
            index = self.ensure_index()
            with self._lock:
                if self._offline_answerer is None:
                    from ..generate.answerer import RAGAnswerer

                    overridden = copy.copy(self.settings)
                    overridden.llm_provider = "extractive"
                    self._offline_answerer = RAGAnswerer(overridden, index=index)
        return self._offline_answerer


_MANIFEST_REQUIRED_NUMERIC = ("n_chunks", "n_docs", "n_parents")


def _read_index_manifest(settings: Settings) -> dict:
    """Đọc manifest chỉ mục và validate contract tối thiểu.

    - File không tồn tại, IO/parse lỗi → trả {} (health báo degraded).
    - JSON là array/scalar (ví dụ ``[1]``) → trả {} + warning, tránh gọi
      ``manifest.get()`` trên list và gây HTTP 500 (R-03a).
    - Object thiếu trường số bắt buộc / sai kiểu → trả {} + warning.
    """
    path = settings.index_dir / "manifest.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    if not isinstance(data, dict):
        logger.warning(
            "manifest.json là %s, trả {} (health báo degraded, không cấp identity)",
            type(data).__name__,
        )
        return {}
    invalid = [
        key
        for key in _MANIFEST_REQUIRED_NUMERIC
        if not isinstance(data.get(key), int) or isinstance(data.get(key), bool)
    ]
    if invalid:
        logger.warning(
            "manifest.json thiếu/sai kiểu trường %s, trả {} "
            "(health báo degraded, không cấp identity)",
            ", ".join(invalid),
        )
        return {}
    return data


def _identity_from_manifest(manifest: dict) -> str:
    """Băm manifest chuẩn hoá (không phụ thuộc thứ tự key)."""
    if not manifest:
        return ""
    canonical = json.dumps(manifest, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------- LRU cache
class LRUCache:
    """Thread-safe LRU cache với kích thước tối đa.

    ``max_size == 0`` tắt cache hoàn toàn (không lưu gì); số âm là lỗi cấu
    hình và bị từ chối ngay khi khởi tạo.
    """

    def __init__(self, max_size: int = 100):
        if max_size < 0:
            raise ValueError(
                f"max_size phải >= 0 (0 = tắt cache), nhận {max_size}"
            )
        self._max_size = max_size
        self._lock = threading.Lock()
        self._cache: dict = {}
        self._order: collections.OrderedDict = collections.OrderedDict()

    def get(self, key: tuple) -> dict | None:
        with self._lock:
            val = self._cache.get(key)
            if val is not None:
                self._order.move_to_end(key)
            return val

    def put(self, key: tuple, value: dict) -> None:
        with self._lock:
            if self._max_size == 0:
                return
            self._cache[key] = value
            self._order[key] = None
            # Ghi đè một key đã có cũng là "dùng gần nhất": phải đưa key về
            # cuối, nếu không entry vừa cập nhật có thể bị loại oan.
            self._order.move_to_end(key)
            while len(self._cache) > self._max_size:
                oldest = next(iter(self._order))
                del self._cache[oldest]
                del self._order[oldest]

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._cache)

    @property
    def max_size(self) -> int:
        return self._max_size


# ------------------------------------------------------------- rate limiter
class RateLimiter:
    """Sliding-window rate limit theo IP, thread-safe.

    ``clock`` cho phép test dùng đồng hồ giả; mặc định là ``time.monotonic``.
    """

    def __init__(self, max_per_minute: int = 60, clock=None):
        if max_per_minute < 1:
            raise ValueError(
                f"max_per_minute phải >= 1, nhận {max_per_minute}"
            )
        self._max = max_per_minute
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._windows: dict[str, list[float]] = {}
        self._last_cleanup: float | None = None

    def _cleanup(self, now: float) -> None:
        """Xoá cửa sổ không còn timestamp nào trong 60 giây gần nhất.

        Chạy định kỳ (không quét toàn map mỗi request) để IP rời đi không
        tích tụ vô hạn trong bộ nhớ.
        """
        cutoff = now - 60.0
        expired = [
            ip
            for ip, timestamps in self._windows.items()
            if not timestamps or timestamps[-1] <= cutoff
        ]
        for ip in expired:
            del self._windows[ip]

    def check(self, ip: str) -> bool:
        """Kiểm tra request từ ``ip`` có được phép không. Xoá cửa sổ cũ."""
        with self._lock:
            # Lấy clock **sau khi giữ lock** để timestamp được ghi theo đúng
            # thứ tự xử lý; nếu lấy trước lock, hai request đồng thời có thể
            # ghi timestamp ngược và cleanup xoá oan cửa sổ còn active (R-02).
            now = self._clock()
            if self._last_cleanup is None:
                self._last_cleanup = now
            elif now - self._last_cleanup >= 60.0:
                self._cleanup(now)
                self._last_cleanup = now

            timestamps = self._windows.get(ip)
            if timestamps is None:
                self._windows[ip] = [now]
                return True
            # Xoá timestamp quá 60 giây.
            cutoff = now - 60.0
            active = [t for t in timestamps if t > cutoff]
            if len(active) >= self._max:
                self._windows[ip] = active
                return False
            active.append(now)
            self._windows[ip] = active
            return True


def _index_ready(settings: Settings) -> bool:
    """Chỉ mục sẵn sàng khi đủ file mà ``LegalIndex.load`` cần."""
    index_dir = settings.index_dir
    return all(
        (index_dir / name).exists()
        for name in ("bm25.pkl", "chunks.jsonl", "manifest.json")
    )



def _server_git_commit() -> str:
    """Full SHA của revision server đang chạy (rỗng nếu không phải git repo)."""
    global _GIT_COMMIT
    if _GIT_COMMIT is None:
        try:
            _GIT_COMMIT = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).resolve().parents[2],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except Exception:  # pragma: no cover - môi trường không có git
            _GIT_COMMIT = ""
    return _GIT_COMMIT


def _normalized_mode(provider: str) -> str:
    """Gộp các alias không dùng LLM về ``extractive`` cho UI/health."""
    provider = (provider or "extractive").lower()
    return "extractive" if provider in {"extractive", "offline", "none"} else provider


def _llm_status(settings: Settings) -> str:
    """Trạng thái **cấu hình** của LLM — không gọi mạng để kiểm chứng.

    * ``offline``      — chế độ extractive, không dùng LLM;
    * ``configured``   — provider cần thiết đã có (key với OpenAI, base_url với
      Ollama) nhưng chưa chứng minh gọi được;
    * ``unconfigured`` — thiếu điều kiện tối thiểu (ví dụ OpenAI không có key).

    UI phải dùng nhãn "được cấu hình", không phải "sẵn sàng".
    """
    provider = _normalized_mode(settings.llm_provider)
    if provider == "extractive":
        return "offline"
    if provider == "openai":
        return "configured" if effective_api_key(settings) else "unconfigured"
    if provider == "ollama":
        return "configured" if effective_base_url(settings) else "unconfigured"
    return "configured"


# ------------------------------------------------------------------- app factory
def _validate_runtime_config(settings: Settings) -> None:
    """Fail-fast nếu settings bị sửa tay sau khi khởi tạo.

    ``Settings.__post_init__`` đã kiểm tra, nhưng caller có thể mutate thuộc
    tính sau đó; không được để lỗi chỉ nổ ở request đầu (sau truy hồi/LLM).
    """
    if settings.cache_max_size < 0:
        raise ValueError(
            "cache_max_size phải >= 0 (0 = tắt cache), "
            f"nhận {settings.cache_max_size}"
        )
    if settings.rate_limit_per_minute < 1:
        raise ValueError(
            "rate_limit_per_minute phải >= 1, "
            f"nhận {settings.rate_limit_per_minute}"
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or default_settings()
    _validate_runtime_config(settings)
    state = _State(settings)
    cache = LRUCache(max_size=settings.cache_max_size)
    rate_limiter = RateLimiter(max_per_minute=settings.rate_limit_per_minute)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Prewarm trước khi uvicorn mở cổng: request /ask đầu tiên không phải
        # trả giá lazy-load index + model embedding (10+ giây).
        state.prewarm()
        yield

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Prewarm trước khi uvicorn mở cổng: request /ask đầu tiên không phải
        # trả giá lazy-load index + model embedding (10+ giây).
        state.prewarm()
        yield

    app = FastAPI(
        title="Legal-RAG API",
        version=__version__,
        description=(
            "Hỏi đáp văn bản pháp luật Việt Nam bằng RAG: truy hồi lai "
            "(BM25 + dense), trích dẫn theo Điều, chạy offline không cần API key."
        ),
        lifespan=lifespan,
    )
    app.state.legal = state
    app.state.cache = cache
    app.state.rate_limiter = rate_limiter

    def _enforce_rate_limit(request: Request) -> None:
        """Áp dụng chung một quota/IP cho ``/ask`` và ``/search``.

        Gọi **trước** truy hồi/LLM để request vượt hạn không tốn tài nguyên.
        Chỉ tin ``request.client.host`` trực tiếp; không đọc
        ``X-Forwarded-For`` tuỳ ý. Mỗi process có limiter riêng.
        """
        client_ip = request.client.host if request.client else "unknown"
        if not rate_limiter.check(client_ip):
            raise HTTPException(
                status_code=429,
                detail=(
                    "Quá nhiều request. Giới hạn: "
                    f"{settings.rate_limit_per_minute}/phút theo IP."
                ),
            )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def home() -> HTMLResponse:
        if _HTML_PATH.exists():
            return HTMLResponse(_HTML_PATH.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>Legal-RAG</h1><p>Thiếu giao diện index.html.</p>")

    @app.get("/ui_race.js", include_in_schema=False)
    def ui_race() -> Response:
        path = Path(__file__).with_name("ui_race.js")
        if not path.exists():
            raise HTTPException(status_code=404, detail="Thiếu ui_race.js")
        return Response(
            content=path.read_text(encoding="utf-8"),
            media_type="application/javascript; charset=utf-8",
        )

    @app.get("/health")
    def health() -> dict:
        mode = _normalized_mode(settings.llm_provider)
        info = {
            "status": "index-missing",
            "version": __version__,
            "git_commit": _server_git_commit(),
            "index_version": "",
            "index_ready": False,
            "index_manifest": {},
            "llm_provider": settings.llm_provider,
            "configured_provider": settings.llm_provider,
            "llm_base_url": effective_base_url(settings),
            "mode": mode,
            "llm_status": _llm_status(settings),
            "llm_verified": False,
            "embedder": settings.embedder,
            "cache": {"size": cache.size, "max_size": cache.max_size},
            "rate_limit": {"per_minute": settings.rate_limit_per_minute},
        }

        # Readiness dựa trên index đã nạp thực sự. Chỉ khi chưa từng nạp được
        # index mới báo ``index-missing``; không hot-reload theo đĩa.
        try:
            index = state.index
        except FileNotFoundError:
            return info
        except Exception as exc:
            info["status"] = "degraded"
            info["error"] = str(exc)
            return info

        try:
            stats = index.stats()
        except Exception as exc:  # pragma: no cover - lỗi đĩa/mô hình
            # File tồn tại nhưng load hỏng: không được giữ index_ready=True.
            info["status"] = "degraded"
            info["error"] = str(exc)
            return info

        # Chỉ dùng manifest đã chụp lúc load thành công. Không đọc lại đĩa:
        # build/thay index khi server đang chạy không được làm health gán
        # identity mới cho index cũ mà /ask vẫn đang phục vụ.
        snapshot = state.snapshot or {}
        manifest = snapshot.get("manifest") or {}
        info.update(
            {
                "documents": stats["documents"],
                "chunks": stats["chunks"],
                "parents": stats.get("parents", 0),
                "index_version": snapshot.get("identity", ""),
            }
        )
        if not snapshot.get("manifest_ok"):
            info["status"] = "degraded"
            info["error"] = (
                snapshot.get("error") or "manifest.json thiếu hoặc không đọc được"
            )
            return info

        info["status"] = "ok"
        info["index_ready"] = True
        if manifest:
            info["index_manifest"] = {
                key: manifest.get(key)
                for key in (
                    "n_chunks",
                    "n_docs",
                    "n_parents",
                    "embedder",
                    "avgdl",
                    "vocab",
                )
            }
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
    def ask(
        req: AskRequest,
        request: Request,
        offline: bool = Query(default=False),
    ) -> dict:
        # Rate limit trước cả cache: hit cũng tính vào quota để không mở đường
        # lạm dụng miễn phí.
        _enforce_rate_limit(request)
        # Cache key — phải gồm ``offline`` để không trả câu trả lời LLM cho
        # request offline (và ngược lại).
        cache_key = (
            req.question,
            tuple(sorted(req.doc_ids)) if req.doc_ids else (),
            req.method,
            req.reranker,
            req.top_k,
            offline,
        )
        cached = cache.get(cache_key)
        if cached is not None:
            # ``latency_ms`` trong payload là thời gian **sinh** câu trả lời
            # gốc, không phải thời gian phục vụ hit này. Trả thêm ``cached``
            # + ``cache_age_ms`` để UI/benchmark không hiểu nhầm.
            payload = dict(cached["payload"])
            payload["cached"] = True
            payload["cache_age_ms"] = round(
                (time.monotonic() - cached["stored_at"]) * 1000.0, 2
            )
            return payload
    def ask(req: AskRequest, offline: bool = Query(default=False)) -> dict:
        try:
            # Chọn nhánh offline *trước* khi khởi tạo answerer LLM mặc định:
            # request offline vẫn chạy được dù provider lỗi/thiếu key.
            answerer = state.offline_answerer if offline else state.answerer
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
        result = answer.to_dict()
        result["cached"] = False
        # Không cache câu trả lời fallback do LLM lỗi tạm thời: nếu cache, các
        # request sau vẫn nhận bản extractive cũ dù provider đã phục hồi.
        # Fallback offline/extractive chủ đích vẫn được cache bình thường.
        if result.get("answer") and not result.get("llm_fallback"):
            stored = {k: v for k, v in result.items() if k != "cached"}
            cache.put(
                cache_key,
                {"stored_at": time.monotonic(), "payload": stored},
            )
        return result

    @app.get("/search")
    def search_get(
        request: Request,
        q: str = Query(..., min_length=1, max_length=1000),
        top_k: int = Query(default=6, ge=1, le=50),
        doc_id: list[str] | None = Query(default=None),
        method: str = Query(default="hybrid", pattern="^(hybrid|bm25|dense)$"),
    ) -> dict:
        _enforce_rate_limit(request)
        return _search(state, q, top_k, doc_id, method)

    @app.post("/search")
    def search_post(req: SearchRequest, request: Request) -> dict:
        _enforce_rate_limit(request)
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

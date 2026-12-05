"""Review regressions for PR #29, using deterministic local doubles."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from legal_rag.api.app import create_app
from legal_rag.config import default_settings
from legal_rag.generate import answerer as answerer_module
from legal_rag.generate.answerer import RAGAnswerer
from legal_rag.generate.prompts import build_context
from legal_rag.index import retriever as retriever_module
from legal_rag.index.retriever import LegalIndex, SearchResult
from legal_rag.ingest.chunker import ChunkingError, chunk_document
from legal_rag.ingest.token_counter import TokenizerUnavailableError
from legal_rag.types import Chunk, LegalDocument, RetrievalTrace, ScoredChunk


def _scored(chunk_id: str, text: str, *, article_no: str = "1") -> ScoredChunk:
    return ScoredChunk(
        Chunk(chunk_id=chunk_id, doc_id=f"doc-{chunk_id}", text=text,
              raw_text=text, doc_title="Luật Thử", article_no=article_no),
        1.0,
        components={"coverage": 1.0, "bm25": 20.0},
    )


@pytest.mark.parametrize("budget_kind", ["chars", "tokens"])
@pytest.mark.parametrize("skip_at", [0, 1])
def test_context_markers_follow_accepted_sources(skip_at, budget_kind):
    candidates = [_scored("one", "quyền lợi hợp lệ"),
                  _scored("oversized", "nội dung dài " * 80),
                  _scored("three", "điều kiện hợp lệ")]
    if skip_at == 0:
        candidates = [candidates[1], candidates[0], candidates[2]]
    kwargs = {"max_chars": 120} if budget_kind == "chars" else {
        "max_chars": 10000, "max_tokens": 120, "token_count": len,
    }
    context, used = build_context(candidates, **kwargs)
    assert [item.chunk.chunk_id for item in used] == ["one", "three"]
    assert context.count("[S1]") == 1
    assert context.count("[S2]") == 1
    assert "[S3]" not in context
    assert "oversized" not in context


def test_context_budget_rejects_missing_counter_and_negative_values():
    chunks = [_scored("one", "hợp lệ")]
    with pytest.raises(ValueError, match="token_count"):
        build_context(chunks, max_tokens=5)
    with pytest.raises(ValueError, match="max_tokens"):
        build_context(chunks, max_tokens=-1, token_count=len)
    with pytest.raises(ValueError, match="max_chars"):
        build_context(chunks, max_chars=-1)


def test_context_budget_counts_separators_and_keeps_parent_intact():
    one, two = _scored("one", "A"), _scored("two", "B")
    full, _ = build_context([one, two], max_chars=10000)
    first, _ = build_context([one], max_chars=10000)
    assert len(full) == 2 * len(first) + 2
    limited, used = build_context([one, two], max_chars=len(full) - 1)
    assert limited == first
    assert [item.chunk.chunk_id for item in used] == ["one"]
    exact, used = build_context([one, two], max_chars=len(full))
    assert exact == full and len(used) == 2
    token_limited, used = build_context([one, two], max_chars=10000,
                                        max_tokens=len(full) - 1, token_count=len)
    assert token_limited == first and len(used) == 1
    token_exact, used = build_context([one, two], max_chars=10000,
                                      max_tokens=len(full), token_count=len)
    assert token_exact == full and len(used) == 2
    parent = _scored("parent", "ĐẦU " + "luật " * 200 + "CUỐI")
    original = parent.chunk.text
    context, used = build_context([parent, one], max_chars=10000,
                                  max_tokens=100, token_count=len)
    assert [item.chunk.chunk_id for item in used] == ["one"]
    assert len(context) <= 100
    assert parent.chunk.text == original and parent.chunk.text.endswith("CUỐI")


class _Index:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, question, **kwargs):
        return SearchResult(self.chunks, RetrievalTrace(),
                            SimpleNamespace(doc_hint="", article_ref="", question_type="general"))


class _LLM:
    name = "fake"

    def __init__(self):
        self.calls = []

    def chat(self, system, prompt):
        self.calls.append(prompt)
        return "Theo quy định hợp lệ [S1]."


def test_llm_citation_identity_after_skipped_first_source(tmp_path, monkeypatch):
    llm = _LLM()
    monkeypatch.setattr(answerer_module, "build_llm", lambda settings: llm)
    settings = default_settings(root_dir=tmp_path, max_context_chars=120)
    big = _scored("big", "quy định " * 100, article_no="9")
    good = _scored("good", "quy định hợp lệ", article_no="2")
    result = RAGAnswerer(settings, index=_Index([big, good])).ask("quy định nào hợp lệ?")
    assert len(llm.calls) == 1 and "[S1]" in llm.calls[0]
    assert result.mode == "llm:fake"
    assert [(c.index, c.chunk_id, c.doc_id, c.article_no) for c in result.citations] == [
        (1, "good", "doc-good", "2")]


def test_llm_citation_identity_after_skipped_middle_source(tmp_path, monkeypatch):
    class SecondSourceLLM(_LLM):
        def chat(self, system, prompt):
            self.calls.append(prompt)
            return "Theo nguồn thứ hai [S2]."
    llm = SecondSourceLLM()
    monkeypatch.setattr(answerer_module, "build_llm", lambda settings: llm)
    settings = default_settings(root_dir=tmp_path, max_context_chars=120)
    candidates = [_scored("first", "quy định thứ nhất", article_no="1"),
                  _scored("big", "nội dung " * 100, article_no="9"),
                  _scored("last", "quy định thứ hai", article_no="2")]
    answerer = RAGAnswerer(settings, index=_Index(candidates))
    answerer._focus_chunks = lambda chunks: chunks
    result = answerer.ask("quy định nào?")
    assert "[S2]" in llm.calls[0]
    assert [(c.index, c.chunk_id, c.doc_id, c.article_no) for c in result.citations] == [
        (1, "last", "doc-last", "2")]


def test_missing_tokenizer_falls_back_without_llm_or_http_500(tmp_path, monkeypatch):
    llm = _LLM()
    monkeypatch.setattr(answerer_module, "build_llm", lambda settings: llm)
    def unavailable(*args, **kwargs):
        raise TokenizerUnavailableError("cache absent")
    monkeypatch.setattr(answerer_module, "load_sentence_transformer_token_counter", unavailable)
    settings = default_settings(root_dir=tmp_path, max_context_tokens=50)
    index = _Index([_scored("good", "Người lao động được nghỉ thai sản 06 tháng.")])
    answer = RAGAnswerer(settings, index=index).ask("nghỉ thai sản bao lâu?")
    assert answer.mode == "extractive"
    assert answer.llm_fallback is True
    assert any("tokenizer" in warning.lower() for warning in answer.warnings)
    assert not llm.calls
    app = create_app(settings)
    app.state.legal._index = index
    response = TestClient(app).post("/ask", json={"question": "nghỉ thai sản bao lâu?"})
    assert response.status_code == 200
    assert response.json()["mode"] == "extractive"
    assert response.json()["llm_fallback"] is True
    assert any("tokenizer" in warning.lower() for warning in response.json()["warnings"])
    assert not llm.calls


@pytest.mark.parametrize("context_tokens", [0, 50])
def test_unneeded_tokenizer_is_not_loaded(tmp_path, monkeypatch, context_tokens):
    def unexpected(*args, **kwargs):
        raise AssertionError("tokenizer loader called")
    monkeypatch.setattr(answerer_module, "load_sentence_transformer_token_counter", unexpected)
    llm = _LLM()
    monkeypatch.setattr(answerer_module, "build_llm", lambda settings: llm if context_tokens == 0 else None)
    settings = default_settings(root_dir=tmp_path, max_context_tokens=context_tokens)
    result = RAGAnswerer(settings, index=_Index([_scored("good", "quy định hợp lệ")])).ask("quy định nào?")
    assert result.mode == ("llm:fake" if context_tokens == 0 else "extractive")


def test_empty_bounded_context_does_not_call_llm(tmp_path, monkeypatch):
    llm = _LLM()
    monkeypatch.setattr(answerer_module, "build_llm", lambda settings: llm)
    monkeypatch.setattr(answerer_module, "load_sentence_transformer_token_counter",
                        lambda *args, **kwargs: SimpleNamespace(count=len))
    settings = default_settings(root_dir=tmp_path, max_context_tokens=1)
    index = _Index([_scored("good", "quy định hợp lệ")])
    answer = RAGAnswerer(settings, index=index).ask("quy định?")
    assert answer.mode == "extractive" and not llm.calls
    assert answer.llm_fallback is True
    app = create_app(settings)
    app.state.legal._index = index
    response = TestClient(app).post("/ask", json={"question": "quy định?"})
    assert response.status_code == 200
    assert response.json()["mode"] == "extractive"
    assert response.json()["llm_fallback"] is True
    assert not llm.calls


def test_offline_override_does_not_inherit_tokenizer_fallback(tmp_path, monkeypatch):
    llm = _LLM()
    providers = []
    loader_calls = []

    def fake_build_llm(settings):
        providers.append(settings.llm_provider)
        return None if settings.llm_provider == "extractive" else llm

    def unavailable(*args, **kwargs):
        loader_calls.append((args, kwargs))
        raise TokenizerUnavailableError("cache absent")

    monkeypatch.setattr(answerer_module, "build_llm", fake_build_llm)
    monkeypatch.setattr(answerer_module, "load_sentence_transformer_token_counter", unavailable)
    settings = default_settings(root_dir=tmp_path, max_context_tokens=50)
    settings.llm_provider = "openai"
    index = _Index([_scored("good", "Người lao động được nghỉ thai sản 06 tháng.")])
    app = create_app(settings)
    app.state.legal._index = index
    client = TestClient(app)
    payload = {"question": "nghỉ thai sản bao lâu?"}

    first = client.post("/ask", json=payload)
    assert first.status_code == 200
    assert first.json()["mode"] == "extractive"
    assert first.json()["llm_fallback"] is True
    assert first.json()["cached"] is False
    assert len(loader_calls) == 1 and not llm.calls

    offline = client.post("/ask?offline=1", json=payload)
    assert offline.status_code == 200
    assert offline.json()["mode"] == "extractive"
    assert offline.json()["llm_fallback"] is False
    assert offline.json()["cached"] is False
    assert len(loader_calls) == 1 and not llm.calls

    offline_again = client.post("/ask?offline=1", json=payload)
    assert offline_again.status_code == 200
    assert offline_again.json()["mode"] == "extractive"
    assert offline_again.json()["llm_fallback"] is False
    assert offline_again.json()["cached"] is True
    assert app.state.cache.size == 1
    assert len(loader_calls) == 1 and not llm.calls

    again = client.post("/ask", json=payload)
    assert again.status_code == 200
    assert again.json()["mode"] == "extractive"
    assert again.json()["llm_fallback"] is True
    assert again.json()["cached"] is False
    assert len(loader_calls) == 2 and not llm.calls
    assert app.state.cache.size == 1
    assert providers == ["openai", "extractive"]
    assert settings.llm_provider == "openai"
    assert app.state.legal._answerer.settings is settings


def test_tokenizer_fallback_is_not_cached_and_llm_recovery_is_cached(tmp_path, monkeypatch):
    llm = _LLM()
    loader_calls = []

    def unavailable(*args, **kwargs):
        loader_calls.append("unavailable")
        raise TokenizerUnavailableError("cache absent")

    monkeypatch.setattr(answerer_module, "build_llm", lambda settings: llm)
    monkeypatch.setattr(answerer_module, "load_sentence_transformer_token_counter", unavailable)
    settings = default_settings(root_dir=tmp_path, max_context_tokens=120)
    settings.llm_provider = "openai"
    app = create_app(settings)
    app.state.legal._index = _Index([_scored("good", "Người lao động được nghỉ thai sản 06 tháng.")])
    client = TestClient(app)
    payload = {"question": "nghỉ thai sản bao lâu?"}

    for _ in range(2):
        response = client.post("/ask", json=payload)
        assert response.status_code == 200
        assert response.json()["mode"] == "extractive"
        assert response.json()["llm_fallback"] is True
        assert response.json()["cached"] is False
        assert app.state.cache.size == 0
    assert loader_calls == ["unavailable", "unavailable"]
    assert not llm.calls

    def available(*args, **kwargs):
        loader_calls.append("available")
        return SimpleNamespace(count=lambda text: len(text.split()) + 2)

    monkeypatch.setattr(answerer_module, "load_sentence_transformer_token_counter", available)
    recovered = client.post("/ask", json=payload)
    assert recovered.status_code == 200
    body = recovered.json()
    assert body["mode"] == "llm:fake"
    assert body["llm_fallback"] is False
    assert body["cached"] is False
    assert len(llm.calls) == 1
    assert app.state.cache.size == 1
    citation_identity = [
        (item["chunk_id"], item["doc_id"], item["article_no"])
        for item in body["citations"]
    ]
    assert citation_identity == [("good", "doc-good", "1")]

    hit = client.post("/ask", json=payload)
    assert hit.status_code == 200
    assert hit.json()["cached"] is True
    assert hit.json()["llm_fallback"] is False
    assert hit.json()["mode"] == "llm:fake"
    assert hit.json()["latency_ms"] == body["latency_ms"]
    assert hit.json()["cache_age_ms"] >= 0
    assert [(item["chunk_id"], item["doc_id"], item["article_no"])
            for item in hit.json()["citations"]] == citation_identity
    assert len(llm.calls) == 1
    assert loader_calls == ["unavailable", "unavailable", "available"]


def test_empty_context_fallback_is_not_cached(tmp_path, monkeypatch):
    llm = _LLM()
    loader_calls = []

    def available(*args, **kwargs):
        loader_calls.append(1)
        return SimpleNamespace(count=len)

    monkeypatch.setattr(answerer_module, "build_llm", lambda settings: llm)
    monkeypatch.setattr(answerer_module, "load_sentence_transformer_token_counter", available)
    settings = default_settings(root_dir=tmp_path, max_context_tokens=1)
    settings.llm_provider = "openai"
    app = create_app(settings)
    app.state.legal._index = _Index([_scored("good", "quy định hợp lệ")])
    client = TestClient(app)

    for _ in range(2):
        response = client.post("/ask", json={"question": "quy định?"})
        assert response.status_code == 200
        assert response.json()["mode"] == "extractive"
        assert response.json()["llm_fallback"] is True
        assert response.json()["cached"] is False
        assert app.state.cache.size == 0
    assert loader_calls == [1, 1]
    assert not llm.calls


def test_available_tokenizer_bounds_llm_context(tmp_path, monkeypatch):
    llm = _LLM()
    monkeypatch.setattr(answerer_module, "build_llm", lambda settings: llm)
    loaded = []
    def load_counter(*args, **kwargs):
        loaded.append((args, kwargs))
        return SimpleNamespace(count=len)
    monkeypatch.setattr(answerer_module, "load_sentence_transformer_token_counter", load_counter)
    settings = default_settings(root_dir=tmp_path, max_context_chars=10000,
                                max_context_tokens=120)
    candidates = [_scored("big", "quy định " * 100, article_no="9"),
                  _scored("good", "quy định hợp lệ", article_no="2")]
    answer = RAGAnswerer(settings, index=_Index(candidates)).ask("quy định nào?")
    assert len(loaded) == 1 and len(llm.calls) == 1
    assert "[S1]" in llm.calls[0] and ("quy định " * 100) not in llm.calls[0]
    assert [(c.chunk_id, c.doc_id, c.article_no) for c in answer.citations] == [
        ("good", "doc-good", "2")]


class _Counter:
    runtime_limit = 128
    model_id = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

    def count(self, text):
        return len(text.split()) + 2

    def content_offsets(self, text):
        import re
        return [match.span() for match in re.finditer(r"\S+", text)]


class _NeuralDouble:
    name = "fake-st"
    dim = 4
    runtime_limit = 128
    document_prefix = ""

    def __init__(self, model):
        self.signature = f"st-{model}"
        self.calls = []

    def encode_documents(self, texts):
        self.calls.append(list(texts))
        return np.zeros((len(texts), self.dim), dtype=np.float32)


def _build_settings(tmp_path):
    return default_settings(root_dir=tmp_path, data_dir=tmp_path / "data",
                            corpus_dir=tmp_path / "data" / "corpus",
                            index_dir=tmp_path / "data" / "index", embedder="st")


def test_augmented_embedding_input_fails_before_encoder_or_artifacts(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    monkeypatch.setattr(retriever_module, "load_sentence_transformer_token_counter",
                        lambda *args, **kwargs: _Counter())
    embedder = _NeuralDouble(settings.st_model)
    chunk = _scored("one", "nội dung hợp lệ").chunk
    with pytest.raises(RuntimeError, match=r"one.*\d+"):
        LegalIndex.build(settings, embedder=embedder, chunks=[chunk],
                         doc2query={"one": ["truy vấn " * 80]}, progress=False)
    assert not embedder.calls
    assert not (settings.index_dir / "manifest.json").exists()
    assert not (settings.index_dir / "bm25.pkl").exists()


def test_neural_runtime_mismatch_rejected_before_encode(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    monkeypatch.setattr(retriever_module, "load_sentence_transformer_token_counter",
                        lambda *args, **kwargs: _Counter())
    embedder = _NeuralDouble(settings.st_model)
    embedder.runtime_limit = 100
    with pytest.raises(RuntimeError, match="runtime"):
        LegalIndex.build(settings, embedder=embedder,
                         chunks=[_scored("one", "nội dung").chunk], progress=False)
    assert not embedder.calls


def test_neural_prefix_is_in_final_budget_and_valid_build_works(tmp_path, monkeypatch):
    settings = _build_settings(tmp_path)
    monkeypatch.setattr(retriever_module, "load_sentence_transformer_token_counter",
                        lambda *args, **kwargs: _Counter())
    embedder = _NeuralDouble(settings.st_model)
    embedder.document_prefix = "prefix " * 120
    with pytest.raises(RuntimeError, match="one"):
        LegalIndex.build(settings, embedder=embedder,
                         chunks=[_scored("one", "nội dung").chunk], progress=False)
    assert not embedder.calls
    embedder.document_prefix = ""
    index = LegalIndex.build(settings, embedder=embedder,
                             chunks=[_scored("one", "nội dung").chunk], progress=False)
    assert len(index.chunks) == 1 and embedder.calls == [["nội dung"]]


@pytest.mark.parametrize("budget,overlap", [(0, 0), (10, -1), (10, 10), (10, 11)])
def test_token_chunker_rejects_invalid_budget_or_overlap(budget, overlap):
    document = LegalDocument(doc_id="d", title="Luật", text="Nội dung pháp lý dài. " * 10)
    with pytest.raises(ChunkingError):
        chunk_document(document, token_counter=_Counter(), token_budget=budget,
                       overlap_tokens=overlap, min_chars=1)


def test_new_legacy_character_parent_keeps_full_article():
    tail = "CUỐI_ĐIỀU"
    body = "1. " + "nội dung pháp lý dài. " * 350 + tail
    document = LegalDocument(doc_id="d", title="Luật", text=(
        f"Điều 1. Quy định dài\n{body}\n"
        "Điều 2. Quy định khác\nNội dung bổ sung để nhận diện cấu trúc."
    ))
    result = chunk_document(document, max_chars=300, min_chars=1)
    parent = result.parents["d::a1::full"]
    assert len(parent.text) > 6000
    assert parent.text.endswith(tail)
    assert parent.raw_text.endswith(tail)

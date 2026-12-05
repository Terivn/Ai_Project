"""Combined A1 retrieval and B2 token-budget regressions."""

from __future__ import annotations

import re
from types import SimpleNamespace

from legal_rag.config import default_settings
from legal_rag.generate import answerer as answerer_module
from legal_rag.generate.answerer import RAGAnswerer
from legal_rag.index.bm25 import BM25
from legal_rag.index.embedder import HashingEmbedder
from legal_rag.index.retriever import LegalIndex, SearchResult
from legal_rag.ingest.chunker import chunk_document
from legal_rag.ingest.token_counter import TokenizerUnavailableError
from legal_rag.types import Chunk, LegalDocument, RetrievalTrace, ScoredChunk


class Counter:
    runtime_limit = 128

    def content_offsets(self, text):
        return [match.span() for match in re.finditer(r"\S+", text)]

    def count(self, text):
        return len(self.content_offsets(text)) + 2


def test_independent_defaults_and_explicit_expansion_override(tmp_path, monkeypatch):
    settings = default_settings(root_dir=tmp_path)
    assert (settings.article_ranking, settings.expand_parent, settings.allow_soft_filter) == (True, True, True)
    assert (settings.chunk_token_budget, settings.chunk_overlap_tokens, settings.max_context_tokens) == (120, 16, 0)
    assert (settings.cache_max_size, settings.rate_limit_per_minute) == (100, 60)

    class Index:
        def search(self, question, **kwargs):
            assert settings.article_ranking is True
            assert kwargs["expand_parent"] is False
            return SearchResult([], RetrievalTrace(), SimpleNamespace())

    class UncalledLLM:
        def chat(self, system, prompt):
            raise AssertionError("LLM called without retrieved chunks")

    monkeypatch.setattr(answerer_module, "build_llm", lambda settings: UncalledLLM())
    answer = RAGAnswerer(settings, index=Index()).ask("câu hỏi", expand_parent=False)
    assert answer.mode == "extractive"
    assert answer.llm_fallback is False


def test_token_parent_with_a1_expansion_and_direct_lookup(tmp_path):
    document = LegalDocument(
        doc_id="luat-thu-nghiem", title="Luật Thử Nghiệm",
        text=("Điều 1. Nội dung thử nghiệm\n1. " + "quy định pháp lý đầy đủ. " * 300
              + "MOC_CUOI_DIEU.\nĐiều 2. Điều khác\nNội dung ngắn."),
    )
    counter = Counter()
    chunked = chunk_document(document, token_counter=counter, token_budget=120, overlap_tokens=16)
    parent = next(iter(chunked.parents.values()))
    assert len(parent.raw_text) > 6000
    assert all(chunk.token_count <= 120 for chunk in chunked.chunks)
    assert parent.raw_text.endswith("MOC_CUOI_DIEU.")
    settings = default_settings(root_dir=tmp_path, data_dir=tmp_path / "data", embedder="hashing")
    index = LegalIndex(
        chunks=chunked.chunks, docs=[document], parents=chunked.parents,
        bm25=BM25.from_texts([chunk.text for chunk in chunked.chunks]),
        dense=None, embedder=HashingEmbedder(), settings=settings,
    )
    found = index.search("quy định pháp lý đầy đủ", method="bm25", top_k=1)
    assert found.trace.article_ranking is True
    assert found.chunks[0].chunk.chunk_id == parent.chunk_id
    assert found.chunks[0].chunk.raw_text.endswith("MOC_CUOI_DIEU.")

    direct = RAGAnswerer(settings, index=index).ask("Điều 1 Luật Thử Nghiệm quy định gì?", top_k=1)
    assert direct.retrieval.direct_hit
    assert direct.mode == "article-lookup"
    assert direct.llm_fallback is False
    assert direct.citations and direct.citations[0].chunk_id == parent.chunk_id
    assert direct.citations[0].doc_id == document.doc_id
    assert direct.citations[0].article_no == "1"
    assert parent.raw_text.endswith("MOC_CUOI_DIEU.")


def test_ranked_parent_llm_budget_and_tokenizer_fallback(tmp_path, monkeypatch):
    parent = Chunk(chunk_id="parent", doc_id="law", doc_title="Luật", article_no="1",
                   text="quy định " * 1000, raw_text="quy định " * 1000)
    short = Chunk(chunk_id="short", doc_id="law", doc_title="Luật", article_no="2",
                  text="Điều khoản hợp lệ", raw_text="Điều khoản hợp lệ")
    scored = [ScoredChunk(parent, 0.9, components={"article_score": 0.9}),
              ScoredChunk(short, 0.87, components={"article_score": 0.87})]
    scored.extend(
        ScoredChunk(
            Chunk(chunk_id=f"extra-{i}", doc_id="law", doc_title="Luật",
                  article_no=str(i + 3), text="nguồn phụ", raw_text="nguồn phụ"),
            0.1, components={"article_score": 0.1},
        )
        for i in range(10)
    )
    original_parent_text = parent.text

    class Index:
        def search(self, question, **kwargs):
            assert kwargs["expand_parent"] is True
            return SearchResult(scored, RetrievalTrace(article_ranking=True),
                                SimpleNamespace(doc_hint="", article_ref="", question_type="general"))

    class LLM:
        name = "fake"

        def __init__(self):
            self.calls = []

        def chat(self, system, prompt):
            self.calls.append(prompt)
            return "Theo nguồn [S1]."

    llm = LLM()
    monkeypatch.setattr(answerer_module, "build_llm", lambda settings: llm)
    monkeypatch.setattr(answerer_module, "load_sentence_transformer_token_counter",
                        lambda *args, **kwargs: SimpleNamespace(count=len))
    settings = default_settings(root_dir=tmp_path, max_context_chars=10000, max_context_tokens=300)
    answer = RAGAnswerer(settings, index=Index()).ask("quy định nào?")
    assert len(llm.calls) == 1
    assert answer.llm_fallback is False
    assert len(answer.debug["retrieved"]) == settings.top_k_final
    assert all(len(item["text"]) <= 600 for item in answer.debug["retrieved"])
    assert answer.debug["retrieved"][0]["text"] == original_parent_text[:600]
    assert parent.text == original_parent_text
    assert "[S1]" in llm.calls[0] and "[S2]" not in llm.calls[0]
    assert parent.text not in llm.calls[0]
    assert [(c.index, c.chunk_id, c.doc_id, c.article_no) for c in answer.citations] == [
        (1, "short", "law", "2")]

    def unavailable(*args, **kwargs):
        raise TokenizerUnavailableError("cache absent")

    monkeypatch.setattr(answerer_module, "load_sentence_transformer_token_counter", unavailable)
    answer = RAGAnswerer(settings, index=Index()).ask("quy định nào?")
    assert answer.mode == "extractive"
    assert answer.llm_fallback is True
    assert any("tokenizer" in warning.lower() for warning in answer.warnings)
    assert len(llm.calls) == 1

    settings.max_context_tokens = 1
    monkeypatch.setattr(answerer_module, "load_sentence_transformer_token_counter",
                        lambda *args, **kwargs: SimpleNamespace(count=len))
    answer = RAGAnswerer(settings, index=Index()).ask("quy định nào?")
    assert answer.mode == "extractive"
    assert answer.llm_fallback is True
    assert len(llm.calls) == 1

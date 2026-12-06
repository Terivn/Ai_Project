"""Kiểm thử #6: đo token LLM từ ``usage`` của phản hồi để ước tính chi phí (không gọi mạng)."""

from __future__ import annotations

import re

import pytest

from legal_rag.eval import Evaluator
from legal_rag.generate.answerer import RAGAnswerer
from legal_rag.generate.llm import LLMServerError, OpenAICompatibleClient

KEY = "sk-test-SECRET-usage-0000"
QUESTION = "Lao động nữ được nghỉ thai sản bao lâu?"


class _Resp:
    def __init__(self, status: int = 200, usage=None, content: str = "ok [S1]"):
        self.status_code = status
        self.text = ""
        self._usage = usage
        self._content = content

    def json(self):
        body = {"choices": [{"message": {"content": self._content}}]}
        if self._usage is not None:
            body["usage"] = self._usage
        return body


class _Transport:
    def __init__(self, *script):
        self.script = list(script)

    def post(self, url, **kwargs):
        return self.script.pop(0)


def _client(*script) -> OpenAICompatibleClient:
    client = OpenAICompatibleClient(
        base_url="https://api.example.test/v1", model="fake", api_key=KEY, max_retries=0
    )
    client._requests = _Transport(*script)
    return client


def test_usage_cua_phan_hoi_duoc_ghi_lai():
    client = _client(_Resp(usage={"prompt_tokens": 1234, "completion_tokens": 56, "total_tokens": 1290}))
    assert client.chat("s", "u") == "ok [S1]"
    assert client.last_usage == {"prompt_tokens": 1234, "completion_tokens": 56}


@pytest.mark.parametrize(
    "usage",
    [None, "không phải dict", {"prompt_tokens": 10}, {"prompt_tokens": -1, "completion_tokens": 2},
     {"prompt_tokens": True, "completion_tokens": 2}, {"prompt_tokens": "10", "completion_tokens": 2}],
)
def test_usage_thieu_hoac_sai_thi_la_none(usage):
    client = _client(_Resp(usage=usage))
    client.chat("s", "u")
    assert client.last_usage is None


def test_usage_bi_xoa_khi_lan_goi_sau_loi():
    client = _client(_Resp(usage={"prompt_tokens": 5, "completion_tokens": 1}), _Resp(status=503))
    client.chat("s", "u")
    assert client.last_usage == {"prompt_tokens": 5, "completion_tokens": 1}
    with pytest.raises(LLMServerError):
        client.chat("s", "u")
    assert client.last_usage is None  # không mang token của lần gọi trước sang


class _ScriptedLLM:
    """LLM giả có ``last_usage`` như client thật; chèn đúng [S i] của nguồn chứa '06 tháng'."""

    name = "scripted"

    def __init__(self, template: str, usage: dict | None):
        self.template = template
        self.usage = usage
        self.last_usage = None

    def chat(self, system: str, user: str) -> str:
        self.last_usage = None if self.usage is None else dict(self.usage)
        blocks = re.split(r"(?=\[S\d+\])", user)
        idx = next(
            (re.match(r"\[S(\d+)\]", b).group(1) for b in blocks if b.startswith("[S") and "06 tháng" in b),
            "1",
        )
        return self.template.replace("{i}", idx)


GOOD = "Lao động nữ được nghỉ thai sản trước và sau khi sinh con là 06 tháng [S{i}]."
WRONG = "Lao động nữ được nghỉ thai sản 12 tháng [S{i}]."


def test_answer_ghi_token_ke_ca_khi_claim_guard_loai(mini_rag):
    settings, index = mini_rag
    answerer = RAGAnswerer(settings, index=index)
    answerer.llm = _ScriptedLLM(GOOD, {"prompt_tokens": 900, "completion_tokens": 40})
    ok = answerer.ask(QUESTION)
    assert ok.llm_used and ok.llm_usage == {"prompt_tokens": 900, "completion_tokens": 40}
    assert ok.to_dict()["llm_usage"] == {"prompt_tokens": 900, "completion_tokens": 40}

    answerer.llm = _ScriptedLLM(WRONG, {"prompt_tokens": 800, "completion_tokens": 20})
    rejected = answerer.ask(QUESTION)
    # Câu bị guard loại vẫn đã tốn token → vẫn được ghi.
    assert rejected.llm_fallback and rejected.claim_guard == "fallback"
    assert rejected.llm_usage == {"prompt_tokens": 800, "completion_tokens": 20}


def test_extractive_khong_co_token(mini_rag):
    settings, index = mini_rag
    ans = RAGAnswerer(settings, index=index).ask(QUESTION)
    assert ans.llm_usage is None and ans.to_dict()["llm_usage"] is None


def test_bao_cao_eval_tong_hop_token(mini_rag):
    settings, index = mini_rag
    ev = Evaluator(settings, index=index)
    ev.answerer.llm = _ScriptedLLM(GOOD, {"prompt_tokens": 1000, "completion_tokens": 50})
    rows = [{"id": f"q{i}", "question": QUESTION, "doc_id": index.docs[0].doc_id,
             "gold_articles": ["1"], "answer_contains": ["06 tháng"]} for i in range(3)]
    report = ev.evaluate(rows, progress=False)
    tokens = report["generation"]["llm_tokens"]
    assert tokens == {"n_calls": 3, "n_calls_without_usage": 0, "prompt_total": 3000,
                      "completion_total": 150, "prompt_mean": 1000.0, "completion_mean": 50.0}
    assert report["per_question"][0]["llm_usage"] == {"prompt_tokens": 1000, "completion_tokens": 50}


def test_bao_cao_dem_lan_goi_khong_co_usage(mini_rag):
    settings, index = mini_rag
    ev = Evaluator(settings, index=index)
    ev.answerer.llm = _ScriptedLLM(GOOD, None)
    rows = [{"id": "q1", "question": QUESTION, "doc_id": index.docs[0].doc_id,
             "gold_articles": ["1"], "answer_contains": ["06 tháng"]}]
    tokens = ev.evaluate(rows, progress=False)["generation"]["llm_tokens"]
    assert tokens["n_calls"] == 0 and tokens["prompt_total"] == 0
    assert tokens["n_calls_without_usage"] == 1  # đã gọi LLM nhưng không đo được token

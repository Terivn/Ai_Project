# -*- coding: utf-8 -*-
"""Đo latency HTTP thật cho checklist #14; ghi docs/demo/api_evidence.json."""
from __future__ import annotations

import json
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
BASE = "http://127.0.0.1:8765"
QUESTION = "Người lao động làm việc đủ 12 tháng được nghỉ hằng năm bao nhiêu ngày?"


def timed(method: str, path: str, **kwargs) -> tuple[float, dict]:
    t0 = time.perf_counter()
    resp = requests.request(method, BASE + path, timeout=120, **kwargs)
    ms = (time.perf_counter() - t0) * 1000
    resp.raise_for_status()
    return ms, resp.json()


def summary(values: list[float]) -> dict:
    ordered = sorted(values)
    def pct(p: float) -> float:
        return ordered[min(len(ordered) - 1, round(p * (len(ordered) - 1)))]
    return {
        "n": len(values),
        "mean_ms": round(statistics.fmean(values), 2),
        "p50_ms": round(pct(0.50), 2),
        "p95_ms": round(pct(0.95), 2),
        "min_ms": round(min(values), 2),
        "max_ms": round(max(values), 2),
    }


health = requests.get(BASE + "/health", timeout=120).json()
commit = subprocess.check_output(
    ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
).strip()

first_ms, first = timed("POST", "/ask", json={"question": QUESTION})
warm_ask, offline, search = [], [], []
asks, offs, searches = [], [], []
for _ in range(20):
    ms, body = timed("POST", "/ask", json={"question": QUESTION})
    warm_ask.append(ms)
    asks.append(body)
for _ in range(10):
    ms, body = timed("POST", "/ask?offline=1", json={"question": QUESTION})
    offline.append(ms)
    offs.append(body)
for _ in range(5):
    ms, body = timed("GET", "/search", params={"q": QUESTION})
    search.append(ms)
    searches.append(body)

evidence = {
    "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "git_commit": commit,
    "branch": subprocess.check_output(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True
    ).strip(),
    "base_url": BASE,
    "transport": "HTTP thật (uvicorn, requests); không phải TestClient",
    "config_from_health": {
        key: health.get(key)
        for key in (
            "version",
            "index_version",
            "embedder",
            "llm_provider",
            "mode",
            "llm_status",
            "documents",
            "chunks",
            "parents",
            "index_manifest",
        )
    },
    "question": QUESTION,
    "first_ask_after_health": {
        "latency_ms": round(first_ms, 2),
        "mode": first["mode"],
        "llm_fallback": first["llm_fallback"],
        "citations": len(first["citations"]),
    },
    "warm_ask": {**summary(warm_ask), "raw_ms": [round(x, 2) for x in warm_ask]},
    "offline_ask": {**summary(offline), "raw_ms": [round(x, 2) for x in offline]},
    "search": {**summary(search), "raw_ms": [round(x, 2) for x in search]},
    "contracts": {
        "warm_modes": sorted({a["mode"] for a in asks}),
        "warm_all_have_citations": all(a["citations"] for a in asks),
        "offline_modes": sorted({a["mode"] for a in offs}),
        "offline_fallback_false": all(a["llm_fallback"] is False for a in offs),
        "offline_all_have_citations": all(a["citations"] for a in offs),
        "search_nonempty": all(s["results"] for s in searches),
        "debug_retrieved_text_present": all(
            a["debug"]["retrieved"] and a["debug"]["retrieved"][0]["text"]
            for a in asks
        ),
    },
}
out = ROOT / "docs" / "demo" / "api_evidence.json"
out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(evidence, ensure_ascii=False, indent=2))

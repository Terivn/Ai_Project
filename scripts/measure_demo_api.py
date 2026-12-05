# -*- coding: utf-8 -*-
"""Đo latency HTTP thật cho checklist #14; ghi docs/demo/api_evidence.json.

Chế độ ``--cold`` tự spawn một server mới, chờ cổng TCP mở (startup/prewarm
xong) rồi gửi ``/ask`` **trước** mọi lần gọi ``/health`` — đúng phép đo cold
start mà issue #14 yêu cầu. Chế độ mặc định đo trên server đang chạy.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PORT = 8765
QUESTION = "Người lao động làm việc đủ 12 tháng được nghỉ hằng năm bao nhiêu ngày?"


def timed(base: str, method: str, path: str, **kwargs) -> tuple[float, dict]:
    t0 = time.perf_counter()
    resp = requests.request(method, base + path, timeout=120, **kwargs)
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


def _port_free(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return False
    except OSError:
        return True


def _wait_port(port: int, timeout: float) -> float:
    """Chờ TCP mở; uvicorn chỉ bind sau khi lifespan/prewarm hoàn tất."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return (time.perf_counter() - t0) * 1000
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f"Server không mở cổng {port} sau {timeout:.0f} giây")


def _spawn_server(port: int, startup_timeout: float):
    if not _port_free(port):
        raise SystemExit(f"Cổng {port} đang bận; chọn --port khác.")
    log = tempfile.NamedTemporaryFile(
        prefix="legal_rag_serve_", suffix=".log", delete=False, mode="w+", encoding="utf-8"
    )
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "legal_rag",
            "serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=ROOT,
        stdout=log,
        stderr=subprocess.STDOUT,
        env=env,
    )
    try:
        ready_ms = _wait_port(port, startup_timeout)
    except Exception:
        proc.terminate()
        log.flush()
        log.seek(0)
        raise SystemExit("Server không sẵn sàng:\n" + log.read()[-4000:])
    return proc, log, ready_ms


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--cold",
        action="store_true",
        help="spawn server mới và đo /ask đầu tiên trước khi gọi /health",
    )
    parser.add_argument("--startup-timeout", type=float, default=180.0)
    parser.add_argument(
        "--out", default=str(ROOT / "docs" / "demo" / "api_evidence.json")
    )
    args = parser.parse_args()

    proc = log = None
    ready_ms = None
    try:
        if args.cold:
            proc, log, ready_ms = _spawn_server(args.port, args.startup_timeout)
            base = f"http://127.0.0.1:{args.port}"
        else:
            base = (args.base_url or f"http://127.0.0.1:{args.port}").rstrip("/")

        # COLD: /ask đầu tiên trước /health để không kích hoạt lazy load.
        cold_ms, cold = timed(base, "POST", "/ask", json={"question": QUESTION})
        health = requests.get(base + "/health", timeout=120).json()

        first_ms, first = timed(base, "POST", "/ask", json={"question": QUESTION})
        warm_ask, offline, search = [], [], []
        asks, offs, searches = [], [], []
        for _ in range(20):
            ms, body = timed(base, "POST", "/ask", json={"question": QUESTION})
            warm_ask.append(ms)
            asks.append(body)
        for _ in range(10):
            ms, body = timed(base, "POST", "/ask?offline=1", json={"question": QUESTION})
            offline.append(ms)
            offs.append(body)
        for _ in range(5):
            ms, body = timed(base, "GET", "/search", params={"q": QUESTION})
            search.append(ms)
            searches.append(body)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        if log is not None:
            log.close()

    script_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    evidence = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": "cold" if args.cold else "warm",
        "script_git_commit": script_commit,
        "server_git_commit": health.get("git_commit", ""),
        "branch": subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "base_url": base,
        "transport": "HTTP thật (uvicorn, requests); không phải TestClient",
        "server_ready_ms": round(ready_ms, 2) if ready_ms is not None else None,
        "config_from_health": {
            key: health.get(key)
            for key in (
                "version",
                "git_commit",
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
        "cold_start_ask_without_health": {
            "latency_ms": round(cold_ms, 2),
            "status": 200,
            "mode": cold["mode"],
            "llm_fallback": cold["llm_fallback"],
            "citations": len(cold["citations"]),
        },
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
    out = Path(args.out)
    out.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(evidence, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

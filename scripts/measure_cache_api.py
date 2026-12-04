# -*- coding: utf-8 -*-
"""Đo cache miss/hit qua HTTP thật cho #20 (A5); ghi docs/demo/cache_evidence.json.

Script spawn server mới, chờ TCP mở (prewarm xong), rồi:
  * gửi các câu hỏi **khác nhau** để đo cache miss;
  * lặp lại một câu để đo cache hit;
  * kiểm tra cờ ``cached`` và ``cache_age_ms`` trong response.

Không dùng số cache hit để chứng minh cold-start A3.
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
DEFAULT_PORT = 8773
QUESTIONS_PATH = ROOT / "data" / "eval" / "demo_questions.jsonl"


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
        "raw_ms": [round(x, 2) for x in values],
    }


def timed_ask(base: str, question: str) -> tuple[float, dict]:
    t0 = time.perf_counter()
    resp = requests.post(
        base + "/ask", json={"question": question}, timeout=180
    )
    ms = (time.perf_counter() - t0) * 1000
    resp.raise_for_status()
    return ms, resp.json()


def _port_free(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return False
    except OSError:
        return True


def _wait_port(port: int, timeout: float) -> float:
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
        prefix="legal_rag_cache_",
        suffix=".log",
        delete=False,
        mode="w+",
        encoding="utf-8",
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


def _load_questions(limit: int) -> list[str]:
    rows = []
    with QUESTIONS_PATH.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("answerable", True) and row.get("question"):
                rows.append(row["question"])
    if len(rows) < limit:
        raise SystemExit(f"Cần {limit} câu hỏi, chỉ có {len(rows)}")
    return rows[:limit]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--startup-timeout", type=float, default=240.0)
    parser.add_argument("--miss-count", type=int, default=8)
    parser.add_argument("--hit-count", type=int, default=10)
    parser.add_argument(
        "--out", default=str(ROOT / "docs" / "demo" / "cache_evidence.json")
    )
    args = parser.parse_args()

    questions = _load_questions(args.miss_count)
    proc = log = None
    ready_ms = None
    try:
        proc, log, ready_ms = _spawn_server(args.port, args.startup_timeout)
        base = f"http://127.0.0.1:{args.port}"
        health = requests.get(base + "/health", timeout=60).json()
        cache_cfg = health.get("cache", {})

        miss_ms: list[float] = []
        miss_bodies: list[dict] = []
        for question in questions:
            ms, body = timed_ask(base, question)
            miss_ms.append(ms)
            miss_bodies.append(body)

        hit_question = questions[0]
        hit_ms: list[float] = []
        hit_bodies: list[dict] = []
        for _ in range(args.hit_count):
            ms, body = timed_ask(base, hit_question)
            hit_ms.append(ms)
            hit_bodies.append(body)

        health_after = requests.get(base + "/health", timeout=60).json()
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        if log is not None:
            log.close()

    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    evidence = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": "http-cache-miss-hit",
        "script_git_commit": commit,
        "server_git_commit": health.get("git_commit", ""),
        "branch": subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "base_url": base,
        "transport": "HTTP thật (uvicorn, requests); không phải TestClient",
        "server_ready_ms": round(ready_ms, 2) if ready_ms is not None else None,
        "index_version": health.get("index_version"),
        "cache_config": cache_cfg,
        "rate_limit_config": health.get("rate_limit"),
        "cache_size_after": health_after.get("cache", {}).get("size"),
        "miss_questions": questions,
        "hit_question": hit_question,
        "cache_miss": summary(miss_ms),
        "cache_hit": summary(hit_ms),
        "contracts": {
            "miss_all_cached_false": all(b.get("cached") is False for b in miss_bodies),
            "hit_all_cached_true": all(b.get("cached") is True for b in hit_bodies),
            "hit_all_have_cache_age": all(
                isinstance(b.get("cache_age_ms"), (int, float)) for b in hit_bodies
            ),
            "hit_latency_ms_la_thoi_gian_sinh_goc": all(
                b.get("latency_ms") == miss_bodies[0].get("latency_ms")
                for b in hit_bodies
            ),
            "miss_all_have_answer": all(b.get("answer") for b in miss_bodies),
        },
        "note": (
            "cache_hit.latency_ms là thời gian sinh gốc trong payload; "
            "cache_hit_ms là wall time HTTP thật của request hit. "
            "Không dùng số hit để chứng minh cold-start A3."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(evidence, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

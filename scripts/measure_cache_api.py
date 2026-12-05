# -*- coding: utf-8 -*-
"""Đo cache miss/hit qua HTTP thật cho #20 (A5).

Script spawn server mới, chờ TCP mở (prewarm xong), rồi:
  * gửi các câu hỏi **khác nhau** để đo cache miss;
  * lặp lại một câu để đo cache hit;
  * kiểm tra cờ ``cached`` và ``cache_age_ms`` trong response.

Mặc định dùng bộ demo chính thức B4 (#30) tại
``data/eval/demo_questions.jsonl``; có thể chỉ định ``--questions`` khác.
Mỗi run mới ghi vào ``docs/demo/cache_runs/<UTC timestamp>/cache_evidence.json``
để không ghi đè bằng chứng cũ. Nếu contract miss/hit không đạt, script ghi
artifact chẩn đoán rồi thoát mã khác 0.

Không dùng số cache hit để chứng minh cold-start A3.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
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
DEFAULT_QUESTIONS = ROOT / "data" / "eval" / "demo_questions.jsonl"
DEFAULT_OUTPUT_DIR = ROOT / "docs" / "demo" / "cache_runs"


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


def _load_questions(path: Path, limit: int) -> list[dict]:
    """Đọc và kiểm tra bộ câu hỏi **trước khi spawn server**.

    Chỉ dùng câu ``answerable`` có nội dung; nếu file thiếu hoặc không đủ câu
    thì báo lỗi rõ ràng, không chạy benchmark với dữ liệu không xác định.
    """
    if not path.exists():
        raise SystemExit(
            f"Không tìm thấy bộ câu hỏi: {path}. "
            "Dùng --questions trỏ tới bộ B4 chính thức (#30) hoặc dataset đã chốt."
        )
    rows: list[dict] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("answerable", True) and row.get("question"):
                rows.append(row)
    if len(rows) < limit:
        raise SystemExit(
            f"Cần {limit} câu hỏi trả lời được trong {path}, chỉ có {len(rows)}"
        )
    return rows[:limit]


def _resolve_out(out: str | None) -> Path:
    """Chọn output mới; không bao giờ ghi đè artifact cũ.

    Mặc định dùng thư mục run theo UTC timestamp. Nếu người dùng chỉ định
    ``--out`` mà file đã tồn tại, dừng **trước khi spawn server/benchmark**.
    """
    if out:
        path = Path(out)
        if path.exists():
            raise SystemExit(
                f"Output đã tồn tại: {path}. Chọn --out mới hoặc bỏ --out "
                "để dùng thư mục run theo timestamp."
            )
        return path
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = DEFAULT_OUTPUT_DIR / stamp / "cache_evidence.json"
    if path.exists():
        raise SystemExit(
            f"Output run mới đã tồn tại: {path}. Chờ sang giây tiếp theo "
            "hoặc chỉ định --out khác."
        )
    return path


def _questions_meta(path: Path, rows: list[dict]) -> dict:
    return {
        "path": path.relative_to(ROOT).as_posix()
        if path.is_relative_to(ROOT)
        else str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "n_questions": len(rows),
        "ids": [str(row.get("id", "")) for row in rows],
        "questions": [str(row["question"]) for row in rows],
    }


def _git_info() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.check_output(
                ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except Exception:  # pragma: no cover - môi trường không có git
            return ""

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(run("status", "--porcelain")),
    }


def _evaluate_contracts(
    miss_bodies: list[dict], hit_bodies: list[dict]
) -> tuple[dict, bool]:
    """Kiểm tra contract cache; trả ``(contracts, passed)``.

    Tách khỏi phần HTTP để test được không cần server/LLM.
    """
    expected_latency = miss_bodies[0].get("latency_ms") if miss_bodies else None
    contracts = {
        "miss_all_cached_false": all(
            body.get("cached") is False for body in miss_bodies
        ),
        "hit_all_cached_true": all(
            body.get("cached") is True for body in hit_bodies
        ),
        "hit_all_have_cache_age": all(
            isinstance(body.get("cache_age_ms"), (int, float))
            and body.get("cache_age_ms") >= 0
            for body in hit_bodies
        ),
        "hit_latency_ms_la_thoi_gian_sinh_goc": (
            expected_latency is not None
            and all(
                body.get("latency_ms") == expected_latency
                for body in hit_bodies
            )
        ),
        "miss_all_have_answer": all(
            bool(body.get("answer")) for body in miss_bodies
        ),
    }
    return contracts, all(contracts.values())


def _effective_config(health: dict) -> dict:
    """Cấu hình hiệu lực đọc từ ``/health`` (không gọi LLM)."""
    return {
        "status": health.get("status"),
        "mode": health.get("mode"),
        "llm_provider": health.get("llm_provider"),
        "configured_provider": health.get("configured_provider"),
        "llm_status": health.get("llm_status"),
        "llm_verified": health.get("llm_verified"),
        "embedder": health.get("embedder"),
        "index_version": health.get("index_version"),
        "index_manifest": health.get("index_manifest", {}),
        "chunks": health.get("chunks"),
        "documents": health.get("documents"),
        "parents": health.get("parents"),
        "cache": health.get("cache", {}),
        "rate_limit": health.get("rate_limit", {}),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--startup-timeout", type=float, default=240.0)
    parser.add_argument("--miss-count", type=int, default=8)
    parser.add_argument("--hit-count", type=int, default=10)
    parser.add_argument(
        "--questions",
        default=None,
        help=(
            "Bộ câu hỏi JSONL; mặc định data/eval/demo_questions.jsonl "
            "của B4 (#30)"
        ),
    )
    parser.add_argument(
        "--out",
        default=None,
        help=(
            "Đường dẫn artifact mới; mặc định "
            "docs/demo/cache_runs/<UTC timestamp>/cache_evidence.json"
        ),
    )
    parser.add_argument("--run-label", default="")
    args = parser.parse_args()

    # Preflight trước khi spawn server: dữ liệu, output, cổng.
    questions_path = (
        Path(args.questions) if args.questions else DEFAULT_QUESTIONS
    )
    rows = _load_questions(questions_path, args.miss_count)
    questions = [str(row["question"]) for row in rows]
    out = _resolve_out(args.out)
    if not _port_free(args.port):
        raise SystemExit(f"Cổng {args.port} đang bận; chọn --port khác.")

    proc = log = None
    ready_ms = None
    try:
        proc, log, ready_ms = _spawn_server(args.port, args.startup_timeout)
        base = f"http://127.0.0.1:{args.port}"
        health = requests.get(base + "/health", timeout=60).json()
        if health.get("status") != "ok" or not health.get("index_ready"):
            raise SystemExit(
                "Server chưa sẵn sàng (health không ok/index_ready): "
                + json.dumps(health, ensure_ascii=False)[:1000]
            )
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

    contracts, passed = _evaluate_contracts(miss_bodies, hit_bodies)
    evidence = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_label": args.run_label,
        "mode": "http-cache-miss-hit",
        "git": _git_info(),
        "server_git_commit": health.get("git_commit", ""),
        "base_url": base,
        "transport": "HTTP thật (uvicorn, requests); không phải TestClient",
        "server_ready_ms": round(ready_ms, 2) if ready_ms is not None else None,
        "dataset": _questions_meta(questions_path, rows),
        "effective_config": _effective_config(health),
        "cache_config": cache_cfg,
        "cache_size_after": health_after.get("cache", {}).get("size"),
        "hit_question": hit_question,
        "cache_miss": summary(miss_ms),
        "cache_hit": summary(hit_ms),
        "contracts": contracts,
        "contracts_passed": passed,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cwd": str(ROOT),
        },
        "note": (
            "cache_hit.latency_ms là thời gian sinh gốc trong payload; "
            "cache_hit_ms là wall time HTTP thật của request hit. "
            "Không dùng số hit để chứng minh cold-start A3."
        ),
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise SystemExit(f"Output vừa bị tạo bởi process khác: {out}")
    out.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(evidence, ensure_ascii=False, indent=2))
    if not passed:
        print(
            "FAIL: contract cache miss/hit không đạt; artifact đã ghi để chẩn đoán.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

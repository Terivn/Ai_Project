# -*- coding: utf-8 -*-
"""Chạy ablation truy hồi trên bộ câu hỏi dev đóng băng (W1-A2).

Một lệnh tái lập toàn bộ bảng (luôn ghi vào thư mục run mới):

    python scripts/run_ablation.py --out-dir data/eval/ablation_runs/<UTC>

Script dùng **cùng một chỉ mục**, cùng ``k=10``, cùng warmup và cùng bộ
``data/eval/questions.jsonl`` cho mọi cấu hình. Run chính thức kiểm tra
dataset/split (30 câu: 25 trả lời được + 5 OOD) và index MiniLM tại
``data/index`` **trước khi nạp model**. Dataset/index khác chỉ chạy được với
``--allow-exploratory`` và artifact mang nhãn exploratory. Script không ghi đè
``ablation.json``/``ablation.md`` đã có; lịch sử ở ``data/eval/ablation.*``
được giữ nguyên.

Các cấu hình tối thiểu theo issue #13:

* BM25 + none
* BM25 + heuristic
* Dense + heuristic
* Hybrid + heuristic
* Hybrid + heuristic + article-level
* Hybrid + heuristic + expand_parent (tuỳ thời gian)
* Hybrid + heuristic + article-level + expand_parent (mặc định demo)

Lưu ý về thước đo:

* ``joint_proxy`` = ``hit@1`` **và** ``citation_precision >= 0.5`` **và**
  ``contains_all`` — chỉ là proxy, không phải "đúng tuyệt đối".
* ``joint_strict`` = ``full_recall@k == 1.0`` **và** ``citation_recall``
  (tính lại theo tập Điều vàng, đã khử trùng) >= 0.5 với câu một Điều hoặc
  >= 1.0 với câu nhiều Điều **và** ``contains_all``. Chưa gồm
  ``claim_support`` vì C5 chưa có; khi C5/C2 xong cần chạy lại để khớp C6.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    try:  # console Windows mặc định cp1258 — buộc UTF-8 để in tiếng Việt.
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:  # pragma: no cover - console không hỗ trợ
        pass

from legal_rag.config import Settings, default_settings  # noqa: E402
from legal_rag.eval.metrics import (  # noqa: E402
    article_key,
    full_recall_at_k,
    hit_at_1,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from legal_rag.eval.runner import Evaluator, load_questions  # noqa: E402


ABLATION_K = 10
OFFICIAL_DATASET = "questions.jsonl"
OFFICIAL_DATASET_SHA256 = "f2dbc8c6cf6c37c8e276d9e2fa06224e118d73868d861b20c4a6303e66f05522"
OFFICIAL_N_QUESTIONS = 30
OFFICIAL_N_ANSWERABLE = 25
OFFICIAL_N_UNANSWERABLE = 5
OFFICIAL_INDEX_N_CHUNKS = 3281
OFFICIAL_INDEX_EMBEDDER = "st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
OFFICIAL_INDEX_MANIFEST_SHA256 = "61473b7101fda679ca1694f099957e5f03b0019f6ae6b62a49ff29f778f80ebc"


class ProtocolError(RuntimeError):
    """Run không đúng protocol A2 chính thức và chưa được phép exploratory."""


@dataclass(frozen=True)
class AblationConfig:
    id: str
    label: str
    method: str
    reranker: str
    article_ranking: bool
    expand_parent: bool


CONFIGS: tuple[AblationConfig, ...] = (
    AblationConfig("bm25-none", "BM25 + none", "bm25", "none", False, False),
    AblationConfig(
        "bm25-heuristic", "BM25 + heuristic", "bm25", "heuristic", False, False
    ),
    AblationConfig(
        "dense-heuristic", "Dense + heuristic", "dense", "heuristic", False, False
    ),
    AblationConfig(
        "hybrid-heuristic", "Hybrid + heuristic", "hybrid", "heuristic", False, False
    ),
    AblationConfig(
        "hybrid-heuristic-article",
        "Hybrid + heuristic + article-level",
        "hybrid",
        "heuristic",
        True,
        False,
    ),
    AblationConfig(
        "hybrid-heuristic-expand",
        "Hybrid + heuristic + expand_parent",
        "hybrid",
        "heuristic",
        False,
        True,
    ),
    AblationConfig(
        "hybrid-heuristic-article-expand",
        "Hybrid + heuristic + article-level + expand_parent (mặc định demo)",
        "hybrid",
        "heuristic",
        True,
        True,
    ),
)

ANSWERABLE_METRICS = (
    "recall",
    "full_recall",
    "mrr",
    "ndcg",
    "hit@1",
    "citation_precision",
    "citation_recall",
    "contains_all",
    "joint_proxy",
    "joint_strict",
    "answer_rate",
    "false_refusal_rate",
    "mean_confidence",
)


def _keys(items: list[dict]) -> list[tuple[str, str]]:
    return [article_key(str(i.get("doc_id", "")), str(i.get("article_no", ""))) for i in items]


def _citation_scores(
    citations: list[tuple[str, str]], gold: set[tuple[str, str]]
) -> tuple[float, float]:
    """Precision/recall đã khử trùng theo ``(doc_id, article_no)``.

    Định nghĩa này khớp với C2 (#16): recall = số Điều đúng / số Điều vàng,
    không phải "có ít nhất một trích dẫn đúng là 1.0".
    """
    unique = list(dict.fromkeys(citations))
    if not unique or not gold:
        return 0.0, 0.0
    correct = {c for c in unique if c in gold}
    return len(correct) / len(unique), len(correct) / len(gold)


def _summarise(report: dict, k: int) -> dict:
    """Tính lại thước đo từ ``per_question`` để có joint_proxy/joint_strict.

    Giữ cả tín hiệu end-to-end (``answer_rate``/``false_refusal_rate``,
    ``confidence``, ``evidence_sufficient``, ``answer_mode``) và câu OOD riêng.
    Không dùng ``refusal_accuracy`` của 5 câu OOD để suy ra chất lượng trả lời
    các câu có đáp án.
    """
    per_question = report["per_question"]
    rows: list[dict] = []
    ood_rows: list[dict] = []
    for row in per_question:
        row_common = {
            "id": row["id"],
            "category": row.get("category", ""),
            "confidence": float(row.get("confidence", 0.0)),
            "evidence_sufficient": bool(row.get("evidence_sufficient", True)),
            "answer_mode": str(row.get("answer_mode", "")),
            "latency_ms": float(row["latency_ms"]),
        }
        if not row["answerable"]:
            ood_rows.append(
                {
                    **row_common,
                    "answerable": False,
                    "refusal_correct": float(
                        row["metrics"].get("refusal_correct", 0.0)
                    ),
                    "retrieved": row.get("retrieved", []),
                    "citations": row.get("citations", []),
                }
            )
            continue
        gold = {
            article_key(row["doc_id"], str(a))
            for a in row["gold_articles"]
            if str(a).strip()
        }
        retrieved = _keys(row["retrieved"])
        citations = _keys(row["citations"])
        citation_precision, citation_recall = _citation_scores(citations, gold)
        full_recall = full_recall_at_k(retrieved, gold, k)
        hit1 = hit_at_1(retrieved, gold)
        contains_all = 1.0 if row["metrics"].get("contains_all", 0.0) >= 1.0 else 0.0
        joint_proxy = (
            1.0 if hit1 and citation_precision >= 0.5 and contains_all else 0.0
        )
        recall_threshold = 0.5 if len(gold) == 1 else 1.0
        joint_strict = (
            1.0
            if full_recall >= 1.0
            and citation_recall >= recall_threshold
            and contains_all
            else 0.0
        )
        unique_articles = len(set(retrieved))
        rows.append(
            {
                **row_common,
                "answerable": True,
                "doc_id": row["doc_id"],
                "gold_articles": row["gold_articles"],
                "retrieved": row.get("retrieved", []),
                "citations": row.get("citations", []),
                "answer": row.get("answer", ""),
                "warnings": row.get("warnings", []),
                "hit@1": hit1,
                "full_recall": full_recall,
                "recall": recall_at_k(retrieved, gold, k),
                "mrr": reciprocal_rank(retrieved, gold, k),
                "ndcg": ndcg_at_k(retrieved, gold, k),
                "citation_precision": citation_precision,
                "citation_recall": citation_recall,
                "contains_all": contains_all,
                "joint_proxy": joint_proxy,
                "joint_strict": joint_strict,
                "unique_articles_in_top_k": unique_articles,
                "answer_rate": 1.0 if row_common["evidence_sufficient"] else 0.0,
                "false_refusal_rate": (
                    0.0 if row_common["evidence_sufficient"] else 1.0
                ),
                "mean_confidence": row_common["confidence"],
            }
        )

    def mean(name: str) -> float:
        values = [r[name] for r in rows]
        return sum(values) / len(values) if values else 0.0

    latencies = [float(row["latency_ms"]) for row in per_question]
    metrics = {name: round(mean(name), 4) for name in ANSWERABLE_METRICS}
    metrics["unique_articles_in_top_k"] = round(
        mean("unique_articles_in_top_k"), 4
    )
    false_refusals = sum(1 for row in rows if not row["evidence_sufficient"])
    return {
        "metrics": metrics,
        "latency_ms": {
            "p50": round(percentile(latencies, 0.50), 2),
            "p95": round(percentile(latencies, 0.95), 2),
        },
        "answer_count": len(rows) - false_refusals,
        "false_refusal_count": false_refusals,
        "refusal_accuracy": report["refusal"]["refusal_accuracy"],
        "correct_refusals": report["refusal"].get("correct_refusals"),
        "n_answerable": report["n_answerable"],
        "n_unanswerable": report["n_unanswerable"],
        "per_question": rows,
        "ood_questions": ood_rows,
    }


def _run_config(
    evaluator: Evaluator,
    questions: list[dict],
    config: AblationConfig,
    *,
    k: int,
    warmup: int,
) -> dict:
    settings = evaluator.settings
    # Các cờ này được đọc lại trong mỗi lần ``search`` nên chỉ cần gán trên
    # cùng một ``Settings``/``LegalIndex`` — bảo đảm dùng chung một chỉ mục.
    settings.article_ranking = config.article_ranking
    settings.expand_parent = config.expand_parent

    for row in questions[:warmup]:
        evaluator.answerer.ask(
            str(row.get("question", "")),
            top_k=k,
            method=config.method,
            reranker=config.reranker,
            expand_parent=config.expand_parent,
        )

    report = evaluator.evaluate(
        questions,
        k=k,
        progress=False,
        method=config.method,
        reranker=config.reranker,
        expand_parent=config.expand_parent,
    )
    summary = _summarise(report, k)
    return {
        "id": config.id,
        "label": config.label,
        "method": config.method,
        "reranker": config.reranker,
        "article_ranking": config.article_ranking,
        "expand_parent": config.expand_parent,
        **summary,
    }


def _choose(results: list[dict]) -> dict:
    """Chọn cấu hình theo joint_strict → joint_proxy → nDCG → MRR → Hit@1.

    Ưu tiên ``joint_strict`` vì đây là thước đo chặt nhất hiện có (đủ mọi Điều
    vàng, trích dẫn đủ, chứa đủ thông tin), rồi tới ``joint_proxy`` để không
    chọn cấu hình có retrieval đẹp nhưng câu trả lời/trích dẫn tệ hơn.
    """
    ordered = sorted(
        results,
        key=lambda r: (
            r["metrics"]["joint_strict"],
            r["metrics"]["joint_proxy"],
            r["metrics"]["ndcg"],
            r["metrics"]["mrr"],
            r["metrics"]["hit@1"],
        ),
        reverse=True,
    )
    best = ordered[0]
    tied = [
        r["id"]
        for r in ordered
        if r["metrics"]["joint_strict"] == best["metrics"]["joint_strict"]
        and r["metrics"]["joint_proxy"] == best["metrics"]["joint_proxy"]
        and r["metrics"]["ndcg"] == best["metrics"]["ndcg"]
    ]
    return {
        "id": best["id"],
        "label": best["label"],
        "status": "tentative_on_dev",
        "tie_break": tied,
        "rule": "joint_strict → joint_proxy → nDCG@10 → MRR@10 → Hit@1",
        "note": (
            "Chỉ là cấu hình tạm chọn trên dev; chênh lệch 1–2 câu chưa chứng "
            "minh ý nghĩa thống kê. Khoá cấu hình trước khi đánh giá held-out."
        ),
    }


def _paired_vs_baseline(results: list[dict]) -> list[dict]:
    """Đếm cặp câu tốt hơn/kém hơn so với Hybrid + heuristic.

    Chỉ báo khác biệt ghép cặp chính xác; chưa tự tạo CI/bootstrap để tránh
    lệch chuẩn với C2. Khi C2 (#34) vào, thay bằng khoảng tin cậy dùng chung.
    """
    baseline = next((r for r in results if r["id"] == "hybrid-heuristic"), None)
    if baseline is None:
        return []
    base_by_id = {row["id"]: row for row in baseline["per_question"]}
    paired: list[dict] = []
    for config in results:
        if config["id"] == baseline["id"]:
            continue
        row_by_id = {row["id"]: row for row in config["per_question"]}
        entry = {"id": config["id"], "label": config["label"]}
        for metric in ("joint_strict", "joint_proxy"):
            better, worse, same = [], [], []
            for qid, base_row in base_by_id.items():
                if qid not in row_by_id:
                    continue
                delta = row_by_id[qid][metric] - base_row[metric]
                if delta > 0:
                    better.append(qid)
                elif delta < 0:
                    worse.append(qid)
                else:
                    same.append(qid)
            entry[metric] = {
                "better": len(better),
                "worse": len(worse),
                "same": len(same),
                "better_ids": better,
                "worse_ids": worse,
            }
        paired.append(entry)
    return paired


def _fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def _to_markdown(payload: dict) -> str:
    k = payload["k"]
    results = payload["configs"]
    baseline = next((r for r in results if r["id"] == "hybrid-heuristic"), None)
    lines = [
        "# Ablation truy hồi — W1-A2",
        "",
        f"- Sinh lúc: {payload['generated_at']}",
        f"- Protocol: **{payload.get('protocol', 'unknown')}**; "
        f"git `{payload.get('git_commit', '')}`"
        f"{' (dirty)' if payload.get('git_dirty') else ''}",
        f"- Bộ câu hỏi: `{payload['questions']}` "
        f"(SHA256 `{payload.get('dataset', {}).get('sha256', '')[:16]}…`; "
        f"{payload['n_questions']} câu; {payload['n_answerable']} trả lời được, "
        f"{payload['n_unanswerable']} ngoài miền)",
        f"- Chỉ mục: {payload['index']['chunks']:,} chunk, "
        f"{payload['index']['documents']} văn bản, embedder `{payload['index']['embedder']}`; "
        f"manifest SHA256 `{payload['index'].get('manifest_sha256', '')[:16]}…`",
        f"- `k = {k}`, warmup = {payload['warmup']} câu mỗi cấu hình (không tính điểm)",
        "- Cùng một chỉ mục, cùng bộ câu hỏi và cùng tham số fusion cho mọi cấu hình.",
        "",
        "## Thước đo",
        "",
        "- `joint_proxy` = `hit@1` **và** `citation_precision >= 0.5` **và** `contains_all`.",
        "- `joint_strict` = `full_recall@k == 1.0` **và** `citation_recall` đã khử trùng "
        ">= 0.5 (câu một Điều) hoặc >= 1.0 (câu nhiều Điều) **và** `contains_all`.",
        "- Chưa có `claim_support` (C5) nên `joint_strict` chưa bao gồm claim-level; "
        "khi C2/C5 xong phải chạy lại để khớp số với C6.",
        "- `p50`/`p95` là độ trễ end-to-end của chế độ extractive (truy hồi + trích câu).",
        "- `Ans%` = tỷ lệ câu có đáp án được trả lời (evidence_sufficient); "
        "`FalseRef%` = tỷ lệ câu có đáp án bị từ chối sai. `UArt@10` = số Điều "
        "khác nhau trung bình trong ngân sách 10 phần tử truy hồi.",
        "",
        "## Kết quả",
        "",
        "| Cấu hình | R@10 | FullR@10 | MRR@10 | Hit@1 | nDCG@10 | joint_proxy | joint_strict | Ans% | FalseRef% | UArt@10 | p50 (ms) | p95 (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        m = row["metrics"]
        lines.append(
            f"| {row['label']} | {_fmt(m['recall'])} | {_fmt(m['full_recall'])} | "
            f"{_fmt(m['mrr'])} | {_fmt(m['hit@1'])} | {_fmt(m['ndcg'])} | "
            f"{_fmt(m['joint_proxy'])} | {_fmt(m['joint_strict'])} | "
            f"{_fmt(m['answer_rate'])} | {_fmt(m['false_refusal_rate'])} | "
            f"{_fmt(m['unique_articles_in_top_k'], 1)} | "
            f"{row['latency_ms']['p50']:.0f} | {row['latency_ms']['p95']:.0f} |"
        )
    lines += [
        "",
        "`Answer_rate`/confidence là kết quả end-to-end dưới **cùng confidence "
        "policy**, không phải phép đo đóng góp thuần túy của retriever. Cấu hình "
        "`BM25 + none` không có feature heuristic (coverage/phrase/title/bm25) nên "
        "confidence thường thấp hơn ngưỡng 0,60; `joint_* = 0` ở cấu hình đó có "
        "thể do từ chối, không phải retrieval sai. `refusal_accuracy` trên 5 câu "
        "OOD chỉ có nghĩa khi đọc kèm `false_refusal_rate`.",
    ]

    lines += ["", "## Nhận xét", ""]
    if baseline is not None:
        b = baseline["metrics"]
        for row in results:
            if row["id"] == "hybrid-heuristic":
                continue
            m = row["metrics"]
            delta = {
                key: m[key] - b[key]
                for key in ("recall", "full_recall", "mrr", "ndcg", "hit@1")
            }
            direction = "tăng" if delta["ndcg"] > 0 else ("giảm" if delta["ndcg"] < 0 else "không đổi")
            lines.append(
                f"- **{row['label']}** so với Hybrid + heuristic: nDCG {delta['ndcg']:+.3f}, "
                f"MRR {delta['mrr']:+.3f}, Hit@1 {delta['hit@1']:+.3f}, "
                f"FullR {delta['full_recall']:+.3f} → {direction}."
            )
        lines.append("")

    paired = payload.get("paired_vs_baseline", [])
    if paired:
        lines += [
            "## Khác biệt ghép cặp so với Hybrid + heuristic",
            "",
            "| Cấu hình | joint_strict tốt hơn / kém hơn / bằng | joint_proxy tốt hơn / kém hơn / bằng |",
            "|---|---:|---:|",
        ]
        for entry in paired:
            strict = entry["joint_strict"]
            proxy = entry["joint_proxy"]
            lines.append(
                f"| {entry['label']} | {strict['better']} / {strict['worse']} / "
                f"{strict['same']} | {proxy['better']} / {proxy['worse']} / "
                f"{proxy['same']} |"
            )
        lines += [
            "",
            "Đây là khác biệt ghép cặp chính xác trên 25 câu dev. Chưa báo "
            "CI/bootstrap trong script này để tránh tạo chuẩn thống kê cạnh tranh "
            "với C2 (#34); chênh lệch 1–2 câu **không** được coi là ý nghĩa thống kê.",
            "",
        ]

    chosen = payload.get("chosen")
    is_exploratory = (
        str(payload.get("protocol") or "official-dev-ablation") == "exploratory"
    )

    if chosen is None or is_exploratory:
        # R-01b: exploratory hoặc chosen=None → hiển thị mode, không dùng config chọn.
        chosen_row = next(r for r in results if r["id"] == "hybrid-heuristic")
        c = chosen_row["metrics"]
        chosen_lines = [
            "## Cấu hình chọn",
            "",
            f"**{chosen_row['label']}** — run **exploratory**, chỉ dùng để so sánh; "
            "không suy ra quyết định cấu hình default chính thức.",
            "",
            f"- joint_strict = {_fmt(c['joint_strict'])}, joint_proxy = {_fmt(c['joint_proxy'])}, "
            f"nDCG@10 = {_fmt(c['ndcg'])}, Hit@1 = {_fmt(c['hit@1'])}.",
            f"- p50/p95 = {chosen_row['latency_ms']['p50']:.0f} / "
            f"{chosen_row['latency_ms']['p95']:.0f} ms.",
            f"- Cấu hình demo (`top_k_final`) = {payload.get('demo_top_k', 'n/a')}; "
            f"bảng ablation đo ở `k = {k}`.",
            f"- Trạng thái: **exploratory** — không dùng để chọn cấu hình default chính thức.",
            "",
        ]
    else:
        chosen_row = next(r for r in results if r["id"] == chosen["id"])
        c = chosen_row["metrics"]
        chosen_lines = [
            "## Cấu hình chọn",
            "",
            f"**{chosen_row['label']}** — chọn theo quy tắc `{chosen['rule']}`.",
            "",
            f"- joint_strict = {_fmt(c['joint_strict'])}, joint_proxy = {_fmt(c['joint_proxy'])}, "
            f"nDCG@10 = {_fmt(c['ndcg'])}, Hit@1 = {_fmt(c['hit@1'])}.",
            f"- p50/p95 = {chosen_row['latency_ms']['p50']:.0f} / "
            f"{chosen_row['latency_ms']['p95']:.0f} ms.",
            f"- Cấu hình demo (`top_k_final`) = {payload.get('demo_top_k', 'n/a')}; "
            f"bảng ablation đo ở `k = {k}`.",
            f"- Trạng thái: **{chosen.get('status', 'tentative_on_dev')}** — "
            f"{chosen.get('note', '')}",
            "",
        ]
    lines += chosen_lines
    lines += [
        "- Bộ dev chỉ có 25 câu trả lời được; chênh lệch dưới ~0,04 có thể là nhiễu. "
        "Không tune trên tập test/OOD.",
        "- q20 **không nêu số Điều** và kết quả phụ thuộc cấu hình truy hồi. Chỉ "
        "kết luận direct lookup cho câu có `retrieval.direct_hit`/`answer_mode` "
        "tương ứng trong trace thực tế; không suy Điều vàng từ dataset.",
        "- Kết luận chỉ dừng ở mức proxy: chưa có claim-level citation guard (C5) và "
        "chưa có C2 nên citation recall được tính lại trong script.",
        "- Muốn tái lập: `python scripts/run_ablation.py "
        "--out-dir data/eval/ablation_runs/<UTC>` (không ghi đè run cũ).",
        "",
    ]
    return "\n".join(lines)


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:  # pragma: no cover - môi trường không có git
        return ""


def _git_full_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:  # pragma: no cover - môi trường không có git
        return ""


def _git_dirty() -> bool:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return bool(out.strip())
    except Exception:  # pragma: no cover - môi trường không có git
        return False


def _effective_settings() -> Settings:
    """Cấu hình hiệu lực chuẩn cho ablation W1-A2.

    Ablation mặc định chỉ đo truy hồi end-to-end bằng chế độ extractive; không
    được để biến môi trường ``LEGAL_RAG_LLM_PROVIDER`` thay đổi phương thức gọi
    LLM giữa các run mà vẫn ghi nhãn latency của extractive.
    """
    settings = default_settings()
    settings.llm_provider = "extractive"
    return settings


def _index_manifest_sha256(settings: Settings) -> str:
    path = settings.index_dir / "manifest.json"
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except Exception:
        return ""


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _output_paths(out_dir: Path) -> tuple[Path, Path]:
    return out_dir / "ablation.json", out_dir / "ablation.md"


def _preflight_output(out_dir: Path) -> None:
    """Từ chối ghi đè **trước khi** nạp model/chạy benchmark."""
    existing = [path for path in _output_paths(out_dir) if path.exists()]
    if existing:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(
            f"Output đã tồn tại tại {out_dir} ({names}); "
            "chọn --out-dir mới để không ghi đè bằng chứng."
        )


def _validate_official_protocol(
    settings: Settings,
    questions_path: Path,
    questions: list[dict],
) -> None:
    """Kiểm tra dataset/split/index identity trước khi nạp model.

    Run chính thức chỉ dùng bộ dev đóng băng ``questions.jsonl`` (30 câu:
    25 trả lời được + 5 OOD) và index MiniLM đang được repo chốt tại
    ``data/index``. Muốn thử dataset/index khác phải dùng
    ``--allow-exploratory`` và artifact sẽ mang nhãn exploratory.
    """
    errors: list[str] = []
    expected_questions = (settings.eval_dir / OFFICIAL_DATASET).resolve()
    if questions_path.resolve() != expected_questions:
        errors.append(
            f"dataset {questions_path} không phải bộ dev chính thức "
            f"{expected_questions}"
        )
    if len(questions) != OFFICIAL_N_QUESTIONS:
        errors.append(
            f"dataset có {len(questions)} câu, cần {OFFICIAL_N_QUESTIONS}"
        )
    n_answerable = sum(1 for q in questions if q.get("answerable", True))
    n_unanswerable = len(questions) - n_answerable
    if (n_answerable, n_unanswerable) != (
        OFFICIAL_N_ANSWERABLE,
        OFFICIAL_N_UNANSWERABLE,
    ):
        errors.append(
            f"split có {n_answerable} câu trả lời được / {n_unanswerable} OOD, "
            f"cần {OFFICIAL_N_ANSWERABLE}/{OFFICIAL_N_UNANSWERABLE}"
        )
    ids = [str(q.get("id", "")) for q in questions]
    if len(set(ids)) != len(ids) or any(not qid for qid in ids):
        errors.append("dataset có ID rỗng hoặc trùng")
    for row in questions:
        gold = [str(a) for a in (row.get("gold_articles") or []) if str(a).strip()]
        if row.get("answerable", True) and not gold:
            errors.append(f"{row.get('id')} trả lời được nhưng thiếu gold_articles")
        if not row.get("answerable", True) and gold:
            errors.append(f"{row.get('id')} OOD nhưng vẫn có gold_articles")

    expected_index = (settings.data_dir / "index").resolve()
    if settings.index_dir.resolve() != expected_index:
        errors.append(
            f"index {settings.index_dir} không phải index chính thức {expected_index}"
        )
    manifest = _read_json(settings.index_dir / "manifest.json")
    embed_meta = _read_json(settings.index_dir / "embeddings_meta.json")
    manifest_sig = str(manifest.get("embedder", ""))
    dense_sig = str(embed_meta.get("signature", ""))
    # R-01a (follow-up Vòng 5 của PR #28): xác nhận identity thực sự của bộ
    # dev đóng băng và index MiniLM đã được nhóm phê duyệt, không chỉ kiểm
    # cấu trúc dữ liệu. Dataset khác có cùng số câu/split vẫn bị bắt ở đây.
    if manifest_sig != OFFICIAL_INDEX_EMBEDDER:
        errors.append(
            "index không dùng đúng SentenceTransformer/MiniLM đã phê duyệt "
            f"(embedder={manifest_sig or 'thiếu'}, cần {OFFICIAL_INDEX_EMBEDDER})"
        )
    if dense_sig != manifest_sig:
        errors.append(
            "signature dense không khớp manifest "
            f"({dense_sig or 'thiếu'} != {manifest_sig or 'thiếu'})"
        )
    if int(manifest.get("n_chunks", 0) or 0) <= 0:
        errors.append("manifest index thiếu n_chunks")
    if int(manifest.get("n_chunks", 0) or 0) != int(embed_meta.get("n", 0) or 0):
        errors.append(
            "số vector trong embeddings_meta.json không khớp manifest.n_chunks"
        )
    # R-01a (follow-up Vòng 2/3 của PR #28): xác nhận identity thực sự của bộ
    # dev đóng băng và index MiniLM đã được nhóm phê duyệt, không chỉ kiểm
    # cấu trúc dữ liệu. Dataset khác có cùng số câu/split vẫn bị bắt ở đây.
    # R-01a (Vòng 6): xác thực manifest SHA256 của index – đảm bảo snapshot index
    # không bị thay đổi sau khi được phê duyệt.
    manifest_sha256 = hashlib.sha256(
        (settings.index_dir / "manifest.json").read_bytes()
    ).hexdigest()
    if manifest_sha256 != OFFICIAL_INDEX_MANIFEST_SHA256:
        errors.append(
            f"manifest index SHA256 {manifest_sha256} không khớp bộ dev "
            f"chính thức {OFFICIAL_INDEX_MANIFEST_SHA256}"
        )
    dataset_sha256 = hashlib.sha256(questions_path.read_bytes()).hexdigest()
    if dataset_sha256 != OFFICIAL_DATASET_SHA256:
        errors.append(
            f"dataset {questions_path} SHA256 {dataset_sha256} không khớp bộ dev "
            f"chính thức {OFFICIAL_DATASET} ({OFFICIAL_DATASET_SHA256})"
        )
    if int(manifest.get("n_chunks", 0) or 0) != OFFICIAL_INDEX_N_CHUNKS:
        errors.append(
            f"index có {manifest.get('n_chunks')} chunk, cần {OFFICIAL_INDEX_N_CHUNKS} "
            "(index MiniLM đóng băng của ablation W1-A2)"
        )
    if errors:
        raise ProtocolError(
            "Run không đúng protocol A2 chính thức:\n- " + "\n- ".join(errors)
        )


def _validate_loaded_index(settings: Settings, evaluator: Evaluator) -> None:
    manifest = _read_json(settings.index_dir / "manifest.json")
    expected_sig = str(manifest.get("embedder", ""))
    dense = evaluator.index.dense
    if dense is None:
        raise ProtocolError("Dense index không khả dụng — không chạy official run.")
    if str(getattr(dense, "signature", "")) != expected_sig:
        raise ProtocolError(
            "Dense signature sau khi nạp không khớp manifest "
            f"({getattr(dense, 'signature', '')} != {expected_sig})"
        )
    if not str(getattr(evaluator.index.embedder, "name", "")).startswith("st-"):
        raise ProtocolError(
            "Embedder thực tế không phải SentenceTransformer: "
            f"{getattr(evaluator.index.embedder, 'name', '')}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ablation truy hồi W1-A2")
    parser.add_argument(
        "--questions",
        default=None,
        help="Bộ câu hỏi JSONL (mặc định data/eval/questions.jsonl)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=3,
        help="Số câu chạy trước mỗi cấu hình để làm nóng (không tính điểm)",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Thư mục run mới; bắt buộc không được trùng ablation.json/md cũ",
    )
    parser.add_argument(
        "--allow-exploratory",
        action="store_true",
        help=(
            "Cho phép dataset/index ngoài protocol A2; artifact sẽ ghi "
            "protocol=exploratory và không được dùng làm bảng chính thức."
        ),
    )
    args = parser.parse_args(argv)

    k = ABLATION_K
    settings = _effective_settings()
    questions_path = Path(args.questions) if args.questions else settings.eval_dir / "questions.jsonl"
    if not questions_path.exists():
        print(f"Không tìm thấy bộ câu hỏi: {questions_path}", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir) if args.out_dir else settings.eval_dir
    try:
        _preflight_output(out_dir)
        questions = load_questions(questions_path)
        if not args.allow_exploratory:
            _validate_official_protocol(settings, questions_path, questions)
    except FileExistsError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except ProtocolError as exc:
        print(str(exc), file=sys.stderr)
        print(
            "Dùng --allow-exploratory nếu đây là thí nghiệm phụ, "
            "không phải bảng ablation chính thức.",
            file=sys.stderr,
        )
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"• Nạp chỉ mục {settings.index_dir} …")
    evaluator = Evaluator(settings)
    try:
        if not args.allow_exploratory:
            _validate_loaded_index(settings, evaluator)
    except ProtocolError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if evaluator.index.dense is None:
        print(
            "Không có dense index — bỏ cấu hình Dense/Hybrid. "
            "Chạy `python -m legal_rag build-index` trước.",
            file=sys.stderr,
        )
        return 2

    results: list[dict] = []
    for config in CONFIGS:
        print(f"• {config.label} …", flush=True)
        results.append(
            _run_config(
                evaluator,
                questions,
                config,
                k=k,
                warmup=max(0, args.warmup),
            )
        )
        row = results[-1]
        m = row["metrics"]
        print(
            f"  R@{k}={m['recall']:.3f} MRR={m['mrr']:.3f} "
            f"Hit@1={m['hit@1']:.3f} nDCG={m['ndcg']:.3f} "
            f"joint_proxy={m['joint_proxy']:.3f} joint_strict={m['joint_strict']:.3f}"
        )

    payload = {
        "generated_by": "scripts/run_ablation.py",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_full_commit(),
        "git_dirty": _git_dirty(),
        "protocol": "exploratory" if args.allow_exploratory else "official-dev-ablation",
        "split": {
            "name": "exploratory" if args.allow_exploratory else "frozen-dev",
            "n_questions": len(questions),
            "n_answerable": sum(1 for q in questions if q.get("answerable", True)),
            "n_unanswerable": sum(1 for q in questions if not q.get("answerable", True)),
        },
        "questions": questions_path.relative_to(ROOT).as_posix()
        if questions_path.is_relative_to(ROOT)
        else str(questions_path),
        "dataset": {
            "path": questions_path.relative_to(ROOT).as_posix()
            if questions_path.is_relative_to(ROOT)
            else str(questions_path),
            "sha256": hashlib.sha256(questions_path.read_bytes()).hexdigest(),
            "n_questions": len(questions),
        },
        "k": k,
        "warmup": max(0, args.warmup),
        "n_questions": len(questions),
        "n_answerable": sum(1 for q in questions if q.get("answerable", True)),
        "n_unanswerable": sum(1 for q in questions if not q.get("answerable", True)),
        "index": {
            **evaluator.index.stats(),
            "manifest_sha256": _index_manifest_sha256(settings),
        },
        "effective_settings": {
            "embedder": evaluator.settings.embedder,
            "reranker": evaluator.settings.reranker,
            "llm_provider": evaluator.settings.llm_provider,
            "llm_model": evaluator.settings.llm_model,
            "llm_base_url": evaluator.settings.llm_base_url,
            "min_confidence": evaluator.settings.min_confidence,
            "fusion": evaluator.settings.fusion,
            "top_k_final": evaluator.settings.top_k_final,
            "article_ranking": evaluator.settings.article_ranking,
            "expand_parent": evaluator.settings.expand_parent,
            "allow_soft_filter": evaluator.settings.allow_soft_filter,
            "query_expansion": evaluator.settings.query_expansion,
        },
        "demo_top_k": evaluator.settings.top_k_final,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cwd": str(ROOT),
            "cache_state": "cold mỗi process; latency gồm warmup trước khi đo",
        },
        "configs": results,
        "chosen": _choose(results) if not args.allow_exploratory else None,
        "paired_vs_baseline": _paired_vs_baseline(results),
        "notes": {
            "joint_proxy": "hit@1 AND citation_precision>=0.5 AND contains_all",
            "joint_strict": (
                "full_recall@k==1.0 AND citation_recall (dedup, "
                ">=0.5 nếu 1 Điều vàng hoặc >=1.0 nếu nhiều Điều) AND contains_all"
            ),
            "claim_support": "chưa có (C5); phải chạy lại khi C5/C2 xong",
        },
    }

    json_path, md_path = _output_paths(out_dir)
    _preflight_output(out_dir)
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md_path.write_text(_to_markdown(payload), encoding="utf-8")

    print()
    chosen_val = payload.get("chosen")
    if chosen_val is None:
        chosen_label = "exploratory (chọn None)"
    else:
        chosen_label = chosen_val.get("label", "không có label")
    print(f"✓ Chọn: {chosen_label}")
    print(f"✓ Đã ghi: {json_path}")
    print(f"✓ Đã ghi: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

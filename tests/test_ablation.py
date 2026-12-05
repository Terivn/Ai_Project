# -*- coding: utf-8 -*-
"""Test cho script ablation W1-A2 (#13)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import run_ablation as ablation  # noqa: E402
from legal_rag.config import Settings  # noqa: E402


def _report(per_question: list[dict], *, answerable: int, unanswerable: int = 0) -> dict:
    return {
        "per_question": per_question,
        "n_answerable": answerable,
        "n_unanswerable": unanswerable,
        "refusal": {"refusal_accuracy": 1.0},
    }


def _row(
    *,
    qid: str = "q21",
    gold: list[str],
    retrieved: list[str],
    citations: list[str],
    contains_all: float = 1.0,
) -> dict:
    def items(values: list[str]) -> list[dict]:
        return [{"doc_id": "demo", "article_no": value} for value in values]

    return {
        "id": qid,
        "answerable": True,
        "doc_id": "demo",
        "gold_articles": gold,
        "retrieved": items(retrieved),
        "citations": items(citations),
        "metrics": {"contains_all": contains_all},
        "latency_ms": 10.0,
    }


def test_citation_scores_dedup_va_recall_theo_gold() -> None:
    gold = {("demo", "66"), ("demo", "99")}
    citations = [("demo", "66"), ("demo", "66"), ("demo", "70")]

    precision, recall = ablation._citation_scores(citations, gold)

    # 1/2 trích dẫn duy nhất đúng (66 và 70); 1/2 Condition vàng được trích.
    assert precision == 0.5
    assert recall == 0.5


def test_joint_proxy_van_dung_khi_thieu_mot_dieu_nhung_joint_strict_thi_khong() -> None:
    report = _report(
        [
            _row(
                gold=["66", "99"],
                retrieved=["66", "99", "70"],
                citations=["66"],  # đúng 1 trong 2 Điều vàng
            )
        ],
        answerable=1,
    )

    summary = ablation._summarise(report, k=10)
    metrics = summary["metrics"]

    assert metrics["full_recall"] == 1.0
    assert metrics["citation_recall"] == 0.5
    assert metrics["joint_proxy"] == 1.0
    assert metrics["joint_strict"] == 0.0


def test_tra_loi_sai_dieu_du_chua_chuoi_thi_ca_hai_joint_bang_0() -> None:
    report = _report(
        [
            _row(
                gold=["64"],
                retrieved=["70", "64"],
                citations=["70"],
            )
        ],
        answerable=1,
    )

    metrics = ablation._summarise(report, k=10)["metrics"]

    assert metrics["hit@1"] == 0.0
    assert metrics["joint_proxy"] == 0.0
    assert metrics["joint_strict"] == 0.0


def test_chon_cau_hinh_uu_tien_joint_proxy_khi_joint_strict_hoa() -> None:
    def config(cid: str, strict: float, proxy: float, ndcg: float) -> dict:
        return {
            "id": cid,
            "label": cid,
            "metrics": {
                "joint_strict": strict,
                "joint_proxy": proxy,
                "ndcg": ndcg,
                "mrr": 0.0,
                "hit@1": 0.0,
            },
        }

    chosen = ablation._choose(
        [
            config("article", 0.84, 0.84, 0.98),
            config("article-expand", 0.84, 0.92, 0.98),
        ]
    )

    assert chosen["id"] == "article-expand"


def test_effective_settings_mac_dinh_chay_extractive(monkeypatch) -> None:
    monkeypatch.setattr(ablation, "default_settings", lambda: Settings(llm_provider="openai"))
    assert ablation._effective_settings().llm_provider == "extractive"


def test_summarise_giu_answer_rate_false_refusal_va_ood() -> None:
    refused = _row(gold=["64"], retrieved=["64"], citations=["64"])
    refused.update(
        {
            "confidence": 0.31,
            "evidence_sufficient": False,
            "answer_mode": "extractive",
        }
    )
    answered = _row(gold=["31"], retrieved=["31"], citations=["31"])
    answered.update(
        {
            "confidence": 0.91,
            "evidence_sufficient": True,
            "answer_mode": "extractive",
        }
    )
    ood = {
        "id": "u01",
        "answerable": False,
        "doc_id": "",
        "gold_articles": [],
        "retrieved": [],
        "citations": [],
        "metrics": {"refusal_correct": 1.0},
        "confidence": 0.12,
        "evidence_sufficient": False,
        "answer_mode": "extractive",
        "latency_ms": 5.0,
    }
    report = _report([answered, refused, ood], answerable=2, unanswerable=1)

    summary = ablation._summarise(report, k=10)

    assert summary["metrics"]["answer_rate"] == 0.5
    assert summary["metrics"]["false_refusal_rate"] == 0.5
    assert summary["metrics"]["mean_confidence"] == pytest.approx(0.61)
    assert summary["answer_count"] == 1
    assert summary["false_refusal_count"] == 1
    assert summary["per_question"][1]["answer_mode"] == "extractive"
    assert summary["per_question"][1]["evidence_sufficient"] is False
    assert summary["ood_questions"][0]["id"] == "u01"
    assert summary["ood_questions"][0]["refusal_correct"] == 1.0


def test_preflight_output_dung_truoc_evaluator(tmp_path, monkeypatch, capsys) -> None:
    out_dir = tmp_path / "run"
    out_dir.mkdir()
    old_json = out_dir / "ablation.json"
    old_json.write_text('{"old": true}', encoding="utf-8")

    def must_not_run(*args, **kwargs):
        raise AssertionError("Evaluator không được khởi tạo khi output đã tồn tại")

    monkeypatch.setattr(ablation, "Evaluator", must_not_run)
    monkeypatch.setattr(
        ablation,
        "_effective_settings",
        lambda: Settings(eval_dir=ROOT / "data" / "eval", index_dir=ROOT / "data" / "index"),
    )

    code = ablation.main(["--out-dir", str(out_dir)])

    assert code == 2
    assert old_json.read_text(encoding="utf-8") == '{"old": true}'
    assert "Output đã tồn tại" in capsys.readouterr().err


def _official_settings(tmp_path: Path) -> tuple[Settings, Path]:
    data_dir = tmp_path / "data"
    eval_dir = data_dir / "eval"
    index_dir = data_dir / "index"
    eval_dir.mkdir(parents=True)
    index_dir.mkdir(parents=True)
    questions = []
    for i in range(1, 26):
        questions.append(
            {
                "id": f"q{i:02d}",
                "question": f"câu {i}",
                "doc_id": "demo",
                "gold_articles": ["1"],
                "answerable": True,
            }
        )
    for i in range(1, 6):
        questions.append(
            {
                "id": f"u{i:02d}",
                "question": f"ood {i}",
                "doc_id": "",
                "gold_articles": [],
                "answerable": False,
            }
        )
    qpath = eval_dir / ablation.OFFICIAL_DATASET
    qpath.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in questions) + "\n",
        encoding="utf-8",
    )
    (index_dir / "manifest.json").write_text(
        json.dumps(
            {
                "n_chunks": 3281,
                "embedder": "st-sentence-transformers/demo",
            }
        ),
        encoding="utf-8",
    )
    (index_dir / "embeddings_meta.json").write_text(
        json.dumps({"n": 3281, "signature": "st-sentence-transformers/demo"}),
        encoding="utf-8",
    )
    settings = Settings(
        root_dir=tmp_path,
        data_dir=data_dir,
        eval_dir=eval_dir,
        index_dir=index_dir,
    ).resolve_paths()
    return settings, qpath


def test_official_protocol_chap_nhan_dataset_va_index_dung(tmp_path, monkeypatch) -> None:
    settings, qpath = _official_settings(tmp_path)
    questions = ablation.load_questions(qpath)

    # Dataset nằm trong tmp_path là dataset giả sinh ra cho test, nên phải đối
    # chiếu SHA256 với hằng số chính thức qua monkeypatch để tập trung kiểm tra
    # cấu trúc protocol (30 câu / 25-5 / n_chunks) chứ không phải identity SHA.
    monkeypatch.setattr(
        ablation, "OFFICIAL_DATASET_SHA256", hashlib.sha256(qpath.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(
        ablation, "OFFICIAL_INDEX_EMBEDDER", "st-sentence-transformers/demo"
    )
    monkeypatch.setattr(
        ablation, "OFFICIAL_INDEX_MANIFEST_SHA256", "f32146c31c45a64d02c29dd2e18ac66c7a2176f8b6a0ef17d8f34305e643e606"
    )
    ablation._validate_official_protocol(settings, qpath, questions)


def test_official_protocol_tu_choi_index_hashing(tmp_path, monkeypatch) -> None:
    settings, qpath = _official_settings(tmp_path)
    (settings.index_dir / "manifest.json").write_text(
        json.dumps({"n_chunks": 3281, "embedder": "hashing-512"}),
        encoding="utf-8",
    )
    (settings.index_dir / "embeddings_meta.json").write_text(
        json.dumps({"n": 3281, "signature": "hashing-512"}),
        encoding="utf-8",
    )
    questions = ablation.load_questions(qpath)

    monkeypatch.setattr(
        ablation, "OFFICIAL_DATASET_SHA256", hashlib.sha256(qpath.read_bytes()).hexdigest()
    )

    with pytest.raises(ablation.ProtocolError, match="SentenceTransformer"):
        ablation._validate_official_protocol(settings, qpath, questions)


def test_official_protocol_tu_choi_split_sai(tmp_path, monkeypatch) -> None:
    settings, qpath = _official_settings(tmp_path)
    questions = ablation.load_questions(qpath)[:-1]

    monkeypatch.setattr(
        ablation, "OFFICIAL_DATASET_SHA256", hashlib.sha256(qpath.read_bytes()).hexdigest()
    )

    with pytest.raises(ablation.ProtocolError, match="cần 30"):
        ablation._validate_official_protocol(settings, qpath, questions)


def test_regression_dataset_sai_sha256(tmp_path, monkeypatch) -> None:
    """R-01a: Kiểm tra dataset bị thay đổi nội dung bị bắt bởi SHA256 validation."""
    settings, qpath = _official_settings(tmp_path)
    questions = ablation.load_questions(qpath)

    # Ghi lại hash gốc trước khi sửa dataset
    original_dataset_sha256 = hashlib.sha256(qpath.read_bytes()).hexdigest()

    # Thiết lập index hợp lệ (MiniLM, 3281 chunks) trước khi sửa dataset
    (settings.index_dir / "manifest.json").write_text(
        json.dumps({"n_chunks": 3281, "embedder": "st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"}), encoding="utf-8"
    )
    (settings.index_dir / "embeddings_meta.json").write_text(
        json.dumps({"n": 3281, "signature": "st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"}), encoding="utf-8"
    )

    # Đảo đổi 1 bit trong dataset để làm thay đổi SHA256
    questions[0]["id"] = "modified-id"
    qpath.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in questions) + "\n",
        encoding="utf-8",
    )

    # Sau khi sửa, dataset SHA256 sẽ khác hằng số chính thức
    # Kiểm tra ProtocolError được raised vì dataset SHA256 không khớp
    with pytest.raises(ablation.ProtocolError, match="dataset.*SHA256"):
        ablation._validate_official_protocol(settings, qpath, questions)


def test_regression_index_identity_sai(tmp_path, monkeypatch) -> None:
    """R-01a: Kiểm tra identity index sai (manifest SHA256) bị bắt."""
    settings, qpath = _official_settings(tmp_path)
    questions = ablation.load_questions(qpath)

    # Giữ nguyên model/signature/n_chunks: chỉ thay đổi manifest identity
    # (sử dụng embedder đúng MiniLM trong manifest, không sửa signature model)
    (settings.index_dir / "manifest.json").write_text(
        json.dumps({"n_chunks": 3281, "embedder": "st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"}), encoding="utf-8"
    )
    # Giữ nguyên embeddings_meta: signature khớp với embedder đúng, nhưng manifest SHA256 sẽ không khớp
    (settings.index_dir / "embeddings_meta.json").write_text(
        json.dumps({"n": 3281, "signature": "st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"}), encoding="utf-8"
    )

    # Cần monkeypatch dataset SHA256 tránh check dataset, tập trung vào manifest SHA256
    monkeypatch.setattr(
        ablation, "OFFICIAL_DATASET_SHA256", hashlib.sha256(qpath.read_bytes()).hexdigest()
    )

    # Assert lỗi do manifest SHA256 không khớp (chiêu fingerprint snapshot index)
    with pytest.raises(ablation.ProtocolError, match="manifest index SHA256"):
        ablation._validate_official_protocol(settings, qpath, questions)


def test_regression_exploratory_run_full(tmp_path, monkeypatch, capfd) -> None:
    """R-01b: Kiểm tra exploratory run xử lý chosen=None đúng toàn luồng."""
    from unittest.mock import patch
    
    # Test 1: _to_markdown với chosen=None không gây TypeError
    payload = {
        "k": 10,
        "configs": [
            {"id": "hybrid-heuristic", "label": "Hybrid + heuristic", 
             "metrics": {"recall": 0.0, "full_recall": 0.0, "mrr": 0.0, "hit@1": 0.0, 
                         "ndcg": 0.0, "joint_proxy": 0.0, "joint_strict": 0.0, 
                         "answer_rate": 0.0, "false_refusal_rate": 0.0, 
                         "unique_articles_in_top_k": 0},
              "latency_ms": {"p50": 10, "p95": 50}},
        ],
        "protocol": "exploratory",
        "generated_at": "2026-01-01T00:00:00",
        "git_commit": "abc123",
        "git_dirty": False,
        "questions": "test",
        "n_questions": 30,
        "n_answerable": 25,
        "n_unanswerable": 5,
        "index": {"chunks": 3281, "documents": 100, 
                  "embedder": "st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                  "manifest_sha256": "abc"},
        "warmup": 3,
        "chosen": None,
    }
    
    md = ablation._to_markdown(payload)
    assert "TypeError" not in md, "(_to_markdown) Markdown contains TypeError"
    assert "exploratory" in md.lower() or "chon None" in md, \
        "(_to_markdown) Markdown should mention exploratory/chosen=None"
    assert "tentative_on_dev" not in md, "(_to_markdown) Markdown should not contain tentative_on_dev"
    
    # Test 2: main vung --allow-exploratory trả về exit code 0
    # Sử temporary settings và fake Evaluator đúng contract
    class FakeDense:
        signature = "st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    
    class FakeIndex:
        dense = FakeDense()
        def stats(self):
            return {"chunks": 3281, "embedder": "st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "documents": 100}
    
    class FakeEvaluator:
        settings = type('obj', (object,), {
            'llm_provider': 'extractive',
            'llm_model': None,
            'llm_base_url': None,
            'embedder': 'st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
            'reranker': None,
            'min_confidence': 0.5,
            'fusion': 'joint',
            'top_k_final': 10,
            'article_ranking': False,
            'expand_parent': False,
            'allow_soft_filter': False,
            'query_expansion': False,
        })()
        dense = FakeDense()
        index = FakeIndex()
        def evaluate(self, questions, k=10, **kwargs):
            return [
                {
                    'id': q.get('id', 'q01'),
                    'label': q.get('id', 'q01'),
                    'metrics': {
                        'recall': 0.0,
                        'full_recall': 0.0,
                        'mrr': 0.0,
                        'hit@1': 0.0,
                        'ndcg': 0.0,
                        'joint_proxy': 0.0,
                        'joint_strict': 0.0,
                        'answer_rate': 0.0,
                        'false_refusal_rate': 0.0,
                        'unique_articles_in_top_k': 0,
                    },
                    'latency_ms': {'p50': 10, 'p95': 50},
                }
                for q in questions
            ]
    
    def dummy_summarise(report, k=10):
        # Handle report from evaluator.evaluate which may be a list (when questions is empty)
        if isinstance(report, list):
            if report and isinstance(report[0], dict) and 'latency_ms' in report[0]:
                latency_ms = report[0]['latency_ms']
            else:
                latency_ms = {'p50': 10, 'p95': 50}
            return {
                'metrics': {
                    'recall': 0.0, 'full_recall': 0.0, 'mrr': 0.0,
                    'hit@1': 0.0, 'ndcg': 0.0, 'joint_proxy': 0.0,
                    'joint_strict': 0.0, 'answer_rate': 0.0,
                    'false_refusal_rate': 0.0, 'unique_articles_in_top_k': 0
                },
                'answer_count': 0,
                'false_refusal_count': 0,
                'per_question': [],
                'latency_ms': latency_ms,
            }
        # Handle dict report
        per_question = report.get("per_question", []) if isinstance(report.get("per_question", []), list) else []
        if isinstance(per_question, list) and per_question and isinstance(per_question[0], str):
            normalized = []
            for item in per_question:
                normalized.append({"id": item, "answerable": True, "doc_id": "",
                                   "gold_articles": [], "retrieved": [], "citations": [],
                                   "metrics": {"recall": 0.0, "full_recall": 0.0,
                                               "mrr": 0.0, "hit@1": 0.0, "ndcg": 0.0,
                                               "joint_proxy": 0.0, "joint_strict": 0.0,
                                               "answer_rate": 0.0, "false_refusal_rate": 0.0,
                                               "unique_articles_in_top_k": 0},
                               "latency_ms": {"p50": 10, "p95": 50}})
            per_question = normalized
        metrics = report.get("metrics", {
            'recall': 0.0, 'full_recall': 0.0, 'mrr': 0.0,
            'hit@1': 0.0, 'ndcg': 0.0, 'joint_proxy': 0.0,
            'joint_strict': 0.0, 'answer_rate': 0.0,
            'false_refusal_rate': 0.0, 'unique_articles_in_top_k': 0
        })
        # Extract latency_ms from report if available
        latency_ms = report.get('latency_ms', {'p50': 10, 'p95': 50})
        return {
            'metrics': metrics,
            'answer_count': len(per_question) if isinstance(per_question, list) else 0,
            'false_refusal_count': 0,
            'per_question': per_question,
            'latency_ms': latency_ms,
        }

    with patch('run_ablation.Evaluator', return_value=FakeEvaluator()), \
         patch('run_ablation.load_questions', return_value=[]), \
         patch('run_ablation._summarise', dummy_summarise):
        code = ablation.main(["--out-dir", str(tmp_path / "run"), "--allow-exploratory"])
    
    # Chạy nên hoàn thành với exit code 0
    assert code == 0, f"main() exploratory failed with code {code}"
    
    # Kiểm tra artifact tồn tại
    json_path = tmp_path / "run" / "ablation.json"
    md_path = tmp_path / "run" / "ablation.md"
    assert json_path.exists(), "ablation.json not created"
    assert md_path.exists(), "ablation.md not created"
    
    # Kiểm tra JSON có chosen=null
    json_content = json.loads(json_path.read_text(encoding="utf-8"))
    assert json_content.get("chosen") is None, \
        f"Expected chosen=null, got {json_content.get('chosen')}"
    
    # Kiểm tra protocol là exploratory
    assert json_content.get("protocol") == "exploratory", \
        f"Expected protocol=exploratory, got {json_content.get('protocol')}"
    
    # Kiểm tra Markdown không chứa tentative_on_dev
    md_content = md_path.read_text(encoding="utf-8")
    assert "tentative_on_dev" not in md_content, \
        "Markdown should not contain tentative_on_dev for exploratory run"
    assert "exploratory" in md_content.lower() or "chon None" in md_content, \
        "Markdown should mention exploratory mode or chosen=None"


def test_paired_vs_baseline_dem_dung_cap() -> None:
    def config(cid: str, strict: list[float], proxy: list[float]) -> dict:
        return {
            "id": cid,
            "label": cid,
            "metrics": {},
            "per_question": [
                {
                    "id": f"q{i:02d}",
                    "joint_strict": strict[i],
                    "joint_proxy": proxy[i],
                }
                for i in range(len(strict))
            ],
        }

    results = [
        config("hybrid-heuristic", [0.0, 1.0], [0.0, 1.0]),
        config("candidate", [1.0, 0.0], [1.0, 1.0]),
    ]

    paired = ablation._paired_vs_baseline(results)[0]

    assert paired["joint_strict"] == {
        "better": 1,
        "worse": 1,
        "same": 0,
        "better_ids": ["q00"],
        "worse_ids": ["q01"],
    }
    assert paired["joint_proxy"]["better"] == 1
    assert paired["joint_proxy"]["same"] == 1
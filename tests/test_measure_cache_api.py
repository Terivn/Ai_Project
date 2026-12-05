# -*- coding: utf-8 -*-
"""Test preflight/contract của scripts/measure_cache_api.py (A5 R-07)."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "measure_cache_api.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("measure_cache_api", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_load_questions_bao_loi_truoc_khi_spawn(tmp_path):
    module = _load_module()
    with pytest.raises(SystemExit, match="Không tìm thấy bộ câu hỏi"):
        module._load_questions(tmp_path / "missing.jsonl", 1)


def test_load_questions_kiem_tra_du_so_cau(tmp_path):
    module = _load_module()
    path = tmp_path / "questions.jsonl"
    path.write_text(
        '{"id": "a", "question": "q", "answerable": true}\n',
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="chỉ có 1"):
        module._load_questions(path, 2)


def test_resolve_out_tu_choi_ghi_de_artifact_cu(tmp_path):
    module = _load_module()
    path = tmp_path / "cache_evidence.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="đã tồn tại"):
        module._resolve_out(str(path))


def test_resolve_out_mac_dinh_tao_run_moi(tmp_path, monkeypatch):
    module = _load_module()
    monkeypatch.setattr(module, "DEFAULT_OUTPUT_DIR", tmp_path / "cache_runs")
    path = module._resolve_out(None)
    assert "cache_runs" in path.as_posix()
    assert path.name == "cache_evidence.json"


def test_resolve_out_mac_dinh_tu_choi_run_da_co(tmp_path, monkeypatch):
    module = _load_module()
    monkeypatch.setattr(module, "DEFAULT_OUTPUT_DIR", tmp_path)

    class FixedDatetime:
        @classmethod
        def now(cls, tz=None):
            from datetime import datetime, timezone

            return datetime(2026, 12, 5, tzinfo=timezone.utc)

    monkeypatch.setattr(module, "datetime", FixedDatetime)
    existing = tmp_path / "20261205T000000Z" / "cache_evidence.json"
    existing.parent.mkdir()
    existing.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="đã tồn tại"):
        module._resolve_out(None)


def test_contract_dat_khi_miss_false_hit_true():
    module = _load_module()
    miss = [{"cached": False, "latency_ms": 10.0, "answer": "a"}]
    hit = [
        {"cached": True, "latency_ms": 10.0, "cache_age_ms": 0.1, "answer": "a"}
    ]
    contracts, passed = module._evaluate_contracts(miss, hit)
    assert passed is True
    assert contracts["hit_all_cached_true"] is True


def test_contract_fail_khi_hit_khong_duoc_cache():
    module = _load_module()
    miss = [{"cached": False, "latency_ms": 10.0, "answer": "a"}]
    hit = [{"cached": False, "latency_ms": 10.0, "cache_age_ms": 0.1, "answer": "a"}]
    contracts, passed = module._evaluate_contracts(miss, hit)
    assert passed is False
    assert contracts["hit_all_cached_true"] is False

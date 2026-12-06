"""Contract tối thiểu của ``manifest.json`` và định danh chỉ mục từ manifest.

Một nguồn duy nhất cho ``/health`` (A3, #23) và evaluator (C1, #1): cùng một
manifest thì hoặc cả hai cùng nhận và cho cùng định danh, hoặc cả hai cùng từ
chối (#33 R-02). Đây chỉ là contract đọc tối thiểu; kiểm tra provenance đầy đủ
của chỉ mục vẫn là ``scripts/verify_index.py`` (B3, #39).
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

MANIFEST_REQUIRED_NUMERIC = ("n_chunks", "n_docs", "n_parents")


def read_index_manifest(index_dir: str | Path) -> dict:
    """Đọc ``index_dir/manifest.json`` và validate contract tối thiểu.

    - File không tồn tại, IO/parse lỗi → ``{}``.
    - JSON không phải object (ví dụ ``[1]``) → ``{}`` + warning.
    - Object thiếu trường số bắt buộc hoặc sai kiểu (kể cả ``bool``) → ``{}`` + warning.
    """
    path = Path(index_dir) / "manifest.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return {}
    if not isinstance(data, dict):
        logger.warning(
            "manifest.json là %s, trả {} (không cấp identity)", type(data).__name__
        )
        return {}
    invalid = [
        key
        for key in MANIFEST_REQUIRED_NUMERIC
        if not isinstance(data.get(key), int) or isinstance(data.get(key), bool)
    ]
    if invalid:
        logger.warning(
            "manifest.json thiếu/sai kiểu trường %s, trả {} (không cấp identity)",
            ", ".join(invalid),
        )
        return {}
    return data


def manifest_identity(manifest: dict, length: int | None = 12) -> str:
    """sha256 của manifest chuẩn hoá (``sort_keys``, UTF-8), không phụ thuộc thứ tự
    key hay kiểu xuống dòng của file. ``length=None`` trả đủ 64 ký tự; mặc định 12
    ký tự là ``index_version`` của ``/health``. Manifest rỗng → ``""``."""
    if not manifest:
        return ""
    canonical = json.dumps(manifest, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return digest if length is None else digest[:length]

"""Mô tả lỗi LLM an toàn để ghi vào API, báo cáo eval và log.

Thông báo gốc của exception có thể chứa nội dung nhà cung cấp trả về (body
HTTP, thông tin tài khoản, đôi khi một phần key). Những chỗ dữ liệu đi ra ngoài
tiến trình — ``Answer.llm_error``, ``warnings``, ``results.json``/``results.md``
và log — chỉ được dùng :func:`safe_error_summary`: tên lớp lỗi, loại lỗi đã
chuẩn hoá và mã HTTP, không bao giờ kèm nội dung phản hồi (review #33, R-01).
"""

from __future__ import annotations

import re

_HTTP_STATUS = re.compile(r"\bHTTP\s+([1-5]\d\d)\b")
_ERROR_TYPE = re.compile(r"[a-z][a-z_]{0,31}")
_CLASS_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")


def safe_error_summary(exc: BaseException) -> str:
    """``TênLớp`` hoặc ``TênLớp: loại, HTTP nnn`` — không chứa thông báo gốc.

    - Loại lỗi lấy từ thuộc tính ``error_type`` nếu là chuỗi ngắn dạng
      ``snake_case`` (``config``, ``rate_limit``…).
    - Mã HTTP lấy từ thuộc tính ``status``/``status_code`` nếu có, nếu không thì
      chỉ trích đúng 3 chữ số sau ``HTTP`` trong thông báo; phần còn lại của
      thông báo bị bỏ.
    """
    name = type(exc).__name__
    if not _CLASS_NAME.fullmatch(name):
        name = "Error"
    parts: list[str] = []
    error_type = getattr(exc, "error_type", "")
    # "error" là loại mặc định của LLMError gốc, không thêm thông tin.
    if isinstance(error_type, str) and error_type != "error" and _ERROR_TYPE.fullmatch(error_type):
        parts.append(error_type)
    status = getattr(exc, "status", None)
    if status is None:
        status = getattr(exc, "status_code", None)
    if not (isinstance(status, int) and 100 <= status <= 599):
        match = _HTTP_STATUS.search(str(exc))
        status = int(match.group(1)) if match else None
    if status is not None:
        parts.append(f"HTTP {status}")
    return f"{name}: {', '.join(parts)}" if parts else name

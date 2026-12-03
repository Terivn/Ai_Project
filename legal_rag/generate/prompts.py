"""Prompt cho chế độ sinh câu trả lời có ràng buộc ngữ liệu."""

from __future__ import annotations

from collections.abc import Callable

from ..types import ScoredChunk

SYSTEM_PROMPT = """Bạn là trợ lý hỏi đáp văn bản pháp luật Việt Nam.

QUY TẮC BẮT BUỘC:
1. Chỉ sử dụng thông tin trong phần NGỮ LIỆU được cung cấp. Không dùng kiến thức
   bên ngoài, không suy đoán, không bịa số Điều, số Khoản, mức tiền, thời hạn.
2. Sau mỗi ý có căn cứ, ghi ký hiệu nguồn dạng [S1], [S2] tương ứng ngữ liệu.
3. Nêu rõ tên văn bản và Điều/Khoản khi trích dẫn (ví dụ: "theo khoản 1 Điều 35
   Bộ luật Lao động 2019 [S2]").
4. Nếu ngữ liệu không đủ để trả lời, nói thẳng: "Tôi không tìm thấy đủ căn cứ
   trong các văn bản hiện có để trả lời câu hỏi này." và đề nghị người dùng bổ
   sung văn bản hoặc nêu rõ Điều/Khoản. Không được cố trả lời cho đủ.
5. Trả lời bằng tiếng Việt, ngắn gọn, ưu tiên gạch đầu dòng. Trả lời đúng trọng
   tâm câu hỏi; nêu điều kiện, ngoại lệ nếu ngữ liệu có.
6. Không đưa ra kết luận tư vấn cho tình huống cá nhân; chỉ nêu quy định pháp luật.
7. Không nhắc đến việc bạn là mô hình ngôn ngữ."""


def build_context(
    chunks: list[ScoredChunk],
    max_chars: int = 9000,
    *,
    max_tokens: int = 0,
    token_count: Callable[[str], int] | None = None,
) -> tuple[str, list[ScoredChunk]]:
    """Tạo ngữ liệu đánh số [S1]…; token budget, khi được cấu hình, là hard cap."""
    if max_chars < 0:
        raise ValueError("max_chars must be non-negative")
    if max_tokens < 0:
        raise ValueError("max_tokens must be non-negative")
    if max_tokens > 0 and token_count is None:
        raise ValueError("token_count is required when max_tokens > 0")
    blocks: list[str] = []
    used: list[ScoredChunk] = []
    for cand in chunks:
        c = cand.chunk
        head = f"[S{len(used) + 1}] {c.doc_title}"
        if c.doc_number:
            head += f" ({c.doc_number})"
        if c.article_no:
            head += f" | Điều {c.article_no}"
            if c.article_title:
                head += f". {c.article_title}"
        if c.clause:
            head += f" | Khoản {c.clause}"
        body = c.text.strip()
        block = f"{head}\n{body}"
        candidate_context = "\n\n".join(blocks + [block])
        exceeds_chars = len(candidate_context) > max_chars
        exceeds_tokens = bool(
            max_tokens and token_count(candidate_context) > max_tokens
        )
        # A full parent can be larger than the prompt allowance.  Do not mutate
        # the stored parent; exclude this candidate and keep searching for a
        # bounded source so the returned context is always within its limits.
        if exceeds_chars or exceeds_tokens:
            continue
        blocks.append(block)
        used.append(cand)
    return "\n\n".join(blocks), used


def build_user_prompt(question: str, context: str, analysis=None) -> str:
    hints = ""
    if analysis is not None and getattr(analysis, "question_type", "general") != "general":
        label = {
            "duration": "người dùng đang hỏi về thời hạn/thời gian",
            "amount": "người dùng đang hỏi về mức tiền/tỷ lệ",
            "age": "người dùng đang hỏi về độ tuổi",
            "procedure": "người dùng đang hỏi về hồ sơ/thủ tục",
            "yesno": "người dùng đang hỏi có/không được phép",
            "definition": "người dùng đang hỏi khái niệm",
        }.get(analysis.question_type)
        if label:
            hints = f"\n(Gợi ý: {label} — hãy nêu con số/điều kiện cụ thể nếu ngữ liệu có.)"
    return f"""NGỮ LIỆU:
{context}

CÂU HỎI: {question}{hints}

Hãy trả lời theo đúng quy tắc, trích dẫn [S…] cho từng ý."""


def refusal_message() -> str:
    return (
        "Tôi không tìm thấy đủ căn cứ trong các văn bản hiện có để trả lời câu hỏi này. "
        "Bạn có thể nêu rõ tên văn bản/Điều luật, hoặc bổ sung văn bản vào hệ thống "
        "để tôi tra cứu chính xác hơn."
    )

# Kết quả đánh giá — bảng 1 trang

Commit `29224ae` · chỉ mục `8ea5b356f433` (3281 chunk, st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) · 2026-12-06T13:20:17+00:00 · chấm lại hành vi tại `71c4c060b337` (#38 R-01) · nguồn: `final_report.json`.

| Bộ | n | Hit@1 | Citation F1 | joint_strict | Hành vi đúng |
|---|---:|---:|---:|---:|---|
| questions | 30 | 0.960 | 0.933 | 0.880 | answer 24/25; refuse 5/5 |
| ood_hard | 27 | — | — | — | refuse 6/27 |
| robustness | 18 | 0.833 | 0.630 | 0.389 | answer 8/18 |
| ambiguous | 10 | — | — | — | clarify 1/10 |
| demo_questions | 14 | 0.727 | 0.758 | 0.818 | answer 9/11; refuse 1/2; clarify 0/1 |

**So sánh trên bộ dev** (joint_strict · Hit@1):

- Truy hồi: Hybrid + article-level (mặc định) 0.880 · 0.960; BM25 + article-level 0.720 · 0.880; Dense + article-level 0.440 · 0.800; Hybrid, tắt article-level 0.840 · 0.920.
- Chỉ mục: baseline 0.880 · 0.960; candidate B2 (dựng lại, chưa xác minh đồng nhất với artifact gốc: corpus khác) 0.800 · 0.920.
- Sinh: extractive 0.880 (p50 163 ms); LLM 0.840 (p50 6087 ms, fallback 5).
- Chi phí LLM ước tính / 1.000 câu: tự host ≈ 0.92 USD; extractive không tốn token.

**Lỗi:** 50 câu sai; nhiều nhất: refusal sai (trả lời câu phải từ chối) 22; clarify sai 10; sai Điều 6.

**Giới hạn:** 7 luật; dev 25 câu có đáp án; bộ khó do nhóm tự soạn; không có bộ test độc lập; thước đo trích dẫn là heuristic.

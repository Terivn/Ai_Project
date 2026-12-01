# Checklist kiểm thử tay — Demo UI/API (#14)

**Ngày:** 30/11/2026 · **Nhánh:** `feat/w1-a3-demo-ui` · **Môi trường:** Windows 11, CPU, `LEGAL_RAG_LLM_PROVIDER=extractive`

![Giao diện trang chủ](ui-home.png)

## Kết quả

| # | Trường hợp | Cách kiểm tra | Kết quả |
|---|---|---|---|
| 1 | `/health` | `GET /health` | `status=ok`, `mode=extractive`, 7 văn bản, 3.281 chunk |
| 2 | `/ask` đầu tiên không qua `/health` | gọi `/ask` ngay sau khi khởi động | 200 OK, ~161 ms (< 2 s) |
| 3 | Ép offline | `POST /ask?offline=1` | `mode=extractive`, `llm_fallback=false`, có citation |
| 4 | Badge extractive | UI sau câu hỏi thai sản | badge "Trích xuất", không phải "Fallback" |
| 5 | Fallback khi LLM lỗi | test `_FailLLM` trong `tests/test_end_to_end.py` | `llm_fallback=true`, warning "LLM không khả dụng" |
| 6 | Từ chối OOD | hỏi "Thoi tiet Ha Noi ngay mai the nao?" | `evidence_sufficient=false`, confidence 0,54, UI style refusal |
| 7 | Câu hỏi rỗng | `POST /ask` với `question=""` | HTTP 422 |
| 8 | Câu hỏi mẫu | `GET /examples?limit=6` | 6 câu từ `demo_questions.jsonl` |
| 9 | Tab đoạn văn truy hồi | mở tab sau khi hỏi | có trích đoạn 600 ký tự (không còn trống) |
| 10 | Độ trễ offline | `python -m legal_rag eval` | p95 133 ms (< 500 ms) |

## Chưa kiểm thử được

- Chế độ `openai` thật: không có API key trong môi trường phát triển. Đã kiểm
  tra đường fallback bằng LLM giả lập luôn lỗi.
- `citation_faithfulness` / `claim_support`: chờ C5 (#5). UI đã có chỗ hiển thị
  khi API trả về.

# Checklist kiểm thử tay — Demo UI/API (#14)

**Ngày:** 02/12/2026 · **Nhánh:** `feat/w1-a3-demo-ui` · **Commit đo:** `dde0e96`
**Môi trường:** Windows 11, CPU, Python 3.14, `LEGAL_RAG_LLM_PROVIDER=extractive`
**Chỉ mục:** `index_version=8ea5b356f433`, 7 văn bản, 3.281 chunk, 697 parent,
embedder `st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.

![Giao diện trang chủ](ui-home.png)

## Bằng chứng

- Số liệu HTTP thật (uvicorn + `requests`, không phải `TestClient`):
  [`docs/demo/api_evidence.json`](api_evidence.json), sinh bằng
  `python scripts/measure_demo_api.py` khi server đang chạy.
- Test tự động: `python -m pytest tests -q` → **79 passed** trên commit `dde0e96`.
- Mọi con số latency dưới đây thuộc đúng `git_commit` + `index_version` ghi
  trong file bằng chứng; không dùng số của PR/branch khác.

## Kết quả

| # | Trường hợp | Cách kiểm tra | Kết quả |
|---|---|---|---|
| 1 | `/health` | `GET /health` | `status=ok`, `mode=extractive`, `llm_status=offline`, `index_ready=true`, `version=0.1.0`, `index_version=8ea5b356f433`, 7 văn bản / 3.281 chunk |
| 2 | `/ask` đầu tiên **không** qua `/health` | POST ngay khi server mở port | 200 OK, `mode=extractive`, 1 citation; **10.209 ms** (cold start gồm lazy index + model load) |
| 3 | `/ask` warm | 20 request liên tiếp (cùng câu hỏi) | p50 **75,4 ms**, p95 **83,3 ms**, mean 80,2 ms; tất cả có citation |
| 4 | Ép offline | 10 × `POST /ask?offline=1` | `mode=extractive`, `llm_fallback=false`, 10/10 có citation; p50 75,3 ms, p95 95,3 ms |
| 5 | `/search` | 5 × `GET /search?q=...` | 5/5 có kết quả; p50 82,7 ms, p95 90,9 ms |
| 6 | Badge extractive | UI sau câu hỏi thai sản | badge "Trích xuất", không phải "Fallback" (ảnh `ui-home.png`) |
| 7 | Fallback khi LLM lỗi | `test_llm_error_marks_fallback`, `test_api_returns_fallback_after_llm_retries_fail` | `llm_fallback=true`, warning "LLM không khả dụng"; **browser badge: NOT_RUN** |
| 8 | Offline thực sự bỏ LLM | `test_offline_switch_skips_configured_llm` | provider `openai` + fake LLM đếm 1 lần gọi; `?offline=1` không tăng bộ đếm; request sau dùng LLM lại |
| 9 | Offline không khởi tạo LLM mặc định | `test_offline_does_not_construct_default_llm_answerer` | `state._answerer is None` sau request offline |
| 10 | Timeout/retry LLM | `test_llm_client_retries_before_raising` | 3 lần gọi, timeout 5 s mỗi lần, backoff 1,5 s + 3 s, sau đó `LLMError` |
| 11 | Từ chối OOD | hỏi "Thoi tiet Ha Noi ngay mai the nao?" | `evidence_sufficient=false`, UI style refusal |
| 12 | Câu hỏi rỗng | `POST /ask` với `question=""` | HTTP 422 |
| 13 | Câu hỏi mẫu | `GET /examples?limit=6` | 6 câu từ `demo_questions.jsonl` |
| 14 | Tab đoạn văn truy hồi | mở tab sau khi hỏi | payload backend 600 ký tự; UI render tối đa 460 ký tự (giới hạn hiển thị, không phải payload) |
| 15 | Index thiếu | `test_health_missing_index_is_not_ready`, `test_ask_missing_index_returns_503` | `/health`: `index-missing`, `index_ready=false`; `/ask`: HTTP 503 kèm hướng dẫn `build-index` |
| 16 | Index hỏng | `test_health_marks_degraded_when_index_load_fails` | `status=degraded`, `index_ready=false`, có `error` |
| 17 | Provider LLM chưa đủ điều kiện | `test_health_openai_provider_is_configured_not_ready` | `mode=openai`, `llm_status=unconfigured`, `llm_verified=false` — UI chỉ báo "chưa cấu hình", không báo "sẵn sàng" |

## Kiểm thử UI cần browser (NOT_RUN trong môi trường này)

Các mục dưới đây đã sửa code và có test hợp đồng backend, nhưng **chưa chạy
browser thật**; cần chạy tay trước khi tuyên bố PASS toàn bộ acceptance #14:

| Kịch bản | Kỳ vọng | Trạng thái |
|---|---|---|
| Search lỗi → Search thành công | errbox cũ biến mất, chỉ còn kết quả mới | NOT_RUN |
| Ask lỗi → Ask thành công | errbox cũ biến mất, warning chỉ của request mới | NOT_RUN |
| Search thành công → Ask thành công | tab "Câu trả lời" active lại, `hitsPane` ẩn | NOT_RUN |
| Refusal → câu trả lời có căn cứ | style refusal biến mất, badge/citation cập nhật | NOT_RUN |
| Offline toggle bằng Tab/Space | focus ring hiện, Space bật/tắt, nhãn đổi "Đang offline" | NOT_RUN |

Code liên quan: `resetResultBody()`, `showAnswerTab()`, `showError()`,
`.offline-toggle:focus-within`, `#offlineLabel` trong `legal_rag/api/index.html`.

## Chưa kiểm thử được

- Chế độ `openai` thật: không có API key trong môi trường phát triển. Đã kiểm
  tra đường fallback bằng LLM giả lập lỗi và retry bằng transport giả.
- `citation_faithfulness` / `claim_support`: chờ C5 (#5). UI ẩn hai trường này
  khi API trả `null`; chưa có test browser với payload C5 giả lập.
- p95 trong bảng này là **HTTP thật**; không trộn với p95 của
  `python -m legal_rag eval` (đo in-process, không có network/UI).

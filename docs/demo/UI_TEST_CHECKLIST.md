# Checklist kiểm thử tay — Demo UI/API (#14)

**Ngày:** 04/12/2026 · **Nhánh:** `feat/w1-a3-demo-ui` · **Commit đo:** `d13b4be`
**Môi trường:** Windows 11, CPU, Python 3.14, `LEGAL_RAG_LLM_PROVIDER=extractive`
**Chỉ mục:** `index_version=8ea5b356f433`, 7 văn bản, 3.281 chunk, 697 parent,
embedder `st-sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.

![Giao diện trang chủ](ui-home.png)

## Bằng chứng

- Số liệu HTTP thật (uvicorn + `requests`, không phải `TestClient`):
  [`docs/demo/api_evidence.json`](api_evidence.json), sinh bằng
  `python scripts/measure_demo_api.py --cold --port 8772`.
  Script tự spawn server mới, chờ **TCP** mở (không gọi `/health` để tránh
  kích hoạt lazy load), gửi `/ask` đầu tiên, rồi mới gọi `/health`.
- Test tự động: `python -m pytest tests -q` → **83 passed** trên commit
  `d13b4be`, gồm test Node deterministic cho race UI
  (`node --test tests/test_ui_race.js`, tự bỏ qua nếu máy không có Node).
- Mọi con số latency dưới đây thuộc đúng `git_commit` + `index_version` ghi
  trong file bằng chứng; không dùng số của PR/branch khác.

## Kết quả

| # | Trường hợp | Cách kiểm tra | Kết quả |
|---|---|---|---|
| 1 | `/health` | `GET /health` | `status=ok`, `mode=extractive`, `llm_status=offline`, `index_ready=true`, `version=0.1.0`, `git_commit=d13b4be…`, `index_version=8ea5b356f433`, 7 văn bản / 3.281 chunk |
| 2 | `/ask` đầu tiên **không** qua `/health` | spawn server mới, chờ TCP mở rồi POST ngay | 200 OK, `mode=extractive`, 1 citation; **145,9 ms** (prewarm startup 11,4 s trước khi mở cổng) — đạt < 2.000 ms |
| 3 | `/ask` warm | 20 request liên tiếp (cùng câu hỏi) | p50 **71,5 ms**, p95 **83,0 ms**, mean 73,3 ms; tất cả có citation |
| 4 | Ép offline | 10 × `POST /ask?offline=1` | `mode=extractive`, `llm_fallback=false`, 10/10 có citation; p50 71,6 ms, p95 89,7 ms |
| 5 | `/search` | 5 × `GET /search?q=...` | 5/5 có kết quả; p50 77,4 ms, p95 88,3 ms |
| 6 | Badge extractive | UI sau câu hỏi thai sản | badge "Trích xuất", không phải "Fallback" (ảnh `ui-home.png`) |
| 7 | Fallback khi LLM lỗi | `test_llm_error_marks_fallback`, `test_api_returns_fallback_after_llm_retries_fail` (client thật + transport timeout) | `llm_fallback=true`, warning "LLM không khả dụng"; **browser badge: NOT_RUN** |
| 8 | Offline thực sự bỏ LLM | `test_offline_switch_skips_configured_llm` | provider `openai` + fake LLM đếm 1 lần gọi; `?offline=1` không tăng bộ đếm; request sau dùng LLM lại |
| 9 | Offline không khởi tạo LLM mặc định | `test_offline_does_not_construct_default_llm_answerer` | `state._answerer is None` sau request offline |
| 10 | Timeout/retry LLM | `test_llm_client_retries_before_raising` + API test dùng cùng client | 3 lần gọi, timeout 5 s mỗi lần, backoff 1,5 s + 3 s, sau đó fallback extractive |
| 11 | Từ chối OOD | hỏi "Thoi tiet Ha Noi ngay mai the nao?" | `evidence_sufficient=false`, UI style refusal |
| 12 | Câu hỏi rỗng | `POST /ask` với `question=""` | HTTP 422 |
| 13 | Câu hỏi mẫu | `GET /examples?limit=6` | 6 câu từ `demo_questions.jsonl` |
| 14 | Tab đoạn văn truy hồi | mở tab sau khi hỏi | payload backend 600 ký tự; UI render tối đa 460 ký tự (giới hạn hiển thị, không phải payload) |
| 15 | Index thiếu | `test_health_missing_index_is_not_ready`, `test_ask_missing_index_returns_503` | `/health`: `index-missing`, `index_ready=false`; `/ask`: HTTP 503 kèm hướng dẫn `build-index` |
| 16 | Index hỏng | `test_health_marks_degraded_when_index_load_fails` | `status=degraded`, `index_ready=false`, có `error` |
| 17 | Manifest hỏng/đổi trên đĩa | `test_health_manifest_hong_truoc_load_bao_degraded`, `test_health_snapshot_identity_khong_doi_khi_manifest_tren_dia_doi` | manifest hỏng lúc load → `degraded`; manifest đổi sau load không làm health gán identity mới cho index cũ |
| 18 | Provider LLM chưa đủ điều kiện | `test_health_openai_provider_is_configured_not_ready`, `test_health_env_only_openai_key_la_configured` | thiếu key → `unconfigured`; chỉ có `OPENAI_API_KEY` trong env → `configured`; `llm_verified=false`, không lộ key |
| 19 | Race response muộn | `node --test tests/test_ui_race.js` (deferred promise) | Ask A chậm, B nhanh: A resolve/reject sau B không ghi đè; chỉ request còn hiệu lực khôi phục nút |

## Kiểm thử UI cần browser (NOT_RUN trong môi trường này)

Các mục dưới đây đã sửa code và có test hợp đồng backend/JS, nhưng **chưa chạy
browser thật**; cần chạy tay trước khi tuyên bố PASS toàn bộ acceptance #14:

| Kịch bản | Kỳ vọng | Trạng thái |
|---|---|---|
| Search lỗi → Search thành công | errbox cũ biến mất, chỉ còn kết quả mới | NOT_RUN |
| Ask lỗi → Ask thành công | errbox cũ biến mất, warning chỉ của request mới | NOT_RUN |
| Search thành công → Ask thành công | tab "Câu trả lời" active lại, `hitsPane` ẩn | NOT_RUN |
| Refusal → câu trả lời có căn cứ | style refusal biến mất, badge/citation cập nhật | NOT_RUN |
| Offline toggle bằng Tab/Space | focus ring hiện, Space bật/tắt, nhãn đổi "Đang offline" | NOT_RUN |
| Ask online chậm → bật offline + Ask/Search mới | kết quả cuối là của request mới; nút được khôi phục; response cũ bị bỏ | NOT_RUN (đã có test JS) |

Code liên quan: `resetResultBody()`, `showAnswerTab()`, `showError()`,
`setBusy()`, `LegalRagUi.createLatestRunner()` trong `legal_rag/api/ui_race.js`,
`.offline-toggle:focus-within`, `#offlineLabel` trong `legal_rag/api/index.html`.

## Chưa kiểm thử được

- Chế độ `openai` thật: không có API key trong môi trường phát triển. Đã kiểm
  tra đường fallback bằng `OpenAICompatibleClient` thật + transport timeout
  (3 lần gọi, backoff 1,5/3 s) và API trả 200 extractive; chưa gọi provider thật.
- `citation_faithfulness` / `claim_support`: chờ C5 (#5). UI ẩn hai trường này
  khi API trả `null`; chưa có test browser với payload C5 giả lập.
- p95 trong bảng này là **HTTP thật**; không trộn với p95 của
  `python -m legal_rag eval` (đo in-process, không có network/UI).

# Cache + rate limit API (A5 / #20)

**Ngày:** 05/12/2026 · **Nhánh:** `feat/w1-a5-cache-ratelimit`
**Artifact lịch sử:** `78fac24` · **Run mới:** `0bd27d9` · **Chỉ mục:**
`index_version=8ea5b356f433`

## Phạm vi

- **LRU cache** cho `POST /ask`, khoá gồm câu hỏi, `doc_ids`, `method`,
  `reranker`, `top_k` và `offline`. Cache online/offline tách biệt.
- **Không cache câu trả lời fallback** (`llm_fallback=true`) do LLM lỗi tạm
  thời: request sau cùng key phải gọi lại LLM khi provider phục hồi. Fallback
  extractive chủ động (`?offline=1`) vẫn được cache.
- **Rate limit** trượt 60 giây theo IP, dùng chung **một quota** cho
  `/ask` và `GET|POST /search`. Request vượt hạn trả HTTP 429 **trước** khi
  gọi answerer/retrieval, kể cả khi cache có thể hit.
- Cửa sổ của IP đã rời đi được dọn định kỳ (mỗi 60 giây, dưới lock), không
  tích tụ vô hạn theo số IP.
- IP lấy từ `request.client.host` trực tiếp; **không** tin
  `X-Forwarded-For` tuỳ ý. Mỗi process có limiter riêng (không Redis).
- `/health`, `/stats`, `/documents`, `/examples` và static **không** bị giới hạn.
- Không áp dụng cho môi trường nhiều process/instance; khi triển khai sau
  proxy cần cấu hình `--proxy-headers`/trusted proxy riêng — chưa kiểm thử.

## Miền cấu hình

| Biến | Miền | Ý nghĩa |
|---|---|---|
| `LEGAL_RAG_CACHE_MAX_SIZE` | `>= 0` | `0` tắt cache; mặc định `100` |
| `LEGAL_RAG_RATE_LIMIT_PER_MINUTE` | `>= 1` | mặc định `60`; `0`/số âm bị từ chối |

`Settings.__post_init__` và `create_app()` đều validate để lỗi cấu hình nổ
ngay khi khởi tạo, không đợi request đầu sau truy hồi/LLM.

## Hợp đồng latency

- `latency_ms` **luôn** là thời gian sinh câu trả lời ở lần đầu (provenance),
  không đổi khi hit.
- Hit trả thêm `cached: true` và `cache_age_ms` (tuổi entry tại thời điểm trả).
- UI hiển thị badge **Cached**, nhãn **sinh gốc … ms**, **cache … s** và
  **phản hồi … ms** (đo bằng `performance.now()` phía browser). Không trình bày
  `latency_ms` gốc như thời gian của hit.

## Bằng chứng HTTP thật

### Run mới trên candidate tích hợp A3

Nguồn:
[`cache_runs/20261205T140418Z/cache_evidence.json`](cache_runs/20261205T140418Z/cache_evidence.json).
Run dùng bộ B4 chính thức (#30, revision `b1d9520`, SHA256
`22a343f65765c1db6b5fc772fc22483cd743b7250a8622e76c7dec09a9184611`),
8 câu trả lời được đầu tiên (`d01`–`d08`) và lặp 10 lần `d01` để đo hit.
Script spawn server mới, chờ TCP mở (prewarm xong) rồi mới gửi request.

| Trường hợp | n | mean | p50 | p95 |
|---|---:|---:|---:|---:|
| Cache miss | 8 | 158,7 ms | 110,6 ms | 524,9 ms |
| Cache hit | 10 | 3,1 ms | 3,3 ms | 3,7 ms |

- `git.commit = server_git_commit = 0bd27d9` (dirty do file dataset B4 tạm
  chưa được commit trên nhánh A5); `index_version=8ea5b356f433`;
  `mode=extractive`, `embedder=auto` → manifest MiniLM; `cache_max_size=100`,
  `rate_limit_per_minute=60`; cache size sau đo = 8.
- Hợp đồng đã kiểm và **đều đạt**: miss `cached=false`; hit `cached=true` +
  `cache_age_ms`; `latency_ms` của hit bằng lần sinh gốc; miss có answer.
- Artifact ghi dataset SHA256, danh sách ID/câu hỏi, effective config đọc từ
  `/health`, môi trường Python/OS và thời gian sinh. Script trả mã khác 0 nếu
  contract không đạt.

### Artifact lịch sử (giữ nguyên)

Nguồn: [`cache_evidence.json`](cache_evidence.json), sinh bằng
`python scripts/measure_cache_api.py --port 8774` tại `78fac24`.

| Trường hợp | n | mean | p50 | p95 |
|---|---:|---:|---:|---:|
| Cache miss | 8 | 79,4 ms | 75,7 ms | 140,0 ms |
| Cache hit | 10 | 2,4 ms | 2,2 ms | 3,4 ms |

Không dùng artifact lịch sử để thay thế run mới, và **không** dùng số hit để
chứng minh cold-start A3 (#23).

## Tái lập

```powershell
# B4 chưa gộp vào nhánh này: trỏ --questions tới bản demo_questions.jsonl của #30.
python scripts/measure_cache_api.py --port 8774 `
  --questions <duong-dan>/data/eval/demo_questions.jsonl `
  --run-label "B4 official demo questions; A3 integrated candidate"

# Sau khi B4 vào main, bỏ --questions để dùng mặc định
# data/eval/demo_questions.jsonl. Output mặc định:
# docs/demo/cache_runs/<UTC timestamp>/cache_evidence.json
python scripts/measure_cache_api.py --port 8774
```

Script kiểm tra dataset/output/cổng **trước khi spawn server**, không ghi đè
artifact cũ, và thoát mã khác 0 nếu contract miss/hit sai.

## Kiểm thử

```powershell
python -m pytest tests -q
python -m pytest tests/test_api_cache.py tests/test_measure_cache_api.py tests/test_end_to_end.py -q
```

Kết quả trên nhánh tích hợp: **147 passed, 4 failed**. Bốn failure nằm trong
`tests/test_chunker.py` (`context_header`, long-clause split, overlap và token
proxy) và **đã tồn tại sẵn trên `main`**, không liên quan cache/rate limit.
Focused cache/rate-limit + API: **71 passed**.

Test HTTP boundary (`tests/test_end_to_end.py`): quota chung gồm cache hit/miss,
429 trước answerer/retrieval, reset sau 60 giây bằng đồng hồ giả, IP khác độc
lập, cache online/offline tách biệt, fallback lỗi LLM không được cache và LLM
được gọi lại khi phục hồi.
Test đơn vị (`tests/test_api_cache.py`): overwrite recency, size/eviction, cache
0 tắt, từ chối tham số âm, env `-1/0/1/default`, dọn 1000 IP hết hạn.

## Chưa kiểm thử

- Badge Cached trên browser thật: **NOT_RUN** (mới có test backend/JS).
- Nhiều process/instance, proxy/tunnel thật, Redis: **NOT_RUN** (ngoài MVP).

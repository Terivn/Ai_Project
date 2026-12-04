# Cache + rate limit API (A5 / #20)

**Ngày:** 04/12/2026 · **Nhánh:** `feat/w1-a5-cache-ratelimit`
**Commit đo:** `78fac24` · **Chỉ mục:** `index_version=8ea5b356f433`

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

Nguồn: [`cache_evidence.json`](cache_evidence.json), sinh bằng
`python scripts/measure_cache_api.py --port 8774`. Script spawn server mới,
chờ TCP mở (prewarm xong), rồi gửi 8 câu **khác nhau** (miss) và lặp 10 lần
một câu (hit).

| Trường hợp | n | mean | p50 | p95 |
|---|---:|---:|---:|---:|
| Cache miss | 8 | 79,4 ms | 75,7 ms | 140,0 ms |
| Cache hit | 10 | 2,4 ms | 2,2 ms | 3,4 ms |

- `server_git_commit = script_git_commit = 78fac24`; `index_version=8ea5b356f433`;
  `cache_max_size=100`, `rate_limit_per_minute=60`; cache size sau đo = 8.
- Hợp đồng đã kiểm: miss `cached=false`; hit `cached=true` + `cache_age_ms`;
  `latency_ms` của hit bằng lần sinh gốc.
- **Không** dùng số hit để chứng minh cold-start A3 (#23).

## Kiểm thử

```powershell
python -m pytest tests -q          # 106 passed
python scripts/measure_cache_api.py --port 8774
```

Test HTTP boundary (`tests/test_end_to_end.py`): quota chung gồm cache hit/miss,
429 trước answerer/retrieval, reset sau 60 giây bằng đồng hồ giả, IP khác độc
lập, cache online/offline tách biệt, fallback lỗi LLM không được cache và LLM
được gọi lại khi phục hồi.
Test đơn vị (`tests/test_api_cache.py`): overwrite recency, size/eviction, cache
0 tắt, từ chối tham số âm, env `-1/0/1/default`, dọn 1000 IP hết hạn.

## Chưa kiểm thử

- Badge Cached trên browser thật: **NOT_RUN** (mới có test backend/JS).
- Nhiều process/instance, proxy/tunnel thật, Redis: **NOT_RUN** (ngoài MVP).

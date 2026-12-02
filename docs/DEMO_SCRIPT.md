# Kịch bản Demo Legal-RAG (5–7 phút)

**Phiên bản:** 1.0 · **Ngày:** 29/11/2026 · **Nhánh:** `docs/w1-a4-demo-video`

---

## Tổng quan

| Mục | Nội dung |
|---|---|
| Thời lượng | 5–7 phút |
| Người quay | Owner A (Terivn) |
| Chế độ demo | Offline (`extractive`) + backup online |
| Phương án dự phòng | Mất mạng → offline extractive; LLM lỗi → fallback tự động |
| Công cụ | OBS Studio 1080p, voiceover tiếng Việt, phụ đề .srt |

---

## Cấu trúc video

### 0:00–0:45 — Vấn đề + Mục tiêu (45s)

```
[Voiceover, overlay đồ hoạ]
```

**Nội dung:**
- Giới thiệu: "Hệ thống hỏi đáp văn bản pháp luật Việt Nam bằng RAG"
- Vấn đề: văn bản luật dài, khó tra cứu, nhiều người không biết Điều nào áp dụng
- Mục tiêu: nhập câu hỏi tiếng Việt tự nhiên → nhận câu trả lời kèm trích dẫn Điều luật
- Chạy offline, không cần API key

**B-roll:** giao diện ban đầu, không có câu hỏi

### 0:45–1:30 — Kiến trúc + Corpus (45s)

```
[Screen capture: kiến trúc hệ thống]
```

**Nội dung:**
- Pipeline: PDF/HTML → chuẩn hoá → phân tích cấu trúc (Chương/Mục/Điều/Khoản) → chunk
- Chỉ mục: BM25 tiếng Việt (giữ dấu + bỏ dấu + bigram) + dense embedding (MiniLM đa ngữ)
- Fusion: Reciprocal Rank Fusion (k=60) → Heuristic rerank
- Generator: extractive (mặc định) hoặc LLM (tuỳ chọn)
- Demo trên **7 văn bản luật** đang hiệu lực:
  - Lao động, Đất đai, Nhà ở, Căn cước, Bảo hiểm xã hội, Hôn nhân gia đình, Doanh nghiệp
  - **1.216 Điều**, **3.281 chunk** chỉ mục

**B-roll:** sơ đồ kiến trúc từ `docs/ARCHITECTURE.md`

### 1:30–5:30 — Demo 8 câu hỏi (4 phút)

Chạy trên **http://127.0.0.1:8000/**, chế độ offline (`LEGAL_RAG_LLM_PROVIDER=extractive`).

#### Câu 1 (dễ, 30s) — Nghỉ hằng năm
> *"Người lao động làm việc đủ 12 tháng cho một người sử dụng lao động được nghỉ hằng năm bao nhiêu ngày?"*

- Kết quả: trả lời ngay, trích Điều 113 BLLĐ 2019: "12 ngày làm việc" (hoặc 14/16 ngày nếu làm việc nặng nhọc)
- 📍 **Điểm nhấn:** trích dẫn đúng Điều + khoản

#### Câu 2 (dễ, 30s) — Thai sản
> *"Lao động nữ được nghỉ thai sản trước và sau khi sinh con bao lâu?"*

- Kết quả: "06 tháng", Điều 139 BLLĐ 2019
- 📍 **Điểm nhấn:** confidence bar xanh, mode badge "Trích xuất", có URL nguồn

#### Câu 3 (trung bình, 30s) — Căn cước
> *"Công dân phải thực hiện cấp đổi thẻ căn cước khi đủ bao nhiêu tuổi?"*

- Kết quả: Điều 21 Luật Căn cước 2023
- 📍 **Điểm nhấn:** nhận diện doc_hint (Luật Căn cước) → lookup chính xác

#### Câu 4 (2 Điều vàng, 40s) — Lương hưu
> *"Mức lương hưu hằng tháng tối đa là bao nhiêu phần trăm?"*

- Kết quả: Điều 66 và Điều 99 Luật BHXH 2024 → "tối đa 75%"
- 📍 **Điểm nhấn:** article ranking gom đúng cả 2 Điều, recall@10 = 1.0

#### Câu 5 (không dấu, 30s) — Nghỉ thai sản
> *"Lao dong nu duoc nghi thai san bao lau?"*

- Kết quả: "06 tháng", Điều 139 BLLĐ 2019
- 📍 **Điểm nhấn:** xử lý không dấu → vẫn tìm đúng (index giữ cả có dấu + bỏ dấu)

#### Câu 6 (hard OOD, 30s) — Thời tiết
> *"Thời tiết Hà Nội ngày mai thế nào?"*

- Kết quả: từ chối với confidence thấp, refusal badge
- 📍 **Điểm nhấn:** "hệ thống biết mình không biết" → 5/5 câu ngoài miền bị từ chối đúng

#### Câu 7 (2 Điều vàng, 40s) — Trợ cấp một lần khi nghỉ hưu
> *"Lao động nam có thời gian đóng bảo hiểm xã hội cao hơn bao nhiêu năm thì được hưởng trợ cấp một lần khi nghỉ hưu?"*

- Kết quả: Điều 68 và Điều 100 Luật BHXH 2024 → "cao hơn 35 năm" (nam), "cao hơn 30 năm" (nữ)
- 📍 **Điểm nhấn:** hai Điều vàng đều nằm trong top-2, citation F1 = 1.0 cho câu này

#### Câu 8 (tổng hợp, 30s) — LLM vs extractive (nếu có LLM)
> *"Người lao động tham gia bảo hiểm xã hội bắt buộc cần có thời gian đóng bao nhiêu năm để được hưởng lương hưu?"*

- Chế độ offline: trả lời extractive
- Nếu bấm nút "LLM" (có API key): LLM diễn đạt lại mượt hơn
- 📍 **Điểm nhấn:** toggle chế độ, so sánh mức độ tự nhiên

> **Note:** Trên baseline cũ, câu 8 truy hồi Điều 70 thay vì 64. Sau #12/#22,
> Điều 64 đứng top-1 **và** citation cũng là Điều 64 (R-02). Nếu demo trên `main`
> trước khi #22 merge, ghi rõ giới hạn baseline.

### 5:30–7:00 — Số liệu + Hạn chế + Hướng phát triển (90s)

**Số liệu sau #12 (PR #22), trên 25 câu trả lời được, k=10, offline:**

> Nếu demo trước khi #22 merge, dùng baseline: Recall@10 0.96, MRR 0.933,
> nDCG 0.94, Hit@1 0.92, Citation F1 0.907.

| Thước đo | Kết quả |
|---|---:|
| Recall@10 | **1.00** |
| MRR@10 | **0.97** |
| nDCG@10 | **0.98** |
| Hit@1 | **0.96** |
| Citation F1 | **0.96** |
| Từ chối (5 câu ngoài miền) | **100%** |
| Độ trễ trung bình | **93 ms** |

**Hạn chế:**
- Chỉ 7 luật; câu ngoài phạm vi bị từ chối
- Bộ vàng 30 câu nhỏ, tự soạn → cần benchmark độc lập
- Chưa xử lý bảng biểu, phụ lục, văn bản hợp nhất
- Chế độ LLM phụ thuộc API key và chất lượng model
- q25 (góp vốn công ty TNHH hai thành viên) vẫn xếp Điều 204 trên Điều 47;
  không dùng câu này trong demo chính, chỉ nêu như hạn chế đã biết

**Hướng phát triển:**
- Mở rộng corpus (thêm nghị định, thông tư)
- Fine-tune embedder với synthetic queries
- Cache/rate limit cho API
- Reranker chéo (cross-encoder) để nâng độ chính xác

> **Backup video:** q20 giờ đã đúng cả truy hồi lẫn citation (Điều 64). Nếu vẫn
> thấy câu trả lời lệch Điều, nói: "Đây là giới hạn còn lại ở bước chọn ngữ
> cảnh/sinh câu trả lời; truy hồi đã đúng Điều 64."

---

## Chuẩn bị trước khi quay

### Check list

- [ ] `git checkout docs/w1-a4-demo-video`
- [ ] `python -m pytest tests -q` (tất cả pass)
- [ ] `python -m legal_rag eval` (ghi lại số liệu mới nhất)
- [ ] `$env:LEGAL_RAG_LLM_PROVIDER="extractive"`
- [ ] `python -m legal_rag serve --port 8000`
- [ ] Mở http://127.0.0.1:8000/ và kiểm tra từng câu trong kịch bản
- [ ] Test offline: ngắt mạng, hỏi → vẫn trả lời
- [ ] Test fallback: set `LEGAL_RAG_LLM_PROVIDER="openai"` + key sai → fallback về extractive
- [ ] Test refusal: hỏi "Thời tiết Hà Nội ngày mai thế nào?" → từ chối

### Cấu hình quay

- **OBS Studio:** 1920×1080, 30 fps, bitrate 8000 kbps
- **Window capture:** trình duyệt Edge/Chrome, ẩn bookmark bar
- **Mic:** voiceover riêng, không thu âm từ webcam
- **Phụ đề:** tạo file .srt sau khi dựng

---

## Kịch bản backup

| Sự cố | Phương án |
|---|---|
| Mất mạng | Chế độ offline mặc định (extractive) vẫn chạy |
| LLM API key hết hạn | Fallback tự động → extractive |
| Index thiếu | `python -m legal_rag build-index` (2 phút) |
| Laptop crash | Pre-record B-roll riêng, có thể ghép sau |
| Q25 sai vẫn sai | Nói rõ giới hạn, không bỏ qua (không dùng trong demo chính) |

---

## Lịch quay

| Ngày | Mốc | Sản phẩm |
|---|---|---|
| D4 (29/11) | Quay B-roll + giao diện | video B-roll, ảnh chụp |
| D5 (30/11) | Quay demo chính | phần thân video |
| D6 (1/12) sáng | Chèn số liệu cuối, xuất bản | video hoàn chỉnh |
| D6 (1/12) chiều | Rehearsal lần 2 + Q&A | video cuối + cheat sheet |

---

## Q&A Cheat Sheet (10 câu)

| # | Câu hỏi | Trả lời ngắn |
|---|---|---|
| 1 | Hệ thống dùng LLM gì? | Mặc định không dùng LLM. Tuỳ chọn: OpenAI GPT-4o-mini / Ollama. |
| 2 | Tại sao không cần API key? | Chế độ extractive trích câu trực tiếp từ văn bản, không gọi mạng. |
| 3 | Corpus gồm những luật nào? | 7 luật: Đất đai, Lao động, Nhà ở, Căn cước, BHXH, HN&GĐ, Doanh nghiệp. |
| 4 | Đã thử với bao nhiêu câu hỏi? | 25 câu trong miền + 5 câu ngoài miền. |
| 5 | Recall@10 đạt bao nhiêu? | 1.00 sau #12 (baseline 0.96); tất cả 25 câu đều có Điều vàng trong top-10. |
| 6 | Khi nào hệ thống từ chối? | Khi confidence < 0.60 hoặc LLM không trả lời được. |
| 7 | Hệ thống chạy được trên máy nào? | CPU đơn, RAM 8 GB, Python 3.11+. Đã test trên Windows 11. |
| 8 | Có thể mở rộng thêm văn bản không? | Có: thêm file PDF/HTML vào `data/raw/`, chạy `python -m legal_rag ingest` + `build-index`. |
| 9 | So với ChatGPT? | Không generic, chỉ trả lời về 7 luật này. Nhưng offline, miễn phí, có trích dẫn. |
| 10 | Hướng phát triển tiếp theo? | Mở rộng corpus, fine-tune embedder, cross-encoder reranker, cache API. |
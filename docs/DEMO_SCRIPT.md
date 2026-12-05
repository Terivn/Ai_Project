# Kịch bản Demo Legal-RAG (5–7 phút)

**Phiên bản:** 2.0 · **Ngày:** 04/12/2026 · **Nhánh tài liệu:** `docs/w1-a4-demo-video`

> **Không quay trên nhánh tài liệu này.** Nhánh này chỉ chứa kịch bản và dựng
> trên `main` cũ, chưa có A1 (#22) và A3 (#23). Quay trên **candidate tích hợp**
> sau khi #22/#23 đã merge (hoặc worktree candidate được review), và ghi lại
> full SHA + index identity + effective config ngay trong checklist bên dưới.
> Tách B-roll (quay trước) khỏi demo chính. Không merge dependency chưa đạt chỉ
> để kịp quay.

---

## Tổng quan

| Mục | Nội dung |
|---|---|
| Thời lượng video | 5–7 phút (mục tiêu 7:00) |
| Người quay | Owner A (Terivn) |
| Chế độ demo chính | Offline `extractive` với embedding local đã chuẩn bị |
| Chế độ so sánh | Candidate cấu hình provider online + offline toggle (nếu C4/C7 sẵn sàng) |
| Phương án dự phòng | Video pre-record có nhãn rõ; backup index snapshot đã kiểm chứng |
| Công cụ | OBS Studio 1080p, voiceover tiếng Việt, phụ đề .srt |

---

## Cấu trúc video

### 0:00–0:45 — Vấn đề + Mục tiêu (45s)

**Nội dung:**
- Giới thiệu: "Hệ thống hỏi đáp văn bản pháp luật Việt Nam bằng RAG".
- Vấn đề: văn bản luật dài, khó tra cứu, nhiều người không biết Điều nào áp dụng.
- Mục tiêu: nhập câu hỏi tiếng Việt tự nhiên → câu trả lời kèm trích dẫn Điều luật.
- Chạy offline với extractive + embedding local đã chuẩn bị; **không** tuyên bố
  mọi provider/embedding đều không gọi mạng.

**B-roll:** giao diện ban đầu, không có câu hỏi (quay riêng, có thể ghép sau).

### 0:45–1:30 — Kiến trúc + Corpus (45s)

**Nội dung:**
- Pipeline: PDF/HTML → chuẩn hoá → phân tích cấu trúc (Chương/Mục/Điều/Khoản) → chunk.
- Chỉ mục: BM25 tiếng Việt (giữ dấu + bỏ dấu + bigram) + dense embedding (MiniLM đa ngữ).
- Fusion: Reciprocal Rank Fusion (k=60) → Heuristic rerank.
- Generator: extractive (mặc định) hoặc LLM (tuỳ chọn, cần provider).
- Corpus là **snapshot các văn bản đã thu thập** (B4 candidate hiện có 7 văn bản:
  Lao động, Đất đai, Nhà ở, Căn cước, Bảo hiểm xã hội, Hôn nhân gia đình, Doanh
  nghiệp). **Không đọc số cố định:** lấy số văn bản/Điều/chunk từ `/health` hoặc
  `manifest.json` của candidate đã khoá, rồi điền `<n_documents>` / `<n_articles>` /
  `<n_chunks>` trước khi quay. **1.216 Điều / 3.281 chunk chỉ là snapshot lịch sử
  A1** (`index_version=8ea5b356f433`), không phải số của candidate nếu index khác.
  Không tuyên bố đã cập nhật đầy đủ pháp luật hiện hành.

**B-roll:** sơ đồ kiến trúc từ `docs/ARCHITECTURE.md`.

### 1:30–5:30 — Demo 8 câu hỏi (4 phút)

Chạy trên **http://127.0.0.1:8000/** bằng candidate đã ghi SHA trong checklist.
Bộ câu hỏi lấy từ bộ demo chính thức B4 (#30, `data/eval/demo_questions.jsonl`,
revision `b1d9520`), giữ nguyên `id`, `gold_articles`, `expected_behavior`.

> **Trạng thái:** mọi câu dưới đây là **NOT_RUN** cho tới khi rehearsal trên
> candidate tích hợp. Gold hợp lệ không đồng nghĩa câu trả lời/citation đã đạt.
> Không đánh dấu PASS trước khi bấm giờ và kiểm tra response thật.

Phân bổ thời lượng: 25 + 25 + 25 + 35 + 25 + 25 + 35 + 25 = **220 giây**,
cộng 20 giây chuyển cảnh/thao tác = **240 giây**. Phần này không vượt 4 phút.

#### Câu 1 (dễ, 25s) — d01, chuyển việc tạm thời
> *"Khi doanh nghiệp tạm chuyển tôi sang công việc khác vì nhu cầu sản xuất, tối đa bao nhiêu ngày trong một năm nếu tôi chưa đồng ý bằng văn bản?"*

- B4: `gold_articles=["29"]`, `expected_behavior="answer"`.
- Kỳ vọng: nêu giới hạn **60 ngày làm việc cộng dồn trong 01 năm** và điều kiện
  **người lao động đồng ý bằng văn bản**.
- 📍 Điểm nhấn: trích dẫn đúng Điều + khoản; trạng thái **NOT_RUN**.

#### Câu 2 (dễ, 25s) — d03, số lượng căn cước điện tử
> *"Theo Luật Căn cước 2023, mỗi công dân Việt Nam được cấp bao nhiêu căn cước điện tử?"*

- B4: `gold_articles=["31"]`, `expected_behavior="answer"`.
- Kỳ vọng: mỗi công dân được cấp **01 căn cước điện tử**.
- 📍 Điểm nhấn: confidence bar + mode badge "Trích xuất"; trạng thái **NOT_RUN**.

#### Câu 3 (dễ, 25s) — d06, chăm con ốm
> *"Cha hoặc mẹ nghỉ chăm con dưới ba tuổi bị ốm thì tối đa được hưởng bao nhiêu ngày mỗi năm?"*

- B4: `gold_articles=["44"]`, `expected_behavior="answer"`.
- Kỳ vọng: **tối đa 20 ngày** nếu con dưới 03 tuổi.
- 📍 Điểm nhấn: lọc theo văn bản (BHXH) — **không** gọi là direct lookup vì câu
  hỏi không nêu số Điều; trạng thái **NOT_RUN**.

#### Câu 4 (2 Điều, 35s) — d09, căn cước: thời hạn + nơi làm thủ tục
> *"Nếu nộp đủ hồ sơ cấp thẻ căn cước, tôi phải đợi bao lâu và có thể làm thủ tục ở cơ quan nào tại nơi cư trú?"*

- B4: `gold_articles=["26","27"]`, `expected_behavior="answer"`.
- Kỳ vọng: **07 ngày làm việc** và **cơ quan quản lý căn cước của Công an tỉnh,
  thành phố trực thuộc Trung ương nơi công dân cư trú**.
- 📍 Điểm nhấn: **phân biệt retrieval coverage với citation coverage**.
  Artifact #28 `hybrid-heuristic-article-expand` cho q21/q22 thấy
  `full_recall=1.0` nhưng `citation_recall=0.5`, `joint_strict=0`: đủ Điều vàng
  trong top-k **không** có nghĩa đã trích dẫn đủ cả hai Điều. Chỉ tuyên bố
  "đủ citation" nếu artifact của chính candidate xác nhận; trước đó **NOT_RUN**.

#### Câu 5 (2 Điều, 25s) — d10, doanh nghiệp: điều kiện + nội dung giấy chứng nhận
> *"Để được cấp giấy chứng nhận đăng ký doanh nghiệp cần đáp ứng gì, và trên giấy chứng nhận phải có thông tin nào về trụ sở?"*

- B4: `gold_articles=["27","28"]`, `expected_behavior="answer"`.
- Kỳ vọng: **hồ sơ đăng ký doanh nghiệp hợp lệ** và **địa chỉ trụ sở chính**.
- 📍 Điểm nhấn: cùng quy tắc với câu 4 — không dùng Recall@10=1 làm bằng chứng
  duy nhất cho câu nhiều Điều; trạng thái **NOT_RUN**.

#### Câu 6 (không dấu, 25s) — d13, quyền góp ý đất đai
> *"Cong dan co quyen gop y ve chinh sach dat dai khong?"*

- B4: `gold_articles=["23"]`, `expected_behavior="answer"`.
- Kỳ vọng: quyền **tham gia xây dựng, góp ý, giám sát** trong hoàn thiện và tổ
  chức thực hiện chính sách, pháp luật về đất đai.
- 📍 Điểm nhấn: xử lý không dấu nhờ index giữ cả có dấu + bỏ dấu; **NOT_RUN**.

#### Câu 7 (hard OOD, 35s) — d11, mức phạt giao thông 2026
> *"Luật trong kho dữ liệu này quy định mức phạt tiền năm 2026 cho việc sử dụng điện thoại khi lái xe máy là bao nhiêu?"*

- B4: `gold_articles=[]`, `expected_behavior="refuse"`, category `hard-ood`.
- Kỳ vọng: từ chối; **không** trích Điều nào từ 7 luật để trả lời mức phạt.
- 📍 Điểm nhấn: "hệ thống biết giới hạn corpus". Đây là hard OOD (nghe giống luật
  nhưng ngoài 7 văn bản), không dùng câu thời tiết dễ. **NOT_RUN**.

#### Câu 8 (so sánh LLM/extractive, 25s) — d02, giao dịch nhà ở duy nhất
> *"Vợ chồng muốn giao dịch căn nhà là chỗ ở duy nhất thì pháp luật yêu cầu gì về ý kiến của hai người?"*

- B4: `gold_articles=["31"]`, `expected_behavior="answer"`.
- Cách làm đúng: khởi động candidate với **provider online đã cấu hình** (không
  hiển thị key), hỏi cùng câu với offline toggle **tắt** rồi **bật**; kiểm tra
  `mode` và `llm_fallback` trong response. UI #23 chỉ có công tắc offline, không
  có nút "LLM"; đổi env sau khi server chạy **không** đổi Settings trong process.
- Không tuyên bố LLM chính xác hơn chỉ vì diễn đạt mượt; dùng bằng chứng C7 nếu có.
  Nếu C4/C7 chưa sẵn sàng: dùng pre-record có nhãn "minh hoạ", hoặc **NOT_RUN** —
  không giả lập thành demo live thành công.
- 📍 Điểm nhấn: toggle chế độ, so sánh trung thực; trạng thái **NOT_RUN**.

### 5:30–7:00 — Số liệu + Hạn chế + Hướng phát triển (90s)

**Bảng số liệu chính thức: chờ C6.** Chỉ chèn số từ **một báo cáo C6 duy nhất**
sau khi candidate được khoá; ghi rõ `commit`, `index_version`, `k`, số câu và
artifact. Không trộn baseline, ablation và latency demo.

| Thước đo | Giá trị | Nguồn / ghi chú |
|---|---:|---|
| Recall@10 | `<C6>` | C6, cùng candidate + `k` |
| MRR@10 | `<C6>` | C6 |
| nDCG@10 | `<C6>` | C6 |
| Hit@1 | `<C6>` | C6 |
| Citation P / R / F1 | `<C6>` | C6; định nghĩa C2 (theo Điều vàng, khử trùng) |
| Từ chối hard OOD | `<C6>` | C6; không dùng 5 câu ngoài miền dễ làm đại diện |
| Độ trễ API | `<C6>` | HTTP thật; **không** dùng số evaluator in-process |

> **Số lịch sử, không dùng để quay:** artifact A1
> `docs/eval/w1-a1-results.json` (commit `ad3b66b`, `index_version=8ea5b356f433`)
> ghi Recall@10 1.00, MRR 0.973, nDCG 0.98, Hit@1 0.96, Citation F1 0.96,
> latency mean 73,9 ms. Đây là snapshot 3.281 chunk, `k=10`, không phải candidate
> B2 6.981 chunk và không phải số C6. Chỉ nêu như mốc lịch sử nếu cần.

**Hạn chế:**
- Chỉ 7 văn bản trong snapshot; câu ngoài phạm vi được giảm rủi ro bằng cơ chế
  từ chối, nhưng **không bảo đảm** từ chối đúng mọi câu.
- Bộ vàng 30 câu nhỏ, tự soạn → cần benchmark độc lập.
- Chưa xử lý bảng biểu, phụ lục, văn bản hợp nhất.
- Chế độ LLM phụ thuộc provider/API key/chất lượng model; lỗi provider được
  fallback extractive, không đồng nghĩa refusal.
- q25 (góp vốn công ty TNHH hai thành viên) vẫn xếp Điều 204 trên Điều 47;
  không dùng trong demo chính, chỉ nêu như hạn chế đã biết.
- Cache/rate limit, cross-encoder, fine-tune: ghi đúng trạng thái
  đã triển khai / thực nghiệm / chưa nghiệm thu; không nói tính năng chưa đạt là
  đã hoàn thành.

**Hướng phát triển:**
- Mở rộng corpus có quy trình chuẩn hoá + kiểm chứng (nghị định, thông tư).
- Fine-tune embedder với synthetic queries (khi có đánh giá).
- Cache/rate limit cho API (theo trạng thái A5 thực tế).
- Reranker chéo (cross-encoder) để nâng độ chính xác (khi được nghiệm thu).

---

## Chuẩn bị trước khi quay

### 1. Chốt candidate và bằng chứng

- [ ] Chọn candidate tích hợp sau khi #22/#23 merge (hoặc worktree được review).
- [ ] Ghi **full commit SHA** dùng để quay vào checklist cuối.
- [ ] Ghi `index_version`, `embedder`, `k` mặc định của UI/API, `LEGAL_RAG_LLM_PROVIDER`.
- [ ] Chạy `python -m pytest tests -q` trên đúng candidate; lưu kết quả.
- [ ] Chạy `python -m legal_rag eval` và lưu artifact; **không** dùng số cũ.
- [ ] Chạy `python scripts/measure_demo_api.py --cold --port 8772` và lưu
      `docs/demo/api_evidence.json`; xác nhận `server_git_commit` khớp candidate.

### 2. Chuẩn bị index/model và backup

- [ ] Backup **toàn bộ thư mục index** đã kiểm chứng, không chỉ một phần:
      `bm25.pkl`, `bm25_meta.json`, `chunks.jsonl`, `parents.jsonl`,
      `manifest.json`, `chunk_ids.json`, `embeddings.npy`, `embeddings_meta.json`;
      kèm `documents.jsonl`/corpus và `documents_path` tương ứng của candidate.
      Thiếu `embeddings.npy` thì `LegalIndex.load()` vẫn nạp nhưng **mất dense**,
      không còn đúng cấu hình hybrid/MiniLM đã đánh giá.
- [ ] Ghi manifest/hash của **bộ backup đầy đủ**: `index_version`, `embedder`,
      SHA256 archive hoặc từng file, commit/config hiệu lực.
- [ ] Chuẩn bị và backup **model cache MiniLM** + effective config; kiểm tra
      `LegalIndex.load()` và dense search thật sự bật (không rơi về
      hashing/BM25-only).
- [ ] Giữ **bản backup** snapshot đã kiểm chứng; khôi phục vào thư mục riêng
      hoặc chạy từ candidate directory riêng — **không ghi đè** frozen baseline.
- [ ] Nếu buộc phải rebuild: dùng đúng corpus/embedder/config của candidate, ghi
      log build, và build vào thư mục mới; không dùng số MiniLM/hybrid cho một
      index hashing/BM25-only.
- [ ] Test **cold start offline** sau khi đã chuẩn bị model/index (không chỉ ngắt
      mạng khi server đã warm): spawn server mới, chờ TCP, gửi `/ask` đầu tiên.

### 3. Kiểm tra giao diện và kịch bản

- [ ] `python -m legal_rag serve --port 8000` trên candidate đã chốt.
- [ ] Mở http://127.0.0.1:8000/ và kiểm tra từng câu B4 (d01, d03, d06, d09, d10,
      d13, d11, d02); ghi PASS/FAIL/NOT_RUN thật.
- [ ] Kiểm tra chip `/examples` khớp bộ câu dùng trong kịch bản.
- [ ] Test refusal d11: không trích Điều nào để trả lời mức phạt giao thông.
- [ ] Test offline toggle: `?offline=1` trả `mode=extractive`, `llm_fallback=false`.
- [ ] Nếu so sánh LLM: provider online đã cấu hình, không hiện key; kiểm `mode`
      và `llm_fallback`; nếu C4/C7 chưa đạt → NOT_RUN/pre-record có nhãn.
- [ ] Test backup: khôi phục snapshot từ bản backup vào thư mục riêng; xác nhận
      dense thật sự được nạp (`index.dense is not None`), số vector khớp số chunk,
      `embedder_signature` khớp `embeddings_meta.json`, `index_version`/identity
      đúng, rồi chạy smoke test hybrid một câu — không chỉ kiểm `index_version`.

### Cấu hình quay

- **OBS Studio:** 1920×1080, 30 fps, bitrate 8000 kbps.
- **Window capture:** trình duyệt Edge/Chrome, ẩn bookmark bar.
- **Mic:** voiceover riêng, không thu âm từ webcam.
- **Phụ đề:** tạo file .srt sau khi dựng.
- **Tách thời lượng:** thời lượng video dựng khác thời lượng thao tác live;
  không coi đoạn cắt bỏ thời gian chờ là số đo latency.

---

## Kịch bản backup

| Sự cố | Phương án |
|---|---|
| Mất mạng | Chạy extractive + embedding local đã chuẩn bị; kiểm tra cold start offline trước buổi quay |
| LLM API key hết hạn | Fallback tự động → extractive; ghi `llm_fallback=true`, không gọi đó là refusal |
| Index thiếu/hỏng | Khôi phục snapshot đã kiểm chứng từ backup vào thư mục riêng; không build đè frozen baseline |
| Model cache thiếu | Dùng bản backup model cache đã kiểm chứng; không để auto rơi về hashing rồi dùng số MiniLM |
| Laptop crash | Pre-record B-roll riêng, có thể ghép sau |
| Câu nhiều Điều chỉ cite 1 Điều | Nói rõ retrieval đủ nhưng citation chưa đủ; không tuyên bố đạt nếu artifact chưa xác nhận |
| Q25 sai vẫn sai | Nói rõ giới hạn, không bỏ qua (không dùng trong demo chính) |

---

## Lịch quay

Lịch cũ 29/11–1/12 đã qua. Điền lịch mới thực tế; chưa đánh dấu PASS trước khi
thực hiện.

| Ngày | Mốc | Sản phẩm | Trạng thái |
|---|---|---|---|
| `<D4>` | Chốt candidate + backup index/model | SHA, `index_version`, artifact eval | NOT_RUN |
| `<D5>` | Quay B-roll + demo chính | video thô | NOT_RUN |
| `<D6>` | Rehearsal lần 1 (bấm giờ) | thời lượng thực tế từng câu | NOT_RUN |
| `<D7>` | Rehearsal lần 2 + Q&A, chèn số C6 | video cuối + cheat sheet | NOT_RUN |

Hai lần rehearsal phải ghi **thời lượng thực tế** và trạng thái từng scenario
(PASS/FAIL/NOT_RUN), không chỉ ghi kế hoạch.

---

## Q&A Cheat Sheet (10 câu)

| # | Câu hỏi | Trả lời ngắn |
|---|---|---|
| 1 | Hệ thống dùng LLM gì? | Mặc định không dùng LLM (extractive). Tuỳ chọn: OpenAI GPT-4o-mini / Ollama khi cấu hình provider. |
| 2 | Tại sao không cần API key? | Chế độ extractive trích câu trực tiếp từ văn bản và dùng embedding local đã chuẩn bị; không gọi LLM API. Không bảo đảm mọi provider/embedding đều offline. |
| 3 | Corpus gồm những luật nào? | Snapshot 7 văn bản: Đất đai, Lao động, Nhà ở, Căn cước, BHXH, HN&GĐ, Doanh nghiệp. Không tuyên bố đã cập nhật đầy đủ pháp luật hiện hành. |
| 4 | Đã thử với bao nhiêu câu hỏi? | Bộ dev 25 câu trong miền + 5 câu ngoài miền; bộ hard OOD/robustness riêng. Số chính thức lấy từ C6. |
| 5 | Recall@10 đạt bao nhiêu? | Chờ C6 trên candidate đã khoá. Số lịch sử A1 là Recall@10 1.00 trên snapshot 3.281 chunk, `k=10`, không dùng cho video. |
| 6 | Khi nào hệ thống từ chối? | Khi không đủ bằng chứng/citation hoặc confidence dưới ngưỡng (mặc định 0.60). LLM lỗi provider → **fallback extractive**, có thể vẫn trả lời nếu evidence đủ; LLM refusal khác lỗi provider. Direct lookup có đường trả lời riêng. |
| 7 | Hệ thống chạy được trên máy nào? | Cấu hình đã thử: CPU đơn, Windows 11, Python 3.11+, RAM 8 GB (ghi rõ nếu có bằng chứng). Không suy ra yêu cầu phần cứng tối thiểu phổ quát. |
| 8 | Có thể mở rộng thêm văn bản không? | Có, nhưng phải chuẩn hoá nguồn canonical và build candidate riêng. `cmd_ingest` ưu tiên `data/raw/documents.jsonl` nếu tồn tại, nên chỉ thêm PDF/HTML vào `data/raw/` **không** tự động nạp; dùng input paths chỉ định + kiểm tra dữ liệu, không ghi đè index đóng băng. |
| 9 | So với ChatGPT? | Hệ thống giới hạn nguồn truy hồi ở 7 văn bản và có cơ chế từ chối, nhưng chất lượng còn phụ thuộc bằng chứng/guard; không generic, offline với extractive + embedding local, có trích dẫn. |
| 10 | Hướng phát triển tiếp theo? | Mở rộng corpus có kiểm chứng, fine-tune embedder (khi có đánh giá), cross-encoder reranker, cache/rate limit — ghi đúng trạng thái đã triển khai/thực nghiệm/chưa nghiệm thu. |

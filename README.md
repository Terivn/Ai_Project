# Legal-RAG — Hỏi đáp văn bản pháp luật Việt Nam bằng RAG

Hệ thống hỏi đáp tiếng Việt trên **văn bản pháp luật Việt Nam**, trả lời kèm
**trích dẫn theo Điều luật** và chạy được **hoàn toàn offline, không cần API key
LLM**. Câu trả lời mặc định được trích xuất trực tiếp từ ngữ liệu đã truy hồi;
LLM chỉ là tuỳ chọn để diễn đạt lại.

Thiết kế dựa trên ba tài liệu tham khảo:

| Tài liệu | Phần được vận dụng |
|---|---|
| Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, [arXiv:2005.11401](https://arxiv.org/abs/2005.11401) | Kiến trúc retriever → ngữ cảnh → generator; tách “bộ nhớ tham số” (LLM) khỏi “bộ nhớ phi tham số” (chỉ mục văn bản); trích dẫn nguồn |
| Manning, Raghavan, Schütze, *Introduction to Information Retrieval* (Ch. 8, 11) | BM25 Okapi, Recall@k / MRR / nDCG, đánh giá truy hồi |
| Pham et al., *Improving Vietnamese Legal Document Retrieval using Synthetic Data*, [arXiv:2412.00657](https://arxiv.org/abs/2412.00657) | Chunk theo cấu trúc pháp lý, truy vấn tổng hợp (doc2query), late interaction kiểu ColBERT, fine-tune embedder |

## Điểm nổi bật

- **Offline-first**: mặc định `extractive`, không gọi mạng; nếu không tải được
  mô hình embedding neural, hệ thống tự chuyển sang `HashingEmbedder`.
- **Trả lời có trích dẫn**: mỗi câu trả lời gắn với `doc_id`, số Điều, tên văn
  bản và URL nguồn.
- **Truy hồi lai**: BM25 tiếng Việt (giữ dấu + bỏ dấu + bigram) kết hợp dense
  cosine, hợp nhất bằng Reciprocal Rank Fusion (RRF, k = 60).
- **Chunking theo cấu trúc**: Chương → Mục → Điều → Khoản/Điểm; mỗi chunk có
  header ngữ cảnh; Điều dài lưu thêm bản `parent` (small-to-big).
- **Xử lý câu hỏi pháp luật**: nhận diện loại câu hỏi (thời hạn, số tiền, độ
  tuổi, thủ tục, định nghĩa, có/không), tham chiếu “Điều N”, tên luật, từ viết
  tắt/đồng nghĩa.
- **Từ chối khi thiếu căn cứ**: nếu độ tin cậy dưới ngưỡng, hệ thống trả lời
  “không đủ thông tin” thay vì bịa.
- **Giao diện web + API + CLI** bằng tiếng Việt; frontend tĩnh, không CDN.
- **Đánh giá tái lập được**: 25 câu hỏi có đáp án + 5 câu ngoài miền, báo cáo
  Markdown/JSON, 64 unit/integration test.

## Kết quả đánh giá hiện tại

Bộ vàng 30 câu (25 trả lời được, 5 ngoài miền), `k = 10`, chỉ mục 3.281 chunk:

| Nhóm | Thước đo | Kết quả |
|---|---|---:|
| Truy hồi | Recall@10 | **0,9600** |
| Truy hồi | Full recall@10 | **0,9600** |
| Truy hồi | MRR@10 | **0,9333** |
| Truy hồi | nDCG@10 | **0,9400** |
| Truy hồi | Hit@1 | **0,9200** |
| Trích dẫn | Precision / Recall / F1 | **0,92 / 0,92 / 0,92** |
| Câu trả lời | Tỷ lệ chứa thông tin vàng | **0,9600** |
| Từ chối | Độ chính xác câu ngoài miền | **1,0000** (5/5) |
| Độ trễ | Trung bình / p50 / p95 | **98,5 / 74,5 / 113,8 ms** |

Hai câu còn sai truy hồi Điều vàng được phân tích trung thực trong
[`docs/EVALUATION.md`](docs/EVALUATION.md): q20 (Điều 64) và q25 (Điều 47).
Không có số liệu ablation nào được tuyên bố khi chưa chạy thực nghiệm.

## Cài đặt

Yêu cầu: **Python 3.11+** (đã kiểm thử trên Python 3.14, Windows 11).

```powershell
cd E:\Ai_Project

# Tạo môi trường ảo (khuyến nghị)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

> Trên máy hiện tại, lệnh `python` trần có thể trỏ tới Windows Store alias.
> Dùng đường dẫn đầy đủ nếu cần:
>
> ```powershell
> $PY = "C:\Users\Dung\AppData\Local\Python\pythoncore-3.14-64\python.exe"
> & $PY -m legal_rag stats
> ```

Repo đã kèm corpus, chunk và chỉ mục trong `data/`. Nếu cần dựng lại từ đầu:

```powershell
# 1) Chuẩn hoá văn bản thô (đã có data/raw/documents.jsonl)
& $PY -m legal_rag ingest

# 2) Xây chỉ mục BM25 + dense (~1–2 phút trên CPU)
& $PY -m legal_rag build-index
```

`ingest` mặc định đọc `data/raw/documents.jsonl` (bản đã chuẩn hoá) để tránh
nạp trùng các tệp PDF/HTML gốc.

## Sử dụng nhanh

```powershell
& $PY -m legal_rag stats
& $PY -m legal_rag ask "Lao động nữ được nghỉ thai sản bao lâu?"
& $PY -m legal_rag search "thời hạn góp vốn" --top-k 5
& $PY -m legal_rag eval
& $PY -m legal_rag serve --port 8000
```

Mở http://127.0.0.1:8000/ để dùng giao diện tiếng Việt; tài liệu API tự sinh tại
http://127.0.0.1:8000/docs.

Ví dụ câu trả lời offline:

```text
Theo quy định tại Điều 139. Nghỉ thai sản – Bộ luật Lao động 2019 [1]:
- 1. Lao động nữ được nghỉ thai sản trước và sau khi sinh con là 06 tháng; ...
- 4. Trước khi hết thời gian nghỉ thai sản ...

Nguồn trích dẫn:
  [1] Bộ luật Lao động 2019 – Điều 139
      https://luatvietnam.vn/...
Độ tin cậy: 0.82 · chế độ: extractive · 625 ms
```

## Dữ liệu

7 văn bản luật đang có hiệu lực, toàn văn, nguồn công khai (Cổng TTĐT Chính phủ
và LuatVietnam):

| Văn bản | Số hiệu | Điều | Chunk |
|---|---|---:|---:|
| Luật Đất đai 2024 | 31/2024/QH15 | 260 | 1.001 |
| Bộ luật Lao động 2019 | 45/2019/QH14 | 220 | 375 |
| Luật Nhà ở 2023 | 27/2023/QH15 | 198 | 629 |
| Luật Căn cước 2023 | 26/2023/QH15 | 46 | 117 |
| Luật Bảo hiểm xã hội 2024 | 41/2024/QH15 | 141 | 357 |
| Luật Hôn nhân và gia đình 2014 | 52/2014/QH13 | 133 | 182 |
| Luật Doanh nghiệp 2020 | 59/2020/QH14 | 218 | 620 |
| **Tổng** | | **1.216** | **3.281** |

- `data/raw/`: PDF/HTML gốc và `documents.jsonl` đã chuẩn hoá.
- `data/corpus/`: `documents.jsonl`, `chunks.jsonl`.
- `data/index/`: BM25, embeddings, chunk/parent, manifest.
- `data/eval/`: bộ câu hỏi vàng và kết quả đánh giá.

Xem [baseline và provenance của index](docs/BASELINE.md) cùng [nguồn và trạng thái quyền sử dụng dữ liệu](docs/DATA.md). Candidate MiniLM B2 có 6.981 chunk, chưa thay baseline mặc định.

> Số chunk trong bảng là của chỉ mục kèm sẵn. Nếu chạy lại `ingest` trên
> `documents.jsonl` (vốn đã qua chuẩn hoá một lần), một vài ranh giới chunk có
> thể lệch do bước làm sạch chạy lại; tổng số chunk thay đổi khoảng vài đơn vị.
> Chất lượng truy hồi được đo trên chỉ mục kèm sẵn và có thể thay đổi nhẹ nếu
> bạn dựng lại.

## CLI

| Lệnh | Mô tả |
|---|---|
| `python -m legal_rag ingest [đường_dẫn…]` | Nạp văn bản, chuẩn hoá, phân tích cấu trúc, tạo chunk |
| `python -m legal_rag build-index [--doc2query]` | Xây BM25 + dense; tuỳ chọn thêm truy vấn tổng hợp |
| `python -m legal_rag ask "câu hỏi"` | Hỏi đáp kèm trích dẫn |
| `python -m legal_rag search "truy vấn"` | Chỉ truy hồi, in điểm và đoạn văn |
| `python -m legal_rag serve` | API FastAPI + giao diện web |
| `python -m legal_rag eval` | Chạy bộ đánh giá, ghi `results.json`/`results.md` |
| `python -m legal_rag synthetic` | Sinh truy vấn tổng hợp (rule-based) |
| `python -m legal_rag stats` | Thống kê corpus/chỉ mục |

Tuỳ chọn hữu ích: `--top-k`, `--doc <doc_id>` (lặp lại được), `--method
hybrid|bm25|dense`, `--reranker none|heuristic|late|cross`, `--embedder
auto|st|hashing|openai`, `--json`.

## API

| Phương thức | Đường dẫn | Mô tả |
|---|---|---|
| GET | `/` | Giao diện hỏi đáp |
| GET | `/health` | Trạng thái dịch vụ và chỉ mục |
| GET | `/stats` | Thống kê corpus |
| GET | `/documents` | Danh sách văn bản |
| GET | `/examples` | Câu hỏi mẫu |
| POST | `/ask` | `{question, top_k?, doc_ids?, method?, reranker?}` |
| GET/POST | `/search` | Truy hồi đoạn văn liên quan |

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask `
  -ContentType "application/json; charset=utf-8" `
  -Body (@{ question = "Người lao động được nghỉ hằng năm bao nhiêu ngày?" } |
          ConvertTo-Json)
```

## Kiến trúc trong một trang

```text
PDF/HTML/DOCX/JSONL
        │  loader + clean_legal_text
        ▼
Chương/Mục/Điều/Khoản  ──►  chunk + context header + parent
        │                         │
        ├── BM25 (w:, f:, b:)     ├── Dense (MiniLM đa ngữ / hashing)
        └────────────┬────────────┘
                     ▼
        RRF(k=60) → heuristic rerank → focus 2 Điều
                     ▼
     Trích câu (offline)  hoặc  LLM có grounded prompt
                     ▼
        Câu trả lời + trích dẫn + độ tin cậy + từ chối
```

Chi tiết công thức, trọng số và các quyết định thiết kế:
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Cấu hình

Mọi tham số trong `legal_rag/config.py` có thể ghi đè bằng biến môi trường tiền
tố `LEGAL_RAG_` (xem [`.env.example`](.env.example)):

```powershell
$env:LEGAL_RAG_EMBEDDER = "hashing"      # auto | st | hashing | openai
$env:LEGAL_RAG_TOP_K_FINAL = "8"
$env:LEGAL_RAG_MIN_CONFIDENCE = "0.55"
& $PY -m legal_rag ask "..."
```

Để ingest và build một **index hashing offline** mới, đặt
`LEGAL_RAG_EMBEDDER=hashing` trước cả hai lệnh và cấu hình
`LEGAL_RAG_CORPUS_DIR`/`LEGAL_RAG_INDEX_DIR` tới thư mục candidate riêng.
Đường ingest này dùng chunking ký tự và không cần MiniLM tokenizer; kết quả
không được coi là candidate MiniLM. Parent của dữ liệu mới vẫn lưu đủ Điều.

Để build **candidate MiniLM**, dùng `embedder=st` hoặc `auto` với tokenizer
đúng revision trong HF cache và SentenceTransformer runtime khả dụng. Ingest
dùng 120 token tổng, overlap 16 trong cùng Khoản. Build kiểm tra text sau
doc2query/prefix trước embedding; thiếu tokenizer/model hoặc vượt budget sẽ
fail rõ ràng, không tự dùng hashing thay MiniLM. Không chạy ingest/build-index
vào đường dẫn baseline mặc định khi thử candidate.

`LEGAL_RAG_MAX_CONTEXT_TOKENS` giới hạn riêng phần context gửi LLM, không phải
toàn bộ prompt. Nếu tokenizer không khả dụng hoặc không nguồn nào vừa ngân
sách, `/ask` dùng extractive fallback với warning; parent lưu trên đĩa vẫn đủ.
`chunk_min_chars` chỉ áp dụng cho đường chunking ký tự; đường token giữ fragment
pháp lý ngắn.

### Dùng LLM (tuỳ chọn)

Mặc định không cần LLM. Để bật diễn đạt bằng LLM tương thích OpenAI hoặc Ollama:

```powershell
$env:LEGAL_RAG_LLM_PROVIDER = "openai"
$env:LEGAL_RAG_LLM_MODEL = "gpt-4o-mini"
$env:LEGAL_RAG_LLM_API_KEY = "sk-..."
# hoặc: $env:LEGAL_RAG_LLM_PROVIDER = "ollama"
#       $env:LEGAL_RAG_LLM_BASE_URL = "http://localhost:11434/v1"
```

Prompt yêu cầu LLM **chỉ dùng ngữ cảnh đã truy hồi**, giữ marker `[1]`, `[2]`
và từ chối nếu ngữ cảnh không đủ. Nếu LLM lỗi, hệ thống tự fallback về
`extractive`.

## Kiểm thử

```powershell
& $PY -m pytest tests -q
# Xem số test hiện tại trong output pytest
```

Test dùng `HashingEmbedder` cho bài tích hợp, không tải mô hình neural và không
gọi mạng. Các nhóm test: tokenizer, chuẩn hoá/tách câu, parser cấu trúc,
chunker, BM25, fusion, query analysis, rerank/MMR, trích xuất câu, metrics,
synthetic, ingest → build → ask → API.

## Tuỳ chọn nâng cao

- **Doc2query**: `python -m legal_rag synthetic --write-doc2query` rồi
  `python -m legal_rag build-index --doc2query` để thêm truy vấn tổng hợp vào
  văn bản được embed/đánh chỉ mục.
- **Fine-tune embedder**: `python scripts/finetune_embedder.py` (cần
  `sentence-transformers` + `torch`; nên đánh giá lại trước khi dùng).
- **Reranker**: `--reranker late` (ColBERT-style MaxSim, cần model neural) hoặc
  `--reranker cross` (cross-encoder); mặc định `heuristic` chạy offline.
- **MMR**: đặt `LEGAL_RAG_MMR_LAMBDA` > 0 để giảm trùng lặp ngữ cảnh.

## Giới hạn và lưu ý

- Đây là **hệ thống nghiên cứu/demo**, không phải tư vấn pháp lý. Văn bản có thể
  đã được sửa đổi, bổ sung sau ngày dữ liệu được tải.
- Corpus chỉ gồm 7 luật; câu hỏi ngoài phạm vi sẽ bị từ chối hoặc trả lời kém.
- Chế độ extractive trả lời bằng cách trích câu, nên có thể dài và chưa mượt
  như LLM; chế độ LLM phụ thuộc chất lượng model và có thể bỏ sót chi tiết.
- Bộ vàng 30 câu do nhóm tự soạn, chưa phải benchmark độc lập; kết quả cao trên
  bộ nhỏ không bảo đảm chất lượng trên mọi câu hỏi thực tế.
- Chưa có xử lý đầy đủ bảng biểu, phụ lục, công thức hoặc văn bản hợp nhất.

## Cấu trúc repo

```text
legal_rag/
  config.py types.py __main__.py synthetic.py
  text/       chuẩn hoá, tokenizer, HTML
  ingest/     loader, metadata, structure, chunker, pipeline
  index/      BM25, embedder, dense store, fusion, query, rerank, retriever
  generate/   extractive, LLM client, prompt, postprocess, answerer
  eval/       metrics, runner
  api/        FastAPI + giao diện HTML
data/         raw, corpus, index, eval
scripts/      prepare_corpus.py, finetune_embedder.py
tests/        64 test
docs/         ARCHITECTURE.md, EVALUATION.md
```

## Tài liệu tham khảo

1. P. Lewis et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP
   Tasks.* NeurIPS 2020. arXiv:2005.11401.
2. C. D. Manning, P. Raghavan, H. Schütze. *Introduction to Information
   Retrieval.* Cambridge University Press, 2008 — Ch. 8 (Evaluation), Ch. 11
   (Probabilistic IR / BM25).
3. S. Pham Tien et al. *Improving Vietnamese Legal Document Retrieval using
   Synthetic Data.* arXiv:2412.00657, 2024.

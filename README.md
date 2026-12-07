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
  Markdown/JSON kèm cấu hình + sha256 bộ câu hỏi; unit/integration test chạy
  bằng `python -m pytest -q`.

## Kết quả đánh giá

README không ghi cứng số liệu. Số chính thức nằm trong
[`data/eval/results.md`](data/eval/results.md) và `data/eval/results.json`, sinh
bằng lệnh dưới đây trên máy có PyTorch + MiniLM. Báo cáo cuối mọi bộ (dev, OOD
khó, robustness, mơ hồ, demo) nằm trong
[`data/eval/final_report.md`](data/eval/final_report.md), kèm so sánh truy hồi,
chỉ mục candidate, extractive vs LLM, chi phí ước tính, và bảng 1 trang cho slide
[`data/eval/slide_table.md`](data/eval/slide_table.md), sinh bằng
`python scripts/run_final_eval.py` với đủ phạm vi (`--candidate-index`,
`--with-llm`; xem `docs/EVALUATION.md`).
**Trạng thái:** tất cả sinh ngày 06/12/2026 trong cùng một lần chạy
`run_final_eval.py` trên commit `29224ae` (git clean, chỉ mục MiniLM, dense bật,
lần chạy chính extractive) trên Kaggle GPU T4; commit, sha256 bộ câu hỏi, định
danh manifest chỉ mục, sha256 corpus, cấu hình và môi trường ghi ngay trong báo cáo.
Hành vi answer/refuse/clarify được chấm lại cùng ngày từ câu trả lời đã lưu theo
review #38 R-01 (commit `71c4c06`, không chạy lại); chỉ câu `a07` của chế độ LLM
đổi kết quả.
Báo cáo được ghi ra ngoài bản clone bằng `--out` rồi chép vào `data/eval/`; bằng
chứng lần chạy ở `data/eval/final/run_log/`. Snapshot cũ sau #12 vẫn ở
[`docs/eval/w1-a1-results.md`](docs/eval/w1-a1-results.md) (commit `ad3b66b`).

```powershell
python -m legal_rag eval --warmup 3
```

Mỗi báo cáo ghi kèm thời điểm chạy, git commit và trạng thái clean/dirty,
sha256 bộ câu hỏi, định danh manifest chỉ mục (`index_manifest_hash`), chế độ trả lời (cấu hình và thực
tế), embedder, số câu warmup và độ trễ tách riêng truy hồi / sinh câu trả lời.
Eval **mặc định chạy extractive** kể cả khi `.env` đặt
`LEGAL_RAG_LLM_PROVIDER=openai`; muốn đo chế độ LLM phải thêm `--llm` **và**
`--out <thư mục>` để không ghi đè báo cáo chính thức.

Lịch sử snapshot và phân tích lỗi nằm trong
[`docs/EVALUATION.md`](docs/EVALUATION.md): baseline ứng với commit `c0deadb`
(19/11/2026), snapshot sau #12 ở mục 4. Không so số giữa hai lần chạy khác
cấu hình hoặc khác chỉ mục.

## Cài đặt

Yêu cầu: **Python 3.11+**. Toàn bộ test đã chạy trên Python 3.13.12 (Windows 11,
06/12/2026) và trước đó trên Python 3.14.

```powershell
cd <thư mục repo>

# Tạo môi trường ảo (khuyến nghị)
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
# hoặc đúng các phiên bản đã kiểm thử cho v0.1-demo:
# pip install -r requirements-lock.txt

# Các lệnh bên dưới gọi Python của venv qua biến này
$PY = ".\.venv\Scripts\python.exe"
```

> Lệnh `python` trần có thể trỏ tới Windows Store alias. Vì vậy README dùng
> `$PY` (Python của venv) thay cho `python`.

### Sử dụng chỉ mục có sẵn

Repository đã cung cấp corpus và index baseline gồm 3.281 retrieval chunks. Sau
khi cài đặt dependencies, có thể chạy `python -m legal_rag stats`,
`python -m legal_rag ask` hoặc `python -m legal_rag serve` mà không cần ingest/build lại.

Không chạy `ingest` hoặc `build-index` trên đường dẫn baseline mặc định để khôi
phục chỉ mục. Pipeline token-based W1-B2 tạo corpus mới với ranh giới chunk khác;
bước build MiniLM mới cũng từ chối các input vượt token budget.

### Khôi phục baseline

Khi corpus/index baseline bị thiếu hoặc hỏng, khôi phục artifact đã lưu trong Git
từ checkpoint `b473049f24a3cbe5e280bfa314cb7089f58d9a0a`. Checkpoint này
chứa frozen baseline, không phải revision đã được xác minh của lần build index lịch sử.

Ưu tiên sử dụng checkout/worktree sạch hoặc bản sao dự phòng đã xác minh. Nếu
khôi phục tại working tree hiện tại, kiểm tra và sao lưu thay đổi local trước
khi khôi phục các file đã được Git theo dõi trong `data/corpus` và `data/index`.
Sau khôi phục, đối chiếu SHA256 với bảng frozen baseline trong
[báo cáo W1-B2](docs/experiments/W1-B2-CANDIDATE-INDEX-EVALUATION-2026-12-03.md#baseline-sha256-protection)
và chạy `python -m legal_rag stats`.

### Tạo candidate mới

Khi cần ingest/build mới, sử dụng thư mục corpus và index riêng, không ghi đè baseline.
Ví dụ PowerShell cho môi trường thử nghiệm riêng có tokenizer/model đã pin đúng
snapshot và runtime MiniLM khả dụng (có thể dùng WSL như thực nghiệm W1-B2):

```powershell
$env:LEGAL_RAG_CORPUS_DIR = "data/corpus_v2"
$env:LEGAL_RAG_INDEX_DIR = "data/index_v2"
$env:LEGAL_RAG_EMBEDDER = "st"
$env:LEGAL_RAG_CHUNK_TOKENIZER_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
$env:LEGAL_RAG_CHUNK_TOKEN_BUDGET = "120"
$env:LEGAL_RAG_CHUNK_OVERLAP_TOKENS = "16"
$env:LEGAL_RAG_DOC2QUERY = "false"

python -m legal_rag ingest
python -m legal_rag build-index
python -m legal_rag stats
```

Khi thực sự tái tạo, chọn đường dẫn candidate riêng **chưa tồn tại**; không chạy
vào `data/corpus_v2` hoặc `data/index_v2` nếu chúng đã chứa artifact thực nghiệm
cần bảo toàn. `ingest` mặc định đọc `data/raw/documents.jsonl` để tránh nạp trùng
các tệp PDF/HTML gốc. Khôi phục các biến môi trường sau khi kết thúc thử nghiệm.

## Sử dụng nhanh

```powershell
& $PY -m legal_rag stats
& $PY -m legal_rag ask "Lao động nữ được nghỉ thai sản bao lâu?"
& $PY -m legal_rag search "thời hạn góp vốn" --top-k 5
& $PY -m legal_rag eval --out "$env:TEMP\legal_rag_eval"
& $PY -m legal_rag serve --port 8000
```

`eval` không có `--out` sẽ ghi đè báo cáo chính thức `data/eval/results.json|md`
trong repo. Khi chỉ chạy thử, luôn thêm `--out <thư mục>`.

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

> Số chunk trong bảng được đếm trực tiếp từ frozen `data/index/chunks.jsonl`.
> Pipeline W1-B2 tạo candidate với ranh giới token khác, không tái tạo baseline.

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

- **Doc2query**: Trong thư mục candidate riêng, chạy
  `python -m legal_rag synthetic --write-doc2query` rồi
  `python -m legal_rag build-index --doc2query` để thêm truy vấn tổng hợp vào
  văn bản được embed/đánh chỉ mục. Build MiniLM sẽ từ chối text sau augmentation
  nếu vượt token budget; không chạy lệnh này trên baseline mặc định.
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
- Các bộ đánh giá (dev 30 câu, ood_hard, robustness, ambiguous, demo) đều do nhóm
  tự soạn. Bộ dev chỉ có 25 câu có đáp án, vừa dùng để chọn cấu hình vừa để báo
  cáo, nên CI rộng. Không có bộ test độc lập: bộ ngoài YuITC/BKAI chưa xác minh
  được quyền dùng nên không dùng (B5, #19). Kết quả cao trên bộ nhỏ không bảo đảm
  chất lượng trên mọi câu hỏi thực tế.
- Mỗi cấu hình trong báo cáo cuối chỉ chạy một lần, với một model LLM
  (`qwen2.5:14b`). Chênh lệch nhỏ trên vài chục câu có thể là nhiễu.
- Thước đo trích dẫn và `claim_support` là heuristic, không đo được diễn giải sai
  về nghĩa. Chi phí LLM trong báo cáo là ước tính, không phải hoá đơn.
- Chỉ mục mặc định có nhiều chunk dài hơn giới hạn 128 token của MiniLM nên bị cắt
  khi nhúng (xem `docs/BASELINE.md`); candidate B2 dựng lại không tốt hơn trên các
  bộ đã đo nên chưa thay.
- Chưa có xử lý đầy đủ bảng biểu, phụ lục, công thức hoặc văn bản hợp nhất.

## Báo cáo và demo

| Nội dung | Vị trí |
|---|---|
| Báo cáo đánh giá cuối (số chính thức) | [`data/eval/final_report.md`](data/eval/final_report.md) |
| Bảng 1 trang cho slide | [`data/eval/slide_table.md`](data/eval/slide_table.md) |
| Phương pháp, so sánh, hạn chế | [`docs/EVALUATION.md`](docs/EVALUATION.md) |
| Chỉ mục baseline, audit, license | [`docs/BASELINE.md`](docs/BASELINE.md), [`docs/DATA.md`](docs/DATA.md) |
| Kịch bản demo | [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) |
| Video demo | *(chưa có link — W1-A4, #15)* |
| Checklist phát hành `v0.1-demo` | [`docs/RELEASE_CHECKLIST.md`](docs/RELEASE_CHECKLIST.md) |

## Phân công

| Thành viên | Phần việc tuần 1 (issue) |
|---|---|
| A — Terivn (điều phối) | A0 deadlock `/ask` (#11) · A1 article-level ranking (#12) · A2 ablation (#13) · A3 demo UI/API (#14) · A4 kịch bản + video demo (#15) · A5 cache/rate limit (#20) |
| B — theanh-28 | B1 tái hiện bug chunk (#7) · B2 chunker theo token + candidate index (#8) · B3 audit index + baseline + license (#9) · B4 bộ câu hỏi demo (#10) · B5 kiểm tra bộ test ngoài (#19) |
| C — 23001880-max | C1 làm sạch eval (#1) · C2 citation recall + joint + CI (#2) · C3 hard OOD / robustness / ambiguous (#3) · C4 LLM fail-fast (#4) · C5 claim-level citation guard (#5) · C6 eval cuối + báo cáo (#6) · C7 so sánh LLM vs extractive (#18) |
| Cả nhóm | X1 freeze + checklist (#16) · X2 tổng duyệt + nộp bài (#17) |

## Cấu trúc repo

```text
legal_rag/
  config.py types.py __main__.py synthetic.py
  text/       chuẩn hoá, tokenizer, HTML
  ingest/     loader, metadata, structure, chunker, pipeline
  index/      BM25, embedder, dense store, fusion, query, rerank, retriever, manifest
  generate/   extractive, LLM client, prompt, postprocess, claims, answerer
  eval/       datasets, metrics, runner, protocol, analysis, rescore
  api/        FastAPI + giao diện HTML
data/         raw, corpus, index, eval
scripts/      run_final_eval.py, run_ablation.py, verify_index.py, audit_chunks.py,
              verify_eval_sets.py, verify_demo_questions.py, measure_*.py,
              prepare_corpus.py, finetune_embedder.py
tests/        unit/integration tests
docs/         ARCHITECTURE.md, EVALUATION.md, BASELINE.md, DATA.md, DEMO_SCRIPT.md,
              RELEASE_CHECKLIST.md, demo/, eval/, experiments/
```

## Tài liệu tham khảo

1. P. Lewis et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP
   Tasks.* NeurIPS 2020. arXiv:2005.11401.
2. C. D. Manning, P. Raghavan, H. Schütze. *Introduction to Information
   Retrieval.* Cambridge University Press, 2008 — Ch. 8 (Evaluation), Ch. 11
   (Probabilistic IR / BM25).
3. S. Pham Tien et al. *Improving Vietnamese Legal Document Retrieval using
   Synthetic Data.* arXiv:2412.00657, 2024.

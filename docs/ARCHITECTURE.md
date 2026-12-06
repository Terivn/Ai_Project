# Kiến trúc Legal-RAG

Tài liệu này mô tả cách hệ thống biến văn bản luật thô thành câu trả lời có
trích dẫn, cùng các lựa chọn thiết kế và đánh đổi. Mã nguồn tương ứng nằm trong
`legal_rag/`.

## 1. Mục tiêu và phạm vi

**Mục tiêu**

- Trả lời câu hỏi tiếng Việt về 7 văn bản luật, kèm trích dẫn Điều và nguồn.
- Chạy được **offline**, không cần API key, không cần GPU.
- Có thể bật LLM để diễn đạt lại nhưng không phụ thuộc LLM.
- Đo lường được chất lượng truy hồi, trích dẫn, câu trả lời và từ chối.

**Không thuộc phạm vi**

- Không phải hệ thống tư vấn pháp lý hay cập nhật văn bản theo thời gian thực.
- Không xử lý đầy đủ bảng biểu, phụ lục, công thức, văn bản hợp nhất.
- Không huấn luyện LLM; chỉ dùng LLM như generator tuỳ chọn.

## 2. Luồng tổng thể

```text
┌──────────────┐   ┌────────────────┐   ┌──────────────────┐
│ Nguồn thô    │──►│ Chuẩn hoá      │──►│ Phân tích cấu    │
│ PDF/HTML/…   │   │ clean_legal_   │   │ trúc Chương/Điều │
└──────────────┘   │ text           │   └────────┬─────────┘
                   └────────────────┘            │
                                                 ▼
                                      ┌─────────────────────┐
                                      │ Chunk theo Điều/    │
                                      │ Khoản + header      │
                                      │ + parent article    │
                                      └──────┬──────┬───────┘
                                             │      │
                              ┌──────────────┘      └──────────────┐
                              ▼                                    ▼
                    ┌──────────────────┐                ┌──────────────────┐
                    │ BM25 tiếng Việt  │                │ Dense embeddings │
                    │ w: / f: / b:     │                │ MiniLM / hashing │
                    └────────┬─────────┘                └────────┬─────────┘
                             └──────────────┬────────────────────┘
                                            ▼
                              ┌───────────────────────────┐
                              │ RRF(k=60) + rerank        │
                              │ + focus 2 Điều            │
                              └─────────────┬─────────────┘
                                            ▼
                     ┌──────────────────────┴──────────────────────┐
                     ▼                                             ▼
          ┌─────────────────────┐                       ┌─────────────────────┐
          │ Extractive answer   │                       │ LLM grounded answer │
          │ (mặc định, offline) │                       │ (tuỳ chọn)          │
          └──────────┬──────────┘                       └──────────┬──────────┘
                     └──────────────────┬──────────────────────────┘
                                        ▼
                     Câu trả lời + citation + confidence + refusal
```

## 3. Nạp dữ liệu và chuẩn hoá

### 3.1 Loader (`legal_rag/ingest/loader.py`)

Hỗ trợ `.txt`, `.md`, `.html/.htm`, `.pdf`, `.docx`, `.jsonl`, `.json`.
- PDF: `pypdf` (trang được nối bằng `\f`).
- DOCX: đọc trực tiếp `word/document.xml`, không cần `python-docx`.
- HTML: bóc thẻ, giữ xuống dòng (`text/html.py`).
- JSONL: nhận các trường `text/content/doc_content`, metadata linh hoạt.

Sau khi đọc, văn bản đi qua `clean_legal_text`:

1. Chuẩn hoá Unicode NFC/NFKC, bỏ ký tự zero-width, sửa `Ð`/`ð`, gạch ngang,
   ngoặc cong, khoảng trắng không ngắt.
2. Với PDF: xoá header/footer lặp lại theo trang (`strip_repeated_edges`).
3. Xoá tiêu đề công báo, số trang, dòng chỉ có số.
4. Nối từ bị ngắt bằng gạch nối cuối dòng (`dehyphenate`).
5. Ghép dòng bị ngắt giữa câu nhưng **giữ nguyên** tiêu đề `Điều N.` và nhãn
   khoản/điểm (`join_broken_lines`).
6. Gộp khoảng trắng thừa.

Thứ tự này quan trọng: nếu ghép dòng trước khi xoá số trang, số trang có thể
dính vào câu; nếu tách câu trước khi ghép dòng, câu sẽ bị cụt.

### 3.2 Metadata (`ingest/metadata.py`)

Trích số hiệu, loại văn bản, cơ quan ban hành, ngày ban hành/hiệu lực; sinh
`doc_id` ổn định từ số hiệu hoặc tiêu đề.

### 3.3 Phân tích cấu trúc (`ingest/structure.py`)

Quét theo dòng, nhận diện:

- `Chương <số>` / `Chương <La Mã>. <tiêu đề>`
- `Mục <số>. <tiêu đề>`
- `Điều <số>. <tiêu đề>`
- `Phụ lục`

Các dẫn chiếu bị ngắt dòng kiểu “theo quy định tại khoản 7\nĐiều 124 của Luật
này” **không** bị nhầm thành tiêu đề Điều nhờ ba tín hiệu:

1. Số Điều phải tuần tự hoặc gần tuần tự so với Điều trước.
2. Phần còn lại trên dòng phải bắt đầu bằng chữ hoa/số (hoặc dòng kế tiếp).
3. Dòng trước không được kết thúc bằng từ nối như “tại”, “theo”, “khoản”…

Mục lục (nhiều dấu chấm dẫn trang) bị loại bằng `is_toc_like`.

### 3.4 Chunking (`ingest/chunker.py`)

Đơn vị truy hồi là **Điều** hoặc **nhóm Khoản** của Điều dài.

- Ingest MiniLM (`embedder=auto|st|sentence-transformers`) nạp **tokenizer-only**
  từ `tokenizer.json`, không nạp weights hay dùng proxy ký tự. Budget retrieval
  là 120 token (tính header và special tokens), chừa 8 token so với hard limit
  128. Thiếu tokenizer thì ingest fail rõ ràng; `auto` không tự chuyển build
  candidate MiniLM sang hashing.
- `embedder=hashing` được chọn rõ ràng có thể ingest offline không cần HF cache:
  dùng chunking ký tự hiện có, trừ khi caller truyền token counter tường minh.
  Chunking ký tự không phải bằng chứng exact-tokenizer cho MiniLM. `min_chars`
  chỉ điều khiển gộp nhóm trong đường ký tự; đường token giữ cả fragment pháp lý
  ngắn, không loại nội dung để đạt thống kê.
- Điều dài: ưu tiên tách theo Khoản (`split_clauses`), sau đó theo câu; câu quá
  dài mới cắt cứng theo token. Overlap 16 token chỉ nằm giữa các mảnh của cùng
  một Khoản, không sao chép nguyên Khoản trước sang nhóm mới.
- Cả Điều có cấu trúc và fallback không cấu trúc đều kiểm tra text hoàn chỉnh
  sau khi ghép header; header tự nó vượt budget là lỗi cấu hình/input rõ ràng.
- Mỗi chunk có **context header**:

  ```text
  <Tên văn bản> | <Chương/Mục> | Điều N. <tiêu đề> | Khoản <số>
  ```

  Header giúp BM25/embedding không mất ngữ cảnh pháp lý khi chunk chỉ là một
  khoản ngắn.
- Điều dài lưu thêm **parent** `…::aN::full` chứa toàn bộ Điều, không cắt theo
  giới hạn context, kể cả khi tạo dữ liệu mới bằng đường chunking ký tự.
  `max_context_tokens` chỉ áp dụng khi chọn ngữ liệu cho prompt.
  Ở đường token, parent và retrieval chunk lưu `token_count` của text hoàn chỉnh
  (gồm special tokens); đường ký tự không ghi số token MiniLM giả. Khi parent
  đầu tiên vượt ngân sách prompt, nó bị loại khỏi context;
  dữ liệu parent trên đĩa không bị rút ngắn hay ghi đè.
- Văn bản không có cấu trúc Điều (công văn, biểu mẫu) rơi vào chunk theo đoạn
  `…::segN`.

`chunk_document` chỉ dùng chiến lược theo Điều khi parser tìm thấy **ít nhất 2
Điều**; ngược lại dùng fallback đoạn. Ngưỡng này tránh việc một dòng dẫn chiếu
đơn lẻ bị coi là cả văn bản có cấu trúc.

## 4. Chỉ mục và truy hồi

### 4.1 Tokenizer tiếng Việt (`text/tokenizer.py`)

Mỗi văn bản được biểu diễn bằng ba loại token có tiền tố:

| Tiền tố | Ý nghĩa | Ví dụ |
|---|---|---|
| `w:` | unigram giữ dấu | `w:đất` |
| `f:` | unigram bỏ dấu | `f:dat` |
| `b:` | bigram bỏ dấu | `b:dat_dai` |

- Bỏ hư từ nhưng **giữ phủ định** (`không`, `chưa`, `chẳng`) và động từ tình
  thái (`phải`, `được`, `có`) vì chúng đổi nghĩa quy phạm.
- Truy vấn không dấu vẫn khớp nhờ `f:`/`b:`.
- Từ điển đồng nghĩa/viết tắt (`SYNONYMS`) mở rộng truy vấn: `sổ đỏ`, `CCCD`,
  `TNHH`, `BHXH`, `NLĐ`, `HĐLĐ`…

### 4.2 BM25 (`index/bm25.py`)

Cài đặt Okapi BM25, không phụ thuộc thư viện ngoài:

```text
score(q,d) = Σ_{t∈q} idf(t) · tf(t,d)(k1+1)
             / ( tf(t,d) + k1(1 - b + b·|d|/avgdl) )

idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
```

Mặc định `k1 = 1.5`, `b = 0.75`. Hệ số lặp từ trong truy vấn được làm nhẹ bằng
`1 + log(qtf)`. Posting list lưu dạng `{token: [(doc_idx, tf)]}` và được
pickle hoá.

### 4.3 Dense (`index/embedder.py`, `index/store.py`)

- Mặc định: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
  (384 chiều), chuẩn hoá L2, cosine = tích vô hướng.
- Fallback `hashing`: unigram + bigram + char 3/4/5-gram, deterministic, không
  cần mô hình — dùng cho CI và máy yếu.
- `openai`: endpoint `/embeddings` tương thích OpenAI (kể cả self-hosted).
- `DenseIndex` brute-force numpy; với vài nghìn chunk tốc độ đủ nhanh, không
  cần FAISS. Có thể thay `search` bằng FAISS/HNSW mà giữ interface.
- Chỉ mục lưu `signature` của embedder; nạp sai model sẽ cảnh báo và tắt dense
  thay vì trả kết quả sai thầm lặng.
- Build candidate MiniLM xác minh tokenizer, runtime limit của model đã nạp và
  **text cuối cùng** sau doc2query/prefix trước embedding. Chunk vượt budget
  hoặc runtime limit làm build dừng trước khi encode hoặc ghi index artifacts.
  Nếu SentenceTransformer không nạp được, build dừng rõ ràng; không dùng hashing
  rồi gắn nhãn MiniLM candidate.

### 4.4 Phân tích câu hỏi (`index/query.py`)

- **Loại câu hỏi**: `duration`, `amount`, `age`, `procedure`, `definition`,
  `yesno`, `general`.
- **Tham chiếu Điều**: “Điều 139” → tra cứu trực tiếp.
- **Tên văn bản**: alias (`luật đất đai`, `BLLĐ 2019`…) hoặc khớp tiêu đề
  corpus → lọc mềm theo `doc_id`.
- **Mở rộng**: từ điển đồng nghĩa + ý định điều kiện
  (“để được hưởng lương hưu” → “điều kiện hưởng lương hưu”).

Nếu câu hỏi nêu rõ Điều và văn bản, hệ thống tra cứu trực tiếp (`direct_hit`)
và bỏ qua xếp hạng — độ chính xác cao cho câu hỏi dạng “Theo Điều 139 BLLĐ…”.

### 4.5 Hợp nhất (`index/fusion.py`)

Mặc định Reciprocal Rank Fusion:

```text
RRF(d) = Σ_i w_i / (k + rank_i(d)),  k = 60
```

RRF không cần chuẩn hoá thang điểm giữa BM25 và cosine. Ngoài ra có
`weighted_fusion` (min-max rồi cộng) để thử nghiệm.

### 4.6 Rerank (`index/rerank.py`)

`heuristic` chấm lại top ứng viên bằng các đặc trưng:

| Đặc trưng | Trọng số |
|---|---:|
| dense (min-max) | 0,24 |
| BM25 (min-max) | 0,22 |
| độ phủ từ khoá câu hỏi | 0,20 |
| khớp cụm từ (bigram) | 0,05 |
| khớp tiêu đề Điều | 0,04 |
| khớp bigram tiêu đề | 0,08 |
| độ phủ tiêu đề bởi câu hỏi | 0,09 |
| khớp loại câu hỏi | 0,08 |
| định ngữ số lượng (`một` vs `hai` thành viên) | ±0,10 |
| tham chiếu Điều đúng | +0,10 |

Định ngữ số lượng giải quyết lỗi phổ biến: “công ty TNHH **một** thành viên”
không được kéo sang Điều về “**hai** thành viên”.

Các lựa chọn khác:

- `late`: ColBERT-style MaxSim trên token embedding (cần model neural).
- `cross`: cross-encoder có sẵn.
- `mmr`: Maximal Marginal Relevance nếu `LEGAL_RAG_MMR_LAMBDA > 0`.

### 4.7 Article-level ranking (`index/retriever.py`)

Sau rerank, #12 gom chunk theo `(doc_id, article_no)` và xếp hạng lại ở mức Điều:

- Điểm Điều = điểm chunk tốt nhất + 0,1 × tổng điểm top-3 chunk.
- Cộng 0,15 × `expansion_cover` và 0,10 × `condition_hit` từ tiêu đề Điều.
- Các Điều xếp giảm dần; chunk được xen kẽ (chunk tốt nhất của từng Điều trước)
  để `/search` không dồn toàn bộ top-k vào một Điều.
- Mỗi chunk giữ nguyên `score` (điểm chunk, phục vụ chọn câu/độ tin cậy) và
  được gắn thêm `components["article_score"]` + `components["article_rank"]`.
  Nhờ vậy bước chọn ngữ cảnh không xếp lại Điều chỉ bằng điểm chunk.
- Chunk fallback không có `article_no` (công văn, biểu mẫu) **không** bị gom
  thành một “Điều rỗng”: mỗi chunk là một nhóm độc lập, `article_score = score`,
  không cộng bonus.
- `trace.article_ranking = True` khi thực sự có nhóm Điều; tắt bằng
  `article_ranking=False` để ablation.

`expand_parent` và `article_ranking` là **hai cờ độc lập** (mặc định đều `True`
trong cấu hình demo): `article_ranking` chỉ xếp hạng lại theo Điều, còn
`expand_parent` mới quyết định thay mỗi Điều bằng parent/full article và khử
trùng theo Điều. Không còn ràng buộc `expand_parent or article_ranking`, nên
ablation tách được đóng góp của từng yếu tố. Direct lookup (`lookup_article`)
luôn trả **toàn bộ** Điều — parent nếu có, nếu không thì mọi chunk theo
`order` — không cắt theo `top_k` và tôn trọng `doc_ids`/`doc_type`.

Soft filter: nếu `doc_hint` lọc còn dưới 3 kết quả, `allow_soft_filter` cho retry
đúng một lần với `doc_hint` đã bỏ; `trace.soft_filtered = True`. Không retry khi
người dùng chỉ định `doc_ids`, và không retry vô ích khi chỉ có `doc_type`.

### 4.8 Chọn ngữ cảnh (`generate/answerer.py::_focus_chunks`)

Sau rerank, hệ thống không đưa toàn bộ top-k vào bước trả lời. Nó:

1. Gom chunk theo `(doc_id, article_no)`; chunk không có Điều là nhóm riêng.
2. Chấm nhóm bằng `article_score` do retriever gán (fallback: điểm chunk lớn
   nhất), giữ tối đa **2 Điều** có điểm nhóm ≥ 95 % điểm nhóm dẫn đầu.
3. Giữ tối đa **4 chunk/Điều** (tối đa 8 chunk) để không bỏ sót khoản 3–4.

Dùng `article_score` thay vì xếp lại bằng chunk score sửa được trường hợp Điều
đúng đứng đầu nhưng một chunk của Điều khác có điểm cao hơn (q20: Điều 64 vs
Điều 70). Cách này cân bằng giữa “đủ ngữ cảnh” và “không trả lời lan man”.

## 5. Sinh câu trả lời

### 5.1 Extractive (mặc định)

`generate/extractive.py` tách câu theo cấu trúc khoản/điểm, rồi chấm điểm từng
câu:

```text
score = 0.58·coverage + 0.15·type_feature + 0.10·title_hit
      + 0.12·prior + pos_bonus + group_bonus + 0.10·hint_bonus
```

- `coverage`: độ phủ từ khoá truy vấn theo IDF ước lượng trong tập câu.
- `type_feature`: câu có số ngày/tháng/năm, tiền, tuổi, “hồ sơ/thủ tục”…
- `prior`: điểm chunk sau rerank.
- `hint_bonus`: khớp cực trị (“tối đa”, “ít nhất”…).
- Câu dẫn nhập kết thúc bằng “:” bị trừ nhẹ; câu liệt kê được cộng nhẹ khi câu
  hỏi mang ý liệt kê.
- Khử trùng câu gần giống nhau (Jaccard > 0,72) và câu lặp do chunk chồng lấn.
- Với câu hỏi liệt kê, hệ thống bổ sung các điểm `a), b), c)…` ngay sau câu dẫn
  nhập, kể cả khi từng điểm riêng lẻ không đủ điểm.

Câu trả lời được ghép theo nhóm Điều, tối đa 2 nhóm, mỗi nhóm một citation
`[1]`, `[2]`. Mỗi citation có `doc_id`, số Điều, tiêu đề, đoạn trích và URL.

**Độ tin cậy** (`confidence_score`) kết hợp coverage, BM25 chuẩn hoá, khớp cụm
và khớp tiêu đề; nếu dưới `min_confidence` (mặc định 0,60), hệ thống trả lời
từ chối thay vì đưa ra câu trả lời thiếu căn cứ.

### 5.2 LLM (tuỳ chọn)

`generate/llm.py`, `generate/prompts.py`, `generate/postprocess.py`:

- Hỗ trợ endpoint tương thích OpenAI và Ollama.
- System prompt yêu cầu **chỉ dùng ngữ cảnh**, không bịa, giữ marker `[n]`, và
  từ chối nếu ngữ cảnh không đủ.
- Hậu xử lý ánh xạ marker `[n]` về citation thật; phát hiện câu từ chối.
- Nếu LLM lỗi/timeout, tự fallback sang extractive và ghi cảnh báo.
- Chính sách lỗi (#4): HTTP 400/401/403/404 **không thử lại**
  (`LLMConfigError`); 408/429/5xx, timeout, lỗi mạng thử lại tối đa
  `llm_max_retries` lần (mặc định 1) với backoff `llm_retry_backoff`
  (0,5 s). Tổng thời gian kể cả thử lại không vượt `llm_total_budget`
  (25 s): timeout của request cuối được cắt theo thời gian còn lại, và mỗi
  request bị giới hạn theo đồng hồ thực (thread nền + đọc body theo khối), nên
  phản hồi nhỏ giọt hay máy chủ treo cũng không kéo dài quá hạn (#35 R-01). Lỗi
  mạng xảy ra khi đang đọc body (mất kết nối, đứt chunk, hết thời gian đọc) vẫn là
  lỗi transport và được thử lại; chỉ body không parse được mới là
  `Phản hồi LLM không hợp lệ` và không thử lại (#35 R-01a). Endpoint
  cloud thiếu key thì báo lỗi ngay, không gửi request. Thông báo lỗi được lọc
  để không chứa API key.
- **Claim guard (#5)** — `generate/claims.py` tách câu trả lời LLM thành
  từng câu; với câu có marker `[S i]`, kiểm tra (heuristic): mọi con số có
  trong chunk được dẫn, "Điều N"/"khoản K" khớp nguồn, từ phủ định/ngoại lệ
  (không, chưa, trừ, ngoại lệ, cấm) không tự thêm vào. Câu không trích dẫn mà
  nêu con số không có trong nguồn nào cũng bị tính là sai số liệu.
  `citation_faithfulness` = marker hợp lệ / tổng marker; `claim_support` =
  claim có căn cứ / claim có citation. Nếu `claim_support < 0,7`, có số liệu
  sai, hoặc > 30% marker không hợp lệ: bỏ các câu không có căn cứ
  (`claim_guard=filtered`); còn dưới 40 ký tự thì fallback extractive
  (`claim_guard=fallback`, `llm_fallback=true`). Khi tổng vẫn đạt ngưỡng nhưng
  verifier đã gắn cờ một số câu (vd. 3 câu đúng + 1 câu sai Điều), các câu bị
  gắn cờ vẫn bị bỏ, phần còn lại giữ nguyên bố cục (`claim_guard=filtered`;
  #36 R-02). Cụm từ chối không miễn kiểm tra: câu trả lời từ chối chỉ được giữ
  nguyên (`claim_guard=refusal`) khi không câu nào bị gắn cờ; nếu kèm claim
  bị gắn cờ thì thay bằng thông báo từ chối chuẩn do chương trình sinh
  (`claim_guard=filtered`, vẫn là từ chối, không fallback; #36 R-01). Công thức
  `claim_support` và ngưỡng 0,7 không đổi; `filtered` không tính vào
  `llm_fallback_count`. Giao diện hiển thị "LLM + kiểm chứng claim"
  hoặc "Fallback: claim LLM không được nguồn hỗ trợ".
- `Answer` ghi `llm_error_type` (config/timeout/rate_limit/server/connection/
  budget/claim_guard) và `llm_ms`; báo cáo eval có `generation.llm_fallback_count`,
  `llm_error_type`, `llm_total_ms`.
- `temperature` mặc định 0,1 để giảm bịa.

### 5.3 Trả lời trực tiếp theo Điều

Nếu câu hỏi nêu “Điều N” và nhận diện được văn bản, hệ thống trả về nội dung
Điều đó (hoặc các câu liên quan), độ tin cậy 0,92, kèm cảnh báo rằng đây là
tra cứu trực tiếp.

- Evidence là **toàn bộ** Điều: ghép mọi chunk theo `order`, khử phần overlap
  giữa các nhóm khoản (chunker giữ lại khoản cuối ở nhóm sau), không chỉ
  `chunks[0]`.
- Câu hỏi dạng “quy định gì / nội dung / là gì” trả toàn văn (giới hạn hiển thị
  4.000 ký tự kèm cảnh báo nếu bị cắt).
- Câu hỏi cụ thể chọn câu bằng extractive trên toàn bộ chunk của Điều; citation
  lấy từ **chunk thực sự chứa câu được chọn**, không mặc định chunk đầu.

## 6. API và giao diện

`legal_rag/api/app.py` dùng FastAPI, nạp chỉ mục **lười** ở request đầu tiên để
tránh 15–20 giây khởi động model khi import. Các endpoint chính: `/ask`,
`/search`, `/stats`, `/documents`, `/health`, `/examples`, `/`.

Giao diện `api/index.html` là HTML/CSS/JS tĩnh, không CDN, gồm chế độ hỏi đáp
và tìm kiếm, lọc theo văn bản, chọn phương pháp truy hồi, hiển thị citation và
tab đoạn văn đã truy hồi.

## 7. Đánh giá

`legal_rag/eval/` gồm:

- `metrics.py`: Recall@k, full recall, MRR, nDCG, Hit@1, citation
  precision/recall/F1, kiểm tra chứa cụm thông tin vàng, tổng hợp báo cáo.
- `runner.py`: chạy từng câu, ghi `results.json` và `results.md`.

Chi tiết protocol và kết quả: [`EVALUATION.md`](EVALUATION.md).

## 8. Lựa chọn thiết kế và đánh đổi

| Quyết định | Lý do | Đánh đổi |
|---|---|---|
| Extractive mặc định | Chạy offline, không key, luôn truy vết được | Câu trả lời dài, kém mượt |
| Hybrid BM25 + dense | BM25 mạnh với thuật ngữ/Điều; dense bắt diễn đạt khác | Tốn bộ nhớ, cần embedder |
| RRF thay vì cộng điểm | Không cần chuẩn hoá hai thang điểm | Bỏ qua độ lớn điểm |
| Chunk theo Điều/Khoản | Giữ ngữ cảnh pháp lý, citation chính xác | Điều dài phải cắt nhóm |
| Parent small-to-big | Trả lời đủ ý khi chunk chỉ là một khoản | Thêm dung lượng lưu |
| Heuristic rerank | Nhanh, offline, dễ giải thích | Kém hơn cross-encoder huấn luyện |
| Từ chối theo ngưỡng | Giảm bịa khi ngoài miền | Có thể từ chối nhầm câu khó |
| Hashing fallback | CI/máy yếu vẫn chạy | Không có ngữ nghĩa neural |

## 9. Mở rộng

- Thay `DenseIndex.search` bằng FAISS/HNSW khi corpus lớn.
- Thêm cross-encoder đã huấn luyện tiếng Việt để tăng precision@1.
- Dùng LLM để sinh truy vấn tổng hợp (paper 2412.00657) thay cho rule-based.
- Thêm trích xuất bảng biểu/phụ lục và theo dõi hiệu lực văn bản.
- Đánh giá trên bộ câu hỏi độc lập lớn hơn, có người gán nhãn.

## 10. Tham chiếu

- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive
  NLP Tasks.* arXiv:2005.11401.
- Manning, Raghavan, Schütze (2008). *Introduction to Information Retrieval.*
- Pham Tien et al. (2024). *Improving Vietnamese Legal Document Retrieval using
  Synthetic Data.* arXiv:2412.00657.

# Đánh giá Legal-RAG

Tài liệu ghi lại bộ dữ liệu vàng, định nghĩa thước đo, quy trình chạy, kết quả
hiện tại và phân tích lỗi. Mục tiêu là để người khác **tái lập** và đánh giá
đúng mức độ tin cậy của con số.

> **Lưu ý quan trọng:** bộ 30 câu hỏi này được dùng trong quá trình phát triển
> và tinh chỉnh (focus chunk, chọn câu, rerank). Vì vậy đây là **kết quả trên
> tập phát triển**, không phải tập test độc lập. Con số cao không bảo đảm chất
> lượng trên câu hỏi mới.

## 1. Bộ câu hỏi vàng

Tệp: `data/eval/questions.jsonl` — 30 dòng JSONL.

| Trường | Ý nghĩa |
|---|---|
| `id` | mã câu hỏi (`q01`…`q25`, `u01`…`u05`) |
| `category` | nhóm văn bản hoặc `ngoai-mien` |
| `question` | câu hỏi tiếng Việt |
| `doc_id` | văn bản chứa đáp án (rỗng với câu ngoài miền) |
| `gold_articles` | danh sách số Điều vàng |
| `answer_contains` | các cụm thông tin bắt buộc/phải xuất hiện |
| `answerable` | `false` với câu ngoài miền |

Phân bố:

| Nhóm | Số câu | Ghi chú |
|---|---:|---|
| Lao động | 7 | thời hạn, tuổi hưu, nghỉ phép, thai sản… |
| Hôn nhân và gia đình | 3 | kết hôn, ly hôn, cấp dưỡng |
| Căn cước | 3 | tuổi cấp thẻ, thời hạn thẻ, giấy tờ |
| Đất đai | 3 | loại đất, hạn mức, bồi thường |
| Nhà ở | 3 | điều kiện mua, sở hữu, thời hạn |
| Bảo hiểm xã hội | 3 | điều kiện hưởng, mức hưởng, trợ cấp |
| Doanh nghiệp | 3 | góp vốn, thành lập, chuyển đổi |
| **Có đáp án** | **25** | |
| Ngoài miền | 5 | bóng đá, chứng khoán, thời tiết… |
| **Tổng** | **30** | |

Hai câu có nhiều Điều vàng (`q21`: Điều 66 & 99; `q22`: Điều 68 & 100). Mọi
câu trả lời được đều có ít nhất một cụm `answer_contains`.

Hạn chế của bộ vàng:

- Kích thước nhỏ (30 câu), do nhóm tự soạn, chưa có nhiều người gán nhãn độc
  lập.
- Chỉ phủ 7 luật; không kiểm tra văn bản sửa đổi, bảng biểu, phụ lục.
- Một số câu hỏi được viết theo cách diễn đạt gần với văn bản luật, nên có thể
  dễ hơn câu hỏi thực tế của người dùng.

### Bộ câu hỏi khó (#3, W1-C3)

Ba bộ tự soạn, cùng schema `id, question, answerable, category, reason,
expected_behavior, doc_id, gold_articles, answer_contains` (sinh từ
`data/eval/hard_sets.src.py`):

| Tệp | Số câu | `expected_behavior` | Nội dung |
|---|---:|---|---|
| `ood_hard.jsonl` | 27 | `refuse` | 7 luật ngoài corpus, 7 văn bản đã hết hiệu lực, 7 đúng chủ đề nhưng thiếu số liệu (mức phạt, lệ phí, giá đất…), 6 hỏi đúng Điều nhưng nội dung không có trong Điều đó |
| `robustness.jsonl` | 18 | `answer` | 7 không dấu, 1 Telex, 3 viết tắt (NLĐ, HĐLĐ, BHXH, cty TNHH, đk), 4 diễn đạt đời thường, 3 câu cần 2 Điều; câu nào Điều vàng có nhiều mức thì câu hỏi nêu đủ điều kiện để chỉ một mức đúng |
| `ambiguous.jsonl` | 10 | `clarify` | Câu thiếu dữ kiện hoặc đại từ mơ hồ; chấp nhận hỏi lại hoặc từ chối có giải thích |

`python scripts/verify_eval_sets.py` kiểm tra: schema, số câu tối thiểu, Điều
vàng và `answer_contains` của `robustness` có thật trong corpus, các cụm
`check_absent` của `ood_hard` không có trong corpus (so khớp giữ dấu), và không
câu nào trùng hoặc giống ≥ 0,6 (3-gram ký tự, bỏ dấu) với `questions.jsonl` hay
`demo_questions.jsonl`. Kiểm tra tự động không thay được review thủ công:
`check_absent` chỉ so cụm từ, và 3-gram không bắt được biến thể Telex trùng nội
dung (review #37 tìm ra `o16` và `r15` như vậy).

Báo cáo eval có khối `behavior` chấm **riêng** từng hành vi mong đợi, theo
**câu trả lời thực tế** hệ thống trả cho người dùng, không theo cờ
`evidence_sufficient` (#38 R-01). Mỗi câu có `observed_behavior`: câu trả lời rỗng
hoặc là thông báo từ chối (`is_refusal`) là `refuse`; `answer_mode = clarify` là
`clarify`; còn lại là `answer`. `answer` đúng = hệ thống trả lời **và** chứa đủ
thông tin vàng; `refuse` đúng = không khẳng định câu trả lời; `clarify` đúng = hỏi
lại hoặc từ chối (hệ thống hiện chưa có chế độ hỏi lại, nên thực tế chỉ từ chối
mới được tính đúng). Ở chế độ LLM, câu có độ tin cậy dưới ngưỡng vẫn có thể là một
câu trả lời khẳng định (ví dụ `a07` trong `final/llm/ambiguous`): trước #38 câu đó
bị tính nhầm là hỏi lại đúng, nay tính là trả lời; báo cáo đếm riêng các câu như
vậy ở `refusal.answered_while_insufficient`. Runner, tổng hợp và phân loại lỗi
dùng chung một hàm (`score_behavior`). Không gộp ba tỷ lệ thành một số.
`refusal.refusal_accuracy` / `correct_refusals` chỉ tính câu
`expected_behavior = refuse` (`refusal.n_refuse`); câu `clarify` không bị gộp
vào. Bộ cũ chưa có `expected_behavior` (dev, demo cũ) vẫn tính mọi câu
`answerable = false` như trước.

Review chéo: B (theanh-28) review 55 câu ngày 06/12/2026, yêu cầu sửa 4 điểm
(#37 R-01–R-04). Đã sửa: thay `o16` (lệ phí cấp thẻ căn cước lần đầu có đáp án
tại Điều 38 khoản 2 Luật Căn cước) bằng câu lệ phí đăng ký kết hôn; nêu điều
kiện trong `r02`, `r09`, `r11`, `r13`, `r16` để Điều vàng chỉ còn một đáp án;
thay `r15` (trùng nội dung câu dev `q05`) bằng câu Telex về số thành viên công
ty TNHH hai thành viên trở lên; refusal accuracy không gộp câu mơ hồ. **Đã
nghiệm thu:** B xác nhận review chéo ngày 06/12/2026 (re-review cuối của #37):
toàn bộ 55 câu đạt, R-01–R-04 RESOLVED; #37 gộp vào `main` (`ef08b31`) cùng ngày.
Nhóm `o08`–`o14`
(văn bản hết hiệu lực) giữ `refuse` theo protocol #3; chấp nhận trả lời bằng
luật hiện hành kèm cảnh báo là một quyết định riêng (D2), không đổi sau khi đã
thấy kết quả.

## 2. Thước đo

Cài đặt trong `legal_rag/eval/metrics.py`, bám Chương 8 của *Introduction to
Information Retrieval*.

### Truy hồi (chỉ tính trên câu có đáp án)

Với danh sách Điều đã truy hồi (khử trùng theo `(doc_id, article_no)`) và tập
Điều vàng `G`:

- **Recall@k** — bằng 1 nếu top-k có ít nhất một Điều trong `G`.
- **Full recall@k** — tỷ lệ các Điều vàng xuất hiện trong top-k:
  `|top-k ∩ G| / |G|`.
- **MRR@k** — nghịch đảo thứ hạng của Điều vàng đầu tiên.
- **nDCG@k** — gain nhị phân, chiết khấu `1/log2(rank+1)`, chuẩn hoá theo IDCG.
- **Hit@1** — Điều đứng đầu có đúng vàng hay không.

### Trích dẫn

Từ #2 (W1-C2), citation được khử trùng theo `(doc_id, article_no)` trước khi
tính:

- **Citation precision** — `|Điều trích dẫn đúng| / |trích dẫn duy nhất|`.
  Trích dẫn không định danh được Điều (`article_no` rỗng) vẫn nằm trong mẫu số
  và được tính là **sai**; cùng số Điều nhưng khác văn bản cũng là sai.
- **Citation recall** — `|Điều vàng được trích dẫn| / |G|`. Trước #2, evaluator
  cho recall bằng 1 chỉ cần **một** citation đúng, nên câu cần 2 Điều mà chỉ
  trích 1 Điều vẫn đạt recall tối đa.

**Phiên bản thước đo theo từng artifact** (không so trực tiếp số giữa các phiên
bản):

| Artifact | Citation recall | joint |
|---|---|---|
| Baseline trước #12 và snapshot sau #12 ở mục 4 (`docs/eval/w1-a1-results.json`) | evaluator cũ: 1 nếu có ≥ 1 citation đúng | chưa có |
| Ablation A2 (#28, đã gộp vào `main` 05/12/2026; `scripts/run_ablation.py` riêng) | theo tập Điều vàng, khử trùng theo `(doc_id, article_no)` | `joint_proxy` / `joint_strict` tự tính trong script |
| Từ #2 (`legal_rag.eval.metrics`, dùng chung) | theo tập Điều vàng; trích dẫn thiếu số Điều tính là sai | `joint_proxy` / `joint_strict` như dưới đây |

Ví dụ trên `docs/eval/w1-a1-results.json`: q21 (vàng Điều 66, 99) và q22 (vàng
Điều 68, 100) chỉ trích 1 Điều, evaluator cũ ghi citation recall 1,0; theo định
nghĩa #2 là 0,5 (F1 = 2/3) và `joint_strict` = 0.
- **Citation F1** — trung bình điều hoà của hai giá trị trên.

### Thước đo kết hợp

- **joint_proxy** = `hit@1` **và** `citation_precision >= 0.5` **và**
  `contains_all`. Chỉ là **proxy**, không phải "đúng tuyệt đối": vẫn đạt khi
  thiếu một Điều bắt buộc hoặc một nửa citation sai.
- **joint_strict** = `full_recall@k == 1.0` **và** `citation_recall >= 0.5`
  (câu một Điều) hoặc `>= 1.0` (câu nhiều Điều) **và** `contains_all`
  (**và** `claim_support >= 0.7` khi câu trả lời do LLM sinh, xem #5).
- **article_hit@1** (= Hit@1 của truy hồi, tách khỏi citation) và
  **gold_coverage@k** (= Full recall@k) được ghi riêng cho từng câu.
- Báo cáo có **CI 95%** bootstrap (1.000 lần lấy mẫu lại, seed cố định) cho
  Recall@k, MRR@k, Hit@1, citation F1, joint_proxy, joint_strict, và bảng
  **theo nhóm câu hỏi** (`category`).
- Cách đọc CI: đó là khoảng tin cậy của **trung bình một thước đo, trên một cấu
  hình, với đúng bộ câu đã chạy**; độ rộng phụ thuộc số câu và phân bố điểm,
  không phải một bảo đảm chung. CI của từng cấu hình **không** phải kiểm định
  chênh lệch giữa hai cấu hình chạy trên cùng bộ câu: muốn kết luận cấu hình
  nào tốt hơn cần bootstrap ghép cặp (paired) trên chênh lệch từng câu; nếu chưa
  có thì chỉ ghi kết luận mô tả kèm giới hạn.
- Bộ không có câu trả lời được (ví dụ chỉ câu ngoài miền) thì các thước đo truy
  hồi/trích dẫn/joint và CI của chúng ghi 0 nhưng **không có ý nghĩa** (N/A);
  `results.md` ghi rõ khi `n_answerable = 0`.

Các hàm trên nằm trong `legal_rag.eval.metrics` để mọi báo cáo dùng chung một
định nghĩa. Script ablation của A2 (#28) vẫn tự tính joint theo cùng định nghĩa
(đối chiếu khi gộp #34); báo cáo cuối (#6) dùng trực tiếp `legal_rag.eval.metrics`.

### Kiểm chứng claim của LLM (#5)

Chỉ tính trên câu có đầu ra LLM (kể cả câu bị guard loại, chạy với `--llm`):

- **citation_faithfulness** — marker `[S i]` trỏ đúng nguồn đã cung cấp / tổng
  marker.
- **claim_support** — câu có citation và qua kiểm tra số liệu, Điều/Khoản, phủ
  định / tổng câu có citation. Đây là heuristic: không bắt được diễn giải sai
  mà không đổi số hay từ khoá.
- Với câu trả lời LLM, `joint_strict` đòi thêm `claim_support >= 0,7`.

### Câu trả lời

- **contains_rate** — tỷ lệ cụm `answer_contains` xuất hiện trong câu trả lời.
- **all_rate** — tỷ lệ câu trả lời chứa **đủ** mọi cụm vàng.
- So khớp không phân biệt dấu và khoảng trắng để tránh lỗi Unicode.

### Từ chối và độ trễ

- **answer_rate** — tỷ lệ câu có đáp án mà hệ thống **trả lời** (hành vi thực tế
  `answer`, #38 R-01); `false_refusal_rate` là phần còn lại.
- **refusal_accuracy** — tỷ lệ câu phải từ chối (`expected_behavior = refuse`, hoặc
  `answerable = false` ở bộ cũ) mà hệ thống không khẳng định câu trả lời.
- **answered_while_insufficient** — số câu hệ thống vẫn trả lời dù
  `evidence_sufficient = false`; chỉ để minh bạch, các câu này được tính là trả lời.
- **latency** — thời gian xử lý mỗi câu (ms), báo mean/p50/p95.

## 3. Cấu hình đánh giá

Các kết quả baseline trong phần này sử dụng chỉ mục đóng băng gồm 3.281
retrieval chunks được cung cấp trong repository. Không tái tạo baseline bằng
pipeline token-based W1-B2. Khi thiếu artifact, khôi phục từ checkpoint Git được
ghi trong [README](../README.md#khôi-phục-baseline) và xác minh SHA256. Các index
build mới phải được coi là candidate hoặc snapshot riêng, không mặc nhiên thay
thế baseline. Xem [báo cáo so sánh W1-B2](experiments/W1-B2-CANDIDATE-INDEX-EVALUATION-2026-12-03.md).

Chạy với cấu hình mặc định trong `legal_rag/config.py`:

| Tham số | Giá trị |
|---|---|
| Corpus | 7 văn bản, 3.281 chunk, 697 parent |
| Embedder | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384d) |
| BM25 | `k1=1.5`, `b=0.75`, token `w:`/`f:`/`b:` |
| `top_k_bm25` | 60 |
| `top_k_dense` | 100 |
| `top_k_fused` | 60 |
| `top_k_final` | 6 |
| Fusion | RRF, `k=60` |
| Reranker | `heuristic` |
| `article_ranking` | `true` (bật mặc định, tắt được để ablation) |
| `expand_parent` | `true` (độc lập với `article_ranking`) |
| `allow_soft_filter` | `true` |
| `min_confidence` | 0,60 |
| `answer_max_sentences` | 4 (12 khi câu hỏi liệt kê) |
| LLM | Không dùng (`extractive`) |

Chạy lại:

```powershell
cd E:\Ai_Project
& $PY -m legal_rag eval --warmup 3
```

Từ #1 (W1-C1), lệnh `eval`:

- mặc định chạy **extractive**, bỏ qua `LEGAL_RAG_LLM_PROVIDER` trong `.env`;
  thêm `--llm` để đo chế độ LLM, `--no-llm` để ép extractive;
- chạy `--warmup N` câu đầu (mặc định 3) để nạp model/cache, không tính điểm
  và không tính độ trễ;
- `--out <thư mục>` để ghi báo cáo ra chỗ khác, không ghi đè bản chính.
  `data/eval/results.json|md` là nguồn số chính thức: chỉ **lệnh chuẩn** (bộ
  `data/eval/questions.jsonl`, extractive, `k=10`, embedder/reranker mặc định)
  được ghi vào đó khi không có `--out`. Run khác chuẩn (`--llm`, `--questions`
  khác, `--k` khác, `--embedder`/`--reranker`) mà thiếu `--out` sẽ bị từ chối
  (mã thoát 2); muốn thay báo cáo chính thức có chủ đích thì truyền
  `--out data/eval`. Kiểm tra theo **cấu hình hiệu lực**: biến môi trường
  `LEGAL_RAG_*` đổi một tham số quyết định kết quả (chỉ mục, embedder, reranker,
  fusion, các `top_k_*`, `article_ranking`, `expand_parent`, `min_confidence`, …;
  danh sách ở `legal_rag/eval/protocol.py`) khỏi mặc định của `Settings` cũng tính
  là khác chuẩn, ví dụ `LEGAL_RAG_RERANKER=none` (#33 R-04a);
- ghi thêm vào báo cáo: `settings.mode` (chế độ **cấu hình**), `settings.method`,
  `warmup` (số lượt **thực sự** chạy) và `warmup_requested`,
  `index_manifest_hash`, `git` (`commit` đầy đủ, `state` = clean | dirty |
  unknown), `provenance_warnings`, `generation` (số câu theo chế độ,
  `mode_effective` = chế độ **thực tế** suy từ từng câu, `llm_used`,
  `llm_fallback`, lỗi LLM theo loại) và `latency_ms.retrieval` /
  `latency_ms.generation`; mỗi câu có `answer_mode`, `llm_used`, `llm_fallback`,
  `llm_error`, `retrieval_ms`, `generation_ms`. `generation_ms` là phần thời
  gian còn lại sau truy hồi (gồm sinh câu trả lời và hậu xử lý);
- sha256 bộ câu hỏi và `index_manifest_hash` lấy **lúc nạp** (bộ câu hỏi đọc
  một lần, hash trên đúng byte đã chấm); nếu file trên đĩa đổi trong lúc chạy,
  báo cáo giữ định danh lúc nạp và ghi vào `provenance_warnings`. Evaluator và
  `/health` dùng chung một contract manifest (`legal_rag/index/manifest.py`):
  object JSON có `n_chunks`, `n_docs`, `n_parents` là số nguyên; manifest sai
  contract thì `/health` báo degraded và báo cáo eval có hash rỗng (#33 R-02).
  Kiểm tra provenance đầy đủ của chỉ mục vẫn là `scripts/verify_index.py` (B3);
- `llm_error`, cảnh báo và log chỉ ghi **mã lỗi an toàn** (tên lớp, loại lỗi,
  mã HTTP, ví dụ `LLMError: HTTP 401`), không bao giờ ghi nội dung phản hồi của
  nhà cung cấp.
- `index_manifest_hash` là sha256 của **nội dung** `manifest.json` đã chuẩn hoá
  JSON (`sort_keys`), nên checkout CRLF (Windows, git autocrlf) hay LF cho cùng
  giá trị; 12 ký tự đầu trùng `index_version` của `/health`. Giá trị này khác
  sha256 tính theo byte của file (byte phụ thuộc CRLF/LF của checkout).

hoặc:

```powershell
& $PY -c "from legal_rag.config import default_settings; from legal_rag.eval import Evaluator; s=default_settings(); Evaluator(s).run(s.eval_dir/'questions.jsonl', k=10)"
```

Kết quả ghi vào `data/eval/results.json` (chi tiết từng câu) và
`data/eval/results.md` (bảng tóm tắt).

## Báo cáo cuối: một lệnh (#6, W1-C6)

```powershell
# Báo cáo chính thức (ghi data/eval/): phải đủ phạm vi của #6
python scripts/run_final_eval.py --candidate-index <chỉ mục candidate> `
    --candidate-label B2 --candidate-ref-corpus-sha256 <sha256 corpus của artifact gốc> `
    --candidate-ref-doc "<tài liệu kết quả của artifact gốc>" `
    --with-llm --gpu-usd-per-hour <USD/giờ> --gpu-label "<nguồn, ngày tra>"
# Chạy thử hoặc thiếu phạm vi: bắt buộc --out
python scripts/run_final_eval.py --out <thư mục> --no-compare-retrieval
python scripts/run_final_eval.py --llm --out data/eval/llm   # chạy chính bằng LLM (khác chuẩn)
# Chấm lại hành vi từ câu trả lời đã lưu, không chạy lại truy hồi/LLM (#38 R-01)
python scripts/run_final_eval.py --rescore --candidate-label B2 `
    --candidate-ref-corpus-sha256 <…> --candidate-ref-doc "<…>"
```

**Bảo vệ báo cáo chính thức (#38 R-03).** Giống `python -m legal_rag eval`, chỉ lần
chạy chuẩn (extractive, `k=10`, không biến `LEGAL_RAG_*` nào khác chuẩn) **và đủ
phạm vi** (so sánh truy hồi, `--candidate-index`, `--with-llm`) mới được ghi vào
`data/eval/` khi không có `--out`. Thiếu một điều kiện thì lệnh dừng trước khi
chạy (mã thoát 2). Các bước kiểm tra khác:

- Lệnh dừng trước khi chạy nếu thư mục đích còn `final/compare`, `final/candidate`
  hoặc `final/llm` của lần trước mà lần này không chạy lại, để báo cáo mới không đi
  kèm artifact cũ.
- `--with-llm` (và `--llm`) dựng client LLM rồi gọi `GET <base_url>/models` (không
  sinh token) **trước** khi chạy. Lệnh dừng nếu thiếu cấu hình, thiếu key, không
  kết nối được, gặp lỗi HTTP, hoặc model không có trong danh sách. Riêng 404 chỉ
  cảnh báo, vì một số máy chủ không có endpoint này.
- Mọi file được ghi vào thư mục tạm cạnh thư mục đích và chỉ được chuyển vào khi
  chạy xong. Lỗi giữa chừng thì thư mục đích không đổi. Các file khác trong
  `data/eval/` (bộ câu hỏi, ablation, `final/run_log/`) không bị đụng tới.
- `--rescore` chấm lại hành vi của mọi `results.json` đã lưu bằng cùng hàm với
  runner, và chỉ đổi các khối hành vi. Lệnh ghi khối `rescored` (lý do, commit,
  thời điểm, câu đổi kết quả) vào từng `results.json` và `final_report.json`;
  snapshot vẫn là của lần chạy gốc.

Lệnh chạy cùng một chỉ mục và cấu hình trên `questions.jsonl` (ghi
`results.json|md`, nguồn số chính), `ood_hard`, `robustness`, `ambiguous`,
`demo_questions` (ghi `final/<bộ>/`), rồi sinh `final_report.md|json`: snapshot
(commit, trạng thái git, định danh manifest chỉ mục (`index_manifest_hash`), sha256 corpus `chunks.jsonl`,
embedder, cấu hình hiệu lực, môi trường Python/torch/GPU), bảng truy hồi/trích
dẫn/joint, CI 95%, answer/refuse/clarify tách riêng từng bộ, độ trễ tách truy
hồi/sinh, số câu fallback, phân loại lỗi theo taxonomy của #6
(`legal_rag/eval/analysis.py`) với top 10 lỗi, ví dụ định tính, các so sánh, chi
phí ước tính và hạn chế; kèm `slide_table.md` là bảng 1 trang cho slide đọc từ
cùng `final_report.json`.

So sánh (#6) dùng cùng bộ câu hỏi, mỗi dòng đổi đúng một yếu tố so với cấu hình
mặc định (hybrid + heuristic + article-level + expand_parent):

- **BM25 / dense / hybrid và article-level tắt/bật** (mặc định chạy,
  `--no-compare-retrieval` để bỏ) → `final/compare/<cấu hình>/<bộ>/`. Cùng chỉ
  mục, cùng tiến trình; tính theo thước đo C2/C5 hiện tại, thay cho bảng ablation
  lịch sử của A2 (tính trước C2, mục 4).
- **Chỉ mục baseline vs candidate** (`--candidate-index`, ví dụ B2 dựng lại theo
  README mục "Tạo candidate mới") → `final/candidate/<bộ>/`. Chỉ mục candidate
  không commit. Báo cáo ghi riêng hai loại hash, không lẫn (#38 R-02):
  - **định danh manifest** `index_manifest_hash`: băm JSON chuẩn hoá, cùng cách
    với `/health` và `results.json`;
  - **sha256 file** `manifest.json`: băm theo byte.

  Kèm theo là sha256 corpus và commit build, đọc từ manifest.
  `--candidate-ref-corpus-sha256` và `--candidate-ref-doc` đối chiếu corpus với
  artifact tham chiếu (ví dụ B2 gốc). Nếu không khớp, hoặc không có tham chiếu,
  báo cáo và slide ghi candidate là **chưa xác minh đồng nhất** với artifact gốc.
- **Extractive vs LLM** (`--with-llm`, LLM theo `LEGAL_RAG_LLM_*`, cùng chỉ mục và
  cấu hình truy hồi) → `final/llm/<bộ>/`; báo cáo ghi số câu có truy hồi giống hệt
  giữa hai chế độ.

**Chi phí ước tính:** token đo từ `usage` trong phản hồi của nhà cung cấp (trường
`llm_usage` từng câu, `generation.llm_tokens` mỗi bộ, kể cả câu bị claim guard
loại) và thời gian LLM đo được, nhân với đơn giá nhập ở dòng lệnh
(`--gpu-usd-per-hour` cho tự host, `--price-in/--price-out` USD mỗi 1M token cho
API; `--gpu-label`/`--price-label` ghi nguồn và ngày tra). Lệnh không tự tra giá;
thiếu đơn giá thì chỉ báo token và thời gian. Lần gọi không có `usage` được đếm
riêng và khi đó không tính tiền API.
Bộ nào có câu có đáp án mà thiếu `doc_id` (ví dụ `demo_questions.jsonl` cũ, trước
khi có bộ demo có gold kiểm chứng của B4, #10) thì không chấm được truy hồi/trích
dẫn: lệnh bỏ qua cả bộ và ghi lý do ở mục "Bộ bị bỏ qua" của báo cáo.

Số chính thức phải chạy trên máy có PyTorch + MiniLM với đúng chỉ mục
`data/index` trên `main` (3.281 chunk, `index_version` `8ea5b356f433`). Việc chốt
và kiểm tra chỉ mục thuộc B3 (#9, đã vào `main` qua #39): trước khi chạy eval cuối,
chạy `python scripts/verify_index.py` và đối chiếu `docs/BASELINE.md`. Frozen
baseline 3.281 được báo **LEGACY/UNVERIFIED** vì metadata build lịch sử thiếu
(`--strict` không chấp nhận) — đó là trạng thái đã ghi trong `docs/BASELINE.md`,
không phải lỗi mới. Báo cáo ghi commit và `index_manifest_hash` (12 ký tự đầu =
`index_version`) để đối chiếu. Số chạy bằng embedder hashing chỉ để kiểm tra pipeline.
Lệnh này dùng cùng quy ước "lệnh chuẩn" với `python -m legal_rag eval`, kể cả kiểm
tra biến môi trường `LEGAL_RAG_*` (#33 R-04a).

**Lần chạy chính thức (bản cuối):** 06/12/2026, một lệnh trên commit `29224ae` (git
clean), trong notebook Kaggle: GPU Tesla T4, 4 vCPU, Python 3.13.16, torch
2.11.0+cu130, sentence-transformers 5.7.0, MiniLM revision `e8f8c211…`:

```text
python scripts/run_final_eval.py --warmup 3 --out <ngoài repo> \
    --candidate-index <b2/index> --with-llm \
    --gpu-usd-per-hour 0.35 --gpu-label "Google Cloud Compute Engine, NVIDIA T4 on-demand, chỉ phí GPU; …, tra 06/12/2026"
```

- `verify_index.py` trên `data/index`: PASS cấu trúc, provenance LEGACY/UNVERIFIED
  như `docs/BASELINE.md`. Mọi bộ câu hỏi đúng byte trong git.
- Kết quả: [`data/eval/final_report.md`](../data/eval/final_report.md),
  [`data/eval/slide_table.md`](../data/eval/slide_table.md) (bảng 1 trang),
  `data/eval/results.*` (dev), `data/eval/final/<bộ>/`, `final/compare/`,
  `final/candidate/`, `final/llm/`. Không bộ nào bị bỏ qua.
- Bằng chứng lần chạy trong `data/eval/final/run_log/`: cấu hình, môi trường, log
  lệnh, log dựng và kiểm tra chỉ mục candidate, kết quả kiểm tra độc lập câu LLM
  của từng bộ. Log Ollama (776 KB) giữ ngoài repo; cả 110 request đều có
  `truncated = 0`, prompt dài nhất dưới ngữ cảnh 16.384 token.
- **Tái lập giữa hai môi trường:** chế độ extractive trên Kaggle cho kết quả
  **giống hệt 99/99 câu** với lần chạy trước trên Windows 11 chỉ CPU (commit
  `40a42c1`, commit artifact `471ae95`): cùng danh sách truy hồi, trích dẫn, câu trả
  lời và mọi metric. Chỉ độ trễ khác (p50 khoảng 140–170 ms trên Kaggle so với
  75–114 ms trên i9-13900H).
- **Chấm lại hành vi (#38 R-01).** Sau review #38, hành vi answer/refuse/clarify
  của mọi `results.json` được chấm lại từ câu trả lời đã lưu, bằng
  `python scripts/run_final_eval.py --rescore …` trên commit `71c4c06` (git clean).
  Lần chấm lại không chạy truy hồi hay LLM. Chỉ một câu đổi kết quả: `a07` của
  `final/llm/ambiguous` (clarify 3/10 → 2/10). Các số khác giữ nguyên.
  `final_report.*` và từng `results.json` ghi khối `rescored`.

### Kết luận từ báo cáo cuối

Số dưới đây đọc từ `final_report.json` của lần chạy trên; mỗi so sánh chỉ đổi một
yếu tố, chạy một lần.

- **Truy hồi:** cấu hình mặc định (hybrid + article-level) tốt nhất hoặc bằng trên
  mọi bộ có đáp án. Bộ dev, joint_strict · Hit@1: mặc định 0,880 · 0,960; BM25
  0,720 · 0,880; dense 0,440 · 0,800; tắt article-level 0,840 · 0,920. Dense
  đơn lẻ có tỷ lệ từ chối/hỏi lại cao (ood 19/27, ambiguous 8/10) chỉ vì nó từ
  chối cả câu có đáp án (dev 11/25), không phải ưu điểm.
- **Chỉ mục B2 dựng lại** (6.981 chunk, 1.216 parent, trung bình 93,98 token,
  tối đa 120; `verify_index.py --strict` PASS) **thấp hơn baseline** dưới cùng
  cấu hình tích hợp và protocol C6: dev joint_strict 0,800 so với 0,880,
  robustness 0,278 so với 0,389, demo 0,636 so với 0,818; ood/ambiguous như nhau.
  Kết luận giống báo cáo B2 (2026-12-03): giữ `data/index` làm chỉ mục mặc định.
  **Đây là chỉ mục dựng lại theo cấu hình B2, chưa xác minh đồng nhất với
  artifact B2 gốc.** sha256 corpus dựng lại (`97b96ddc…`) khác số B2 gốc ghi trong
  `docs/BASELINE.md` (`fd9fcdcf…`), dù số chunk/parent/token trùng. Chưa xác định
  được nguyên nhân, vì không có file corpus của B để so. Kết quả của artifact B2
  gốc (bộ dev, thước đo trước C2) xem
  [báo cáo B2](experiments/W1-B2-CANDIDATE-INDEX-EVALUATION-2026-12-03.md); không
  so trực tiếp với các số trên. Hai hash của candidate:
  - định danh manifest `e92db880…`: chuẩn hoá, khớp `results.json`;
  - sha256 file `manifest.json` `9843277a…`.

  Trước #38, báo cáo cuối ghi số sau dưới nhãn "manifest", nên dễ lẫn với số
  trước (R-02).
- **Extractive vs LLM** (`qwen2.5:14b` qua Ollama, cùng truy hồi ở 99/99 câu): LLM
  từ chối đúng nhiều hơn hẳn ở `ood_hard` (21/27 so với 6/27) và tốt hơn ở
  robustness (trả lời đúng 11/18 so với 8/18, joint_strict 0,500 so với 0,389),
  xử lý đúng câu mơ hồ (hỏi lại hoặc từ chối) 2/10 so với 1/10 (trước khi chấm
  lại theo #38 R-01 ghi 3/10: `a07` được LLM trả lời thẳng dù dưới ngưỡng tin cậy,
  nhưng bị tính là đúng); nhưng bộ dev joint_strict 0,840 so với
  0,880 và demo 0,727 so với 0,818. Độ trễ p50 5,4–13,3 s so với khoảng 0,15 s.
  Kiểm tra độc lập (không dùng `claims.py`) trên 81 câu do LLM trả lời: 0 marker
  sai, 0 số liệu lệch nguồn, 0 Điều ngoài nguồn. So với lần đo #36 trên dev
  (`5a92688`): `u01`, `u03` nay thành thông báo từ chối chuẩn do bản sửa R-01
  (vẫn đúng); joint_strict giảm 0,88 → 0,84 chỉ do `q23`, nơi LLM sinh khác đi
  (marker dạng `[Điều 17 khoản 1]`, thiếu cụm đáp án), không liên quan claim guard.
- **Chi phí ước tính:** 93 lần gọi LLM cho 99 câu, trung bình 1.184,5 token vào và
  123,3 token ra mỗi lần (đo từ `usage`); 9,47 s LLM mỗi câu trên T4. Theo đơn giá
  GPU giả định 0,35 USD/giờ (chỉ GPU, một luồng, không batch): khoảng 0,92 USD cho
  1.000 câu. Extractive không gọi LLM.

Nhóm **không có bộ test độc lập**: mọi bộ trên đều do nhóm soạn, và bộ ngoài
YuITC/BKAI chưa xác minh được quyền sử dụng nên không dùng (B5, #19 —
[`docs/experiments/W1-B5-EXTERNAL-DATASET-LICENSE.md`](experiments/W1-B5-EXTERNAL-DATASET-LICENSE.md)).
Báo cáo cuối ghi rõ giới hạn này ở mục "Hạn chế".

## 4. Kết quả

Số chính thức hiện tại là báo cáo cuối (#6) ở trên:
[`data/eval/final_report.md`](../data/eval/final_report.md) và
[`data/eval/slide_table.md`](../data/eval/slide_table.md). Bộ dev theo thước đo
C2/C5: Recall@10 1,000; MRR@10 0,973; Hit@1 0,960; Citation F1 0,933;
`joint_strict` 0,880.

### Snapshot lịch sử sau #12

Bảng dưới đây dùng thước đo **trước C2** (citation recall cũ) và giữ lại để đối
chiếu; không so trực tiếp với báo cáo cuối. `k = 10`, 30 câu, đo trên máy CPU
(Windows 11, Python 3.14):

| Nhóm | Thước đo | Giá trị |
|---|---|---:|
| Truy hồi | Recall@10 | **1,0000** |
| Truy hồi | Full recall@10 | **1,0000** |
| Truy hồi | MRR@10 | **0,9733** |
| Truy hồi | nDCG@10 | **0,9800** |
| Truy hồi | Hit@1 | **0,9600** |
| Trích dẫn | Precision | **0,9600** |
| Trích dẫn | Recall | **0,9600** |
| Trích dẫn | F1 | **0,9600** |
| Câu trả lời | contains_rate | **0,9600** |
| Câu trả lời | all_rate | **0,9600** |
| Từ chối | answer_rate (câu có đáp án) | **1,0000** |
| Từ chối | refusal_accuracy (câu ngoài miền) | **1,0000** (5/5) |
| Độ trễ | mean | **73,9 ms** |
| Độ trễ | p50 / p95 | **70,7 / 98,9 ms** |

Số liệu trên đo sau #12 với `article_ranking=True` **và** `expand_parent=True`
(cấu hình demo, hai cờ độc lập), tại commit
`ad3b66bfd2d038bb6df5844b963bcc9d6449a53c`, `index_version=8ea5b356f433`.
Baseline trước #12: Recall@10 0,96; MRR 0,933; nDCG 0,94; Hit@1 0,92;
Citation F1 0,907; contains_rate 0,92 (artifact gốc **NOT_AVAILABLE** — số này
được giữ làm mốc lịch sử, không dựng lại từ snapshot hiện tại).

`results.json`/`results.md` do `python -m legal_rag eval` sinh ra có thêm
`git_commit`, `dataset.sha256`, `n_questions` và toàn bộ cờ truy hồi trong
`settings` để tái lập đúng snapshot. Không trộn số giữa các lần chạy khác cấu
hình.

**Báo cáo chính thức theo quy ước #1:** [`data/eval/results.md`](../data/eval/results.md)
và `data/eval/results.json` cho bộ dev, cùng
[`data/eval/final_report.md`](../data/eval/final_report.md) và
`data/eval/final/<bộ>/results.*` cho các bộ khác, sinh ngày 06/12/2026 trong
cùng một lần chạy `python scripts/run_final_eval.py` trên commit `29224ae` (git
clean, MiniLM, dense bật, extractive cho lần chạy chính; Kaggle T4, xem mục báo
cáo cuối ở trên). Bộ dev chạy đúng như lệnh chuẩn `python -m legal_rag eval
--warmup 3`. Bộ câu hỏi được
đọc đúng byte trong git (LF), nên sha256 trong báo cáo khớp file trong repo. Số
của lần chạy đó xem trong chính báo cáo; bảng trên là snapshot cũ sau #12. (Ở PR
#33, artifact của C1 sinh trên commit `7a33a40`; ở nhánh này nó được thay bằng
lần chạy trên commit C6.)

**Provenance của bảng trên:** artifact đầy đủ (per-question, `git_commit`,
`dataset.sha256`, `index.stats()`, `settings`, `generated_at`) được lưu tại
[`docs/eval/w1-a1-results.json`](eval/w1-a1-results.json) và bảng tóm tắt tại
[`docs/eval/w1-a1-results.md`](eval/w1-a1-results.md). Đây là bản chạy trên
đúng head của nhánh `feat/w1-a1-article-ranking`; commit/trạng thái dirty và
định danh index được ghi trong file. Từ #1 (W1-C1), `data/eval/results.json|md`
không còn bị `.gitignore` và là nguồn số chính thức của lần chạy chuẩn
(`python -m legal_rag eval --warmup 3`); artifact trong `docs/eval/` là snapshot
lịch sử của #12, giữ nguyên để đối chiếu. Baseline trước #12 không còn artifact
gốc — ghi `NOT_AVAILABLE` thay vì dựng lại số.

Độ trễ trung bình bị kéo lên bởi câu đầu tiên (nạp model embedding); p50 phản
ánh tốt hơn tốc độ ổn định sau khi model đã sẵn sàng.

### Theo nhóm (snapshot sau #12)

| Nhóm | n | Hit@1 | Recall@10 | Citation P | Answer rate |
|---|---:|---:|---:|---:|---:|
| Lao động | 7 | 1,00 | 1,00 | 1,00 | 1,00 |
| Hôn nhân và gia đình | 3 | 1,00 | 1,00 | 1,00 | 1,00 |
| Căn cước | 3 | 1,00 | 1,00 | 1,00 | 1,00 |
| Đất đai | 3 | 1,00 | 1,00 | 1,00 | 1,00 |
| Nhà ở | 3 | 1,00 | 1,00 | 1,00 | 1,00 |
| Bảo hiểm xã hội | 3 | 1,00 | 1,00 | 1,00 | 1,00 |
| Doanh nghiệp | 3 | 0,67 | 1,00 | 0,67 | 1,00 |
| Ngoài miền | 5 | — | — | — | từ chối đúng 5/5 |

Sau #12, q20 đã được sửa cả truy hồi **và** citation (Điều 64); q25 vẫn xếp
Điều 204 trên Điều 47. Phân tích dưới đây giữ làm hồ sơ lỗi và trạng thái xử lý.

### Ablation thành phần truy hồi (A2 / #13)

> So sánh BM25/dense/hybrid và article-level theo thước đo hiện tại (C2/C5), trên
> cả 5 bộ, nằm trong báo cáo cuối (mục "Báo cáo cuối" ở trên và
> `data/eval/final/compare/`). Phần dưới đây là ablation lịch sử của A2 trên bộ dev,
> giữ nguyên để đối chiếu.

Một lệnh tái lập (luôn ghi vào thư mục run mới):

    python scripts/run_ablation.py --out-dir data/eval/ablation_runs/<UTC>

Script dùng **cùng một chỉ mục**, cùng `k = 10`, warmup 3 câu và cùng 30 câu dev; run
chính thức kiểm tra dataset/split (25 câu trả lời được + 5 OOD) và index MiniLM tại
`data/index` **trước khi nạp model**. Dataset/index khác chỉ chạy được với
`--allow-exploratory` và artifact mang nhãn `protocol = exploratory`. Script không
ghi đè `ablation.json`/`ablation.md` đã có; lịch sử ở `data/eval/ablation.*` được giữ
nguyên và run mới ghi vào thư mục run mới. Kết quả run mới nhất nằm ở
`data/eval/ablation_runs/<UTC>/ablation.md` và `ablation.json`.

| Cấu hình | R@10 | MRR@10 | Hit@1 | nDCG@10 | joint_proxy | joint_strict |
|---|---:|---:|---:|---:|---:|---:|
| BM25 + none | 0,960 | 0,818 | 0,760 | 0,853 | 0,000 | 0,000 |
| BM25 + heuristic | 0,960 | 0,933 | 0,920 | 0,940 | 0,800 | 0,720 |
| Dense + heuristic | 0,960 | 0,887 | 0,840 | 0,905 | 0,440 | 0,440 |
| Hybrid + heuristic | 0,960 | 0,933 | 0,920 | 0,940 | 0,880 | 0,800 |
| Hybrid + heuristic + article-level | 1,000 | 0,973 | 0,960 | 0,980 | 0,880 | 0,840 |
| Hybrid + heuristic + expand_parent | 1,000 | 0,938 | 0,920 | 0,952 | 0,920 | 0,840 |
| **Hybrid + heuristic + article-level + expand_parent** (mặc định) | **1,000** | **0,973** | **0,960** | **0,980** | **0,960** | **0,880** |

Đọc bảng:

- Trên bộ dev này BM25 + heuristic **bằng hệt** Hybrid; dense yếu hơn. Chưa có
  bằng chứng dense mang lại giá trị, nên không được viết ngược lại trong báo cáo.
  Báo cáo cuối (#6) đo thêm khi **bật** article-level. Trên dev, BM25 +
  article-level đạt joint_strict 0,720 · Hit@1 0,880, còn hybrid + article-level
  (mặc định) đạt 0,880 · 0,960. Như vậy với cấu hình mặc định, phần dense trong
  hybrid có đóng góp trên bộ dev này (một lần chạy, 25 câu).
- Article-level ranking tăng R@10 0,96 → 1,00, Hit@1 0,92 → 0,96, nDCG 0,94 →
  0,98 nhưng một mình nó **không** tăng `joint_proxy` (0,880) và chỉ tăng nhẹ
  `joint_strict` (0,800 → 0,840).
- `expand_parent` một mình tăng `joint_proxy` 0,880 → 0,920 nhờ đưa cả Điều vào
  ngữ cảnh; kết hợp article-level + `expand_parent` đạt 0,960 / 0,880. Hai cờ
  độc lập nên bảng đo được đóng góp riêng và phần bổ trợ lẫn nhau, không còn
  ràng buộc `expand_parent or article_ranking`.
- `joint_proxy` = `hit@1` **và** `citation_precision >= 0.5` **và**
  `contains_all`; `joint_strict` yêu cầu đủ **mọi** Điều vàng và citation recall
  đã khử trùng. Hai thước đo trong bảng do script A2 tự tính, trước khi C2 (#34)
  và C5 (#36) gộp. Báo cáo cuối (#6) dùng định nghĩa chung trong
  `legal_rag.eval.metrics`, gồm cả `claim_support` cho câu LLM.
- Bộ dev chỉ có 25 câu trả lời được; chênh lệch dưới ~0,04 có thể là nhiễu. Cấu
  hình cuối được chọn theo `joint_strict → joint_proxy → nDCG → MRR` và đã set
  trong `legal_rag/config.py` + `.env.example`; không tune trên test/OOD.
- Kết quả ablation được đo ở `k = 10`; cấu hình demo thực tế dùng
  `top_k_final = 6` (xem mục cấu hình). Không suy diễn chất lượng demo từ bảng
  ablation k=10 khi chưa chạy lại đúng cấu hình demo.

- Run mới nhất (`data/eval/ablation_runs/<UTC>/ablation.{json,md}`, protocol
  `official-dev-ablation`) tái lập ra **cùng các con số** với artifact lịch sử ở
  `data/eval/ablation.{json,md}`; script commit `aeabbf6` giữ nguyên cờ
  `joint_strict`/`joint_proxy`, thêm `Ans%`, `FalseRef%`, `UArt@10` và bảng so sánh
  ghép (paired) với Hybrid + heuristic.
- `Ans%` = tỷ lệ câu trả lời **được** trả lời lại trong run (`evidence_sufficient`;
  script A2 chỉ chạy extractive, nơi cờ này trùng với hành vi thực tế, xem #38 R-01);
  `FalseRef%` = tỷ lệ câu **bị** trả lời/thay vì từ chối không đúng. `UArt@10` = số
  Điều khác nhau trung bình trong ngữ cảnh 10 phần tử trả lời.

- `answer_rate`/confidence là kết quả **end-to-end** dưới cùng confidence policy, không
  phải phép đo độc lập của retriever. Cấu hình `BM25 + none` không có feature heuristic
  (coverage/phrase/title/bm25) nên confidence thường thấp ngưỡng 0,60; `joint_* = 0` ở
  những cấu hình đó là do câu hỏi không có đáp án trong retrieval, không phải retrieval
  sai. `refusal_accuracy` trên 5 câu OOD chỉ có nghĩa khi được so sánh với
  `false_refusal_rate` của cùng run.
- Cấu hình được chọn: `hybrid-heuristic-article-expand` (`joint_strict = 0,880`,
  `joint_proxy = 0,960`) với trạng thái **`tentative_on_dev`** — chọn theo
  `joint_strict → joint_proxy → nDCG → MRR`. Chênh lệch 1–2 câu chưa có ý nghĩa
  thống kê. C2 (#34) đã gộp và báo cáo cuối (#6) đo lại cấu hình này trên cả 5
  bộ; vẫn chưa có tập held-out độc lập.
- Khác biệt ghép (paired) vs Hybrid + heuristic: cấu hình chọn **tốt hơn 2 câu /
  không khéo 0 câu / giống 23 câu** ở cả `joint_strict` lẫn `joint_proxy` trên 25 câu
  dev. Đây là khác biệt chính xác, chưa có CI/bootstrap để khẳng định chuẩn thống kê
  so với C2 (#34); 1–2 câu chênh lệch **không** nên được coi là ý nghĩa thống kê.

## 5. Phân tích lỗi

### q20 — đã sửa: Điều 64 top-1 và citation cũng là Điều 64

- Câu hỏi: “Người lao động tham gia bảo hiểm xã hội bắt buộc cần có thời gian
  đóng bao nhiêu năm để được hưởng lương hưu?”
- Vàng: `luat-bao-hiem-xa-hoi-2024` — Điều 64.
- Trước #12: hệ thống trả lời bằng Điều 70 (“Hưởng bảo hiểm xã hội một lần”),
  trong đó có cụm “chưa đủ 20 năm” và “15 năm”, nên câu trả lời vẫn chứa thông
  tin số nhưng **sai Điều**.
- Sau #12: Điều 64 đứng **#1** (hit@1 = 1), nhưng `_focus_chunks` vẫn giữ thêm
  Điều 70 trong nhóm điểm ≥ 95 % và extractive chọn câu từ Điều 70, nên
  citation F1 vẫn 0.
- Sau khi sửa chọn ngữ cảnh (R-02): `_focus_chunks` dùng `article_score` do
  retriever bảo toàn thay vì xếp lại bằng chunk score. Kết quả hiện tại:
  retrieval top-1 = Điều 64, citation = **Điều 64**, citation F1 của q20 = 1.

Nguyên nhân truy hồi (đã xử lý):

- Điều 70 chứa nhiều từ khoá trùng câu hỏi (“thời gian đóng”, “năm”, “hưởng”,
  “bảo hiểm xã hội”) và các con số 15/20 năm, nên BM25 và dense đều xếp cao.
- Tiêu đề Điều 64 có thể là “Điều kiện hưởng lương hưu” nhưng tín hiệu tiêu đề
  chưa đủ mạnh so với độ phủ nội dung của Điều 70.

Đã áp dụng: tăng tín hiệu khớp **tiêu đề Điều** khi câu hỏi có ý định điều kiện
(`condition_hit`), xếp hạng theo Article (gom toàn bộ khoản trước khi chọn
top-k), và bảo toàn `article_score`/`article_rank` sang bước chọn ngữ cảnh.

### q25 — Điều 47 vẫn bị Điều 204 lấn

- Câu hỏi: “Thành viên công ty trách nhiệm hữu hạn hai thành viên trở lên phải
  góp vốn trong thời hạn bao nhiêu ngày?”
- Vàng: `luat-doanh-nghiep-2020` — Điều 47.
- Hệ thống trích Điều 204 (“Chuyển đổi công ty cổ phần thành công ty TNHH hai
  thành viên trở lên”), nơi có “thời hạn 10 ngày” và “góp vốn”.
- Sau #12: article-level ranking **chưa sửa** q25; Điều 204 vẫn top-1, Điều 47
  ở vị trí 3. Citation và câu trả lời vẫn sai (citation F1 = 0).
- Báo cáo cuối (#6) cho cùng kết quả với cấu hình mặc định. Không cấu hình nào
  trong phần so sánh sửa được q25: BM25, dense, tắt article-level, chỉ mục B2 dựng
  lại. Chế độ LLM cũng không sửa được: LLM từ chối trên cùng truy hồi.

Nguyên nhân:

- Cụm “công ty trách nhiệm hữu hạn hai thành viên trở lên” xuất hiện trong cả
  hai tiêu đề; Điều 204 còn chứa “thời hạn … ngày” đúng loại câu hỏi.
- Định ngữ số lượng (“hai”) không phân biệt được vì cả hai đều có “hai thành
  viên”; cần tín hiệu ngữ nghĩa/mục đích (góp vốn thành lập vs chuyển đổi).

Hướng cải thiện: thêm đặc trưng “động từ hành vi” (góp vốn thành lập, đăng ký
thay đổi…), hard negative mining từ các Điều có tiêu đề gần giống, hoặc
cross-encoder. A2 (#28) và báo cáo cuối (#6) đã đo bật/tắt article-level và
các cấu hình liên quan; không cấu hình nào sửa được q25.

## 6. Những gì **chưa** được đánh giá

Để tránh hiểu nhầm về mức độ hoàn thiện:

- **Ablation mới phủ truy hồi** (BM25/dense/hybrid, article-level trên cả 5 bộ
  trong báo cáo cuối; rerank, `expand_parent` trên 25 câu dev ở ablation A2);
  chưa ablation cho focus chunk, chọn câu, query expansion hay trọng số RRF, và
  chưa có tập test độc lập.
- **Chế độ LLM mới đo một lần, một model** (`qwen2.5:14b` qua Ollama trên GPU T4
  của Kaggle, xem báo cáo cuối); chưa so nhiều model, chưa đo độ dao động giữa các
  lần sinh, và chưa có người chấm câu trả lời LLM (rubric của C7, #18).
- **Chưa đo** độ chính xác thực tế của câu trả lời do con người chấm (chỉ kiểm
  tra chuỗi con).
- Câu hỏi mơ hồ (`ambiguous`, 10 câu) và câu về luật ngoài corpus hoặc văn bản hết
  hiệu lực (`ood_hard`, 27 câu) mới được đo ở mức hành vi (hỏi lại/từ chối), trên
  bộ nhỏ do nhóm tự soạn. **Chưa đo** câu hỏi đa ý hay câu cần tính toán.
- Chưa đo mức tiêu thụ bộ nhớ và throughput khi nhiều người dùng đồng thời.
- **Chưa có bộ test độc lập từ nguồn dữ liệu bên ngoài.** Bộ YuITC chưa được sử dụng do chưa xác minh đầy đủ quyền sử dụng dữ liệu upstream. Xem [báo cáo kiểm tra license W1-B5](experiments/W1-B5-EXTERNAL-DATASET-LICENSE.md). Số truy hồi/trích dẫn chính dựa trên bộ dev 30 câu (25 có đáp án). Các bộ demo, hard OOD, robustness và ambiguous do nhóm tự xây dựng cần được báo cáo riêng theo mục đích đánh giá, không được trình bày như một bộ test độc lập từ nguồn bên ngoài.

## 7. Cách thêm câu hỏi mới

Thêm một dòng vào `data/eval/questions.jsonl`:

```json
{"id": "q26", "category": "dat-dai", "question": "...", "doc_id": "luat-dat-dai-2024", "gold_articles": ["123"], "answer_contains": ["..."], "answerable": true}
```

Nguyên tắc:

- `gold_articles` phải là Điều thực sự chứa câu trả lời, không phải Điều chỉ
  nhắc tới chủ đề.
- `answer_contains` nên là cụm ngắn, ổn định (số liệu, thời hạn, điều kiện),
  tránh câu dài dễ lệch do format.
- Với câu ngoài miền, đặt `doc_id` rỗng, `gold_articles: []`,
  `answer_contains: []`, `answerable: false`.
- Giữ bộ câu hỏi **đóng băng** sau khi tinh chỉnh nếu muốn báo cáo test độc lập.

## 8. Tham chiếu

- Ch. 8, *Introduction to Information Retrieval* — Recall, MRR, nDCG, đánh giá
  truy hồi.
- Lewis et al. (2020), arXiv:2005.11401 — đánh giá RAG và tầm quan trọng của
  provenance/trích dẫn.
- Pham Tien et al. (2024), arXiv:2412.00657 — truy hồi văn bản pháp luật Việt
  Nam, dữ liệu tổng hợp, hard negatives.

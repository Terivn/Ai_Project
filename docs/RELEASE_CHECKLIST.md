# Checklist phát hành `v0.1-demo` (W1-X1, #16)

**Trạng thái:** chưa freeze. Các kiểm tra kỹ thuật dưới đây đã chạy; còn chờ review, chữ ký của cả nhóm và tag.

## Phạm vi freeze

- Tag `v0.1-demo` đặt trên commit `main` sau khi PR này được gộp.
- PR này chỉ đổi tài liệu và thêm `requirements-lock.txt`. Code và data giống hệt `92c170a` (`main` sau #38, cây `274e41bf`), tức đúng commit đã được kiểm tra bên dưới.
- Sau khi tạo tag, không sửa code hay data trên tag. Mọi sửa đổi sau đó đi vào nhánh mới.

## Kiểm tra

Máy chạy: Windows 11, ngày 07/12/2026. Bản **clone mới** của `92c170a` dùng cài đặt git mặc định. **Venv mới** dùng Python 3.13.12, cài bằng `pip install -r requirements.txt`; danh sách gói đã cài ghi trong `requirements-lock.txt`. Model MiniLM lấy từ cache Hugging Face có sẵn (`HF_HUB_OFFLINE=1`); máy chưa có cache sẽ phải tải model một lần.

| # | Mục của #16 | Cách kiểm | Kết quả |
|---|---|---|---|
| 1 | `pytest` | `python -m pytest tests -q` | **ĐẠT:** 391/391 qua (81,8 s) |
| 2 | `verify_index.py` | `python scripts/verify_index.py` | **ĐẠT:** PASS cấu trúc; provenance LEGACY/UNVERIFIED, đúng như `docs/BASELINE.md` |
| 3 | `audit_chunks.py` | `python scripts/audit_chunks.py --tokenizer-revision e8f8c211226b894fcb81acc59f3b34ba3efd5f42` | **ĐẠT:** COMPLETE. 3.281 chunk; 2.927 chunk vượt 128 token, dài nhất 560 token; 53,80% token nằm trong giới hạn. Khớp `docs/BASELINE.md` |
| 4 | Eval sạch, số khớp báo cáo | `python -m legal_rag eval --warmup 3 --out <ngoài repo>`, so từng câu với `data/eval/results.json` (bỏ qua độ trễ) | **ĐẠT:** 30/30 câu giống hệt (truy hồi, trích dẫn, câu trả lời, metric, hành vi); mọi khối tổng hợp giống; cùng `index_manifest_hash`. Độ trễ p50 93,7 ms |
| 5 | Không có `.env` hay API key | Quét mọi file git theo dõi (bản clone mới) và toàn bộ lịch sử `main` (54 commit, gồm merge #38) | **ĐẠT:** không có `.env`, không có khoá thật. Có 5 chuỗi trông giống khoá, đều đã kiểm tra: 2 khoá giả `sk-test-…` do test tự tạo; 3 lần cấu hình Firebase web công khai của luatvietnam.vn nằm sẵn trong HTML trang nguồn (`data/raw/*.html`), không phải khoá của nhóm |
| 6 | Không có dữ liệu thô lớn | Liệt kê file git theo dõi lớn hơn 10 MB | **ĐẠT:** không file nào vượt 10 MB; lớn nhất là `data/index/chunks.jsonl` và `data/corpus/chunks.jsonl`, mỗi file 9,0 MB. `data/raw` (30,3 MB) là văn bản luật gốc, giữ có chủ đích; `*.parquet` đã ignore |
| 7 | README quickstart chạy từ venv mới | Clone mới, venv mới, `pip install`, rồi chạy `stats`, `ask` với câu ví dụ của README, `eval --out` | **ĐẠT:** `stats`: 7 văn bản, 3.281 chunk, MiniLM dense. `ask` trả Điều 139 khoản 1, có cụm "06 tháng". Sau khi chạy, bản clone vẫn sạch (0 file git theo dõi bị đổi) |
| 8 | Cập nhật hạn chế, phân công, link báo cáo/video | README: các mục "Giới hạn và lưu ý", "Phân công", "Báo cáo và demo" | Đã cập nhật trong PR này; link video còn chờ A (#15) |
| 9 | Backup zip và push tag | Xem mục "Tạo tag và backup" | Chưa làm (sau khi ký) |

**Ghi chú:**

- **README cũ không chạy đúng nguyên văn.** Lần kiểm tra gọi thẳng Python của venv, tương đương `$PY` mà README mới định nghĩa. README trước PR này còn ba lỗi:
  - không định nghĩa `$PY`, nên `& $PY …` báo lỗi;
  - dùng `py -3.12` và đường dẫn riêng của một máy khác;
  - `eval` không có `--out`, nên ghi đè báo cáo chính thức.

  PR này sửa cả ba.
- **Xuống dòng trên Windows.** Clone với `core.autocrlf=true` (mặc định của Git for Windows) đổi các file `*.jsonl` sang CRLF. Vì vậy sha256 bộ câu hỏi mà lần eval ghi ra (`68d19c60…`) khác số trong báo cáo (`f2dbc8c6…`), dù mọi số đo giống hệt; đã kiểm tra: đổi LF → CRLF cho đúng `68d19c60…`. Muốn sha khớp, clone bằng `git clone -c core.autocrlf=false …`. Có thể thêm `.gitattributes` sau freeze.

## Việc còn mở, không thuộc PR này

- Link video demo (A, W1-A4, #15).
- `docs/DEMO_SCRIPT.md` còn các mục `NOT_RUN` và "chờ C6" (A, #15). Số liệu C6 đã có trong `data/eval/final_report.md` và `data/eval/slide_table.md`.

## Tạo tag và backup (sau khi cả nhóm ký)

```powershell
git fetch origin
git tag -a v0.1-demo <commit main sau khi gộp PR này> -m "W1 demo freeze (#16)"
git push origin v0.1-demo
git archive --format=zip -o Ai_Project-v0.1-demo.zip v0.1-demo
```

Bản zip cần được lưu ngoài repo, cùng bản sao model cache MiniLM theo `docs/DEMO_SCRIPT.md`.

## Ký tên

| Thành viên | Đã xem và đồng ý freeze | Ngày |
|---|---|---|
| A — Terivn (điều phối) | ☐ | |
| B — theanh-28 | ☐ | |
| C — 23001880-max | ☐ | |

"""Chuẩn bị corpus demo từ các PDF Công báo chính thức.

Tải PDF (thủ công hoặc bằng script tải kèm theo), trích xuất text bằng PyMuPDF
(giữ nguyên dấu tiếng Việt), chuẩn hoá và ghi ``data/raw/documents.jsonl``.

Cách dùng::

    python scripts/prepare_corpus.py            # trích xuất các PDF đã có
    python scripts/prepare_corpus.py --download # tải thêm từ nguồn chính phủ

Nguồn: Cổng thông tin điện tử Chính phủ (datafiles.chinhphu.vn), văn bản
quy phạm pháp luật công khai.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from legal_rag.text.html import html_to_text  # noqa: E402
from legal_rag.text.normalize import clean_legal_text  # noqa: E402

RAW = ROOT / "data" / "raw"
TEXT_DIR = RAW / "text"
OUT = RAW / "documents.jsonl"

SOURCES = [
    {
        "doc_id": "luat-dat-dai-2024",
        "title": "Luật Đất đai 2024",
        "doc_number": "31/2024/QH15",
        "doc_type": "Luật",
        "issuer": "Quốc hội",
        "issue_date": "2024-01-18",
        "effective_date": "2024-08-01",
        "url": "https://datafiles.chinhphu.vn/cpp/files/vbpq/2024/9/31-2024-qh15_1.pdf",
        "files": [
            "luat-dat-dai-2024.pdf",
            "luat-dat-dai-2024-p2.pdf",
            "luat-dat-dai-2024-p3.pdf",
        ],
    },
    {
        "doc_id": "bo-luat-lao-dong-2019",
        "title": "Bộ luật Lao động 2019",
        "doc_number": "45/2019/QH14",
        "doc_type": "Bộ luật",
        "issuer": "Quốc hội",
        "issue_date": "2019-11-20",
        "effective_date": "2021-01-01",
        "url": "https://luatvietnam.vn/lao-dong/bo-luat-lao-dong-2019-so-45-2019-qh14-179015-d1.html",
        "html_file": "bo-luat-lao-dong-2019.html",
    },
    {
        "doc_id": "luat-nha-o-2023",
        "title": "Luật Nhà ở 2023",
        "doc_number": "27/2023/QH15",
        "doc_type": "Luật",
        "issuer": "Quốc hội",
        "issue_date": "2023-11-27",
        "effective_date": "2024-08-01",
        "url": "https://datafiles.chinhphu.vn/cpp/files/vbpq/2024/01/luat27.pdf",
        "files": ["luat-nha-o-2023-p1.pdf", "luat-nha-o-2023-p2.pdf"],
    },
    {
        "doc_id": "luat-can-cuoc-2023",
        "title": "Luật Căn cước 2023",
        "doc_number": "26/2023/QH15",
        "doc_type": "Luật",
        "issuer": "Quốc hội",
        "issue_date": "2023-11-27",
        "effective_date": "2024-07-01",
        "url": "https://datafiles.chinhphu.vn/cpp/files/vbpq/2024/01/luat26.pdf",
        "files": ["luat-can-cuoc-2023.pdf"],
    },
    {
        "doc_id": "luat-bao-hiem-xa-hoi-2024",
        "title": "Luật Bảo hiểm xã hội 2024",
        "doc_number": "41/2024/QH15",
        "doc_type": "Luật",
        "issuer": "Quốc hội",
        "issue_date": "2024-06-29",
        "effective_date": "2025-07-01",
        "url": "https://datafiles.chinhphu.vn/cpp/files/vbpq/2024/9/41-2024-qh15.pdf",
        "files": ["luat-bao-hiem-xa-hoi-2024.pdf"],
    },
    {
        "doc_id": "luat-hon-nhan-va-gia-dinh-2014",
        "title": "Luật Hôn nhân và gia đình 2014",
        "doc_number": "52/2014/QH13",
        "doc_type": "Luật",
        "issuer": "Quốc hội",
        "issue_date": "2014-06-19",
        "effective_date": "2015-01-01",
        "url": "https://luatvietnam.vn/hon-nhan-gia-dinh/luat-hon-nhan-va-gia-dinh-2014-so-52-2014-qh13-87930-d1.html",
        "html_file": "luat-hon-nhan-va-gia-dinh-2014.html",
    },
    {
        "doc_id": "luat-doanh-nghiep-2020",
        "title": "Luật Doanh nghiệp 2020",
        "doc_number": "59/2020/QH14",
        "doc_type": "Luật",
        "issuer": "Quốc hội",
        "issue_date": "2020-06-17",
        "effective_date": "2021-01-01",
        "url": "https://luatvietnam.vn/doanh-nghiep/luat-doanh-nghiep-2020-so-59-2020-qh14-186272-d1.html",
        "html_file": "luat-doanh-nghiep-2020.html",
    },
]


def extract_pdf(path: Path) -> str:
    try:
        import pymupdf  # type: ignore

        doc = pymupdf.open(path)
        text = "\n".join(page.get_text() for page in doc)
        doc.close()
        return text
    except ImportError:
        from pypdf import PdfReader

        return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)


def _cut_main_div(page: str, div_id: str = "noidung") -> str:
    """Lấy nội dung trong <div id="noidung"> của luatvietnam.vn."""
    m = re.search(rf'<div[^>]*id="{div_id}"[^>]*>', page, re.IGNORECASE)
    if not m:
        return page
    start = m.end()
    depth = 1
    for tag in re.finditer(r"<(/?)div\b[^>]*>", page[start:], re.IGNORECASE):
        depth += -1 if tag.group(1) else 1
        if depth == 0:
            return page[start : start + tag.start()]
    return page[start:]


def extract_html(path: Path) -> str:
    page = path.read_text(encoding="utf-8", errors="replace")
    return html_to_text(_cut_main_div(page))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Tải PDF còn thiếu")
    parser.add_argument("--only", nargs="*", help="Chỉ xử lý các doc_id này")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    if args.download:
        import urllib.request

        for src in SOURCES:
            for fname in src.get("files", []):
                dest = RAW / fname
                if dest.exists():
                    continue
                print(f"Tải {fname} …")
                urllib.request.urlretrieve(src["url"], dest)

    records = []
    for src in SOURCES:
        if args.only and src["doc_id"] not in args.only:
            continue
        if src.get("html_file"):
            path = RAW / src["html_file"]
            if not path.exists():
                print(f"Bỏ qua {src['doc_id']} (thiếu {path.name})")
                continue
            raw_text = extract_html(path)
            repeated = False
        else:
            chunks: list[str] = []
            missing = []
            for fname in src.get("files", []):
                path = RAW / fname
                if not path.exists():
                    missing.append(fname)
                    continue
                chunks.append(extract_pdf(path))
            if missing:
                print(f"Bỏ qua {src['doc_id']} (thiếu {', '.join(missing)})")
                continue
            raw_text = "\n".join(chunks)
            repeated = True

        text = clean_legal_text(raw_text, repeated_edges=repeated)
        (TEXT_DIR / f"{src['doc_id']}.txt").write_text(text, encoding="utf-8")
        rec = {
            "doc_id": src["doc_id"],
            "title": src["title"],
            "doc_number": src["doc_number"],
            "doc_type": src["doc_type"],
            "issuer": src["issuer"],
            "issue_date": src["issue_date"],
            "effective_date": src["effective_date"],
            "source_url": src["url"],
            "text": text,
            "preprocessed": True,
            "metadata": {"files": src.get("files") or [src.get("html_file", "")], "chars": len(text)},
        }
        records.append(rec)
        print(f"{src['doc_id']}: {len(text):,} ký tự")

    Path(args.out).write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    print(f"Đã ghi {len(records)} văn bản → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

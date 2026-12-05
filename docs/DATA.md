# Data provenance and usage status — 2026-12-04

`data/raw/documents.jsonl` chứa 7 văn bản đã chuẩn hóa; parser hiện có nhận diện **1.216 Điều**. `data/corpus/` và `data/index/` là baseline đang phục vụ. URL dưới đây lấy từ metadata của chính corpus; số hiệu/tên được đối chiếu với bản ghi nguồn. Việc một URL tải được **không tự cấp quyền tái phân phối dữ liệu**.

| Văn bản | Số hiệu | Điều | URL nguồn ghi trong corpus | Trạng thái quyền sử dụng nguồn |
|---|---|---:|---|---|
| Luật Đất đai 2024 | 31/2024/QH15 | 260 | [Cổng TTĐT Chính phủ](https://datafiles.chinhphu.vn/cpp/files/vbpq/2024/9/31-2024-qh15_1.pdf) | Công khai; giấy phép tái phân phối cho artifact đã chuẩn hóa **chưa xác minh** |
| Bộ luật Lao động 2019 | 45/2019/QH14 | 220 | [LuatVietnam](https://luatvietnam.vn/lao-dong/bo-luat-lao-dong-2019-so-45-2019-qh14-179015-d1.html) | Chính sách LuatVietnam hạn chế đăng lại nội dung; chưa có bằng chứng chấp thuận bằng văn bản |
| Luật Nhà ở 2023 | 27/2023/QH15 | 198 | [Cổng TTĐT Chính phủ](https://datafiles.chinhphu.vn/cpp/files/vbpq/2024/01/luat27.pdf) | Công khai; giấy phép tái phân phối cho artifact đã chuẩn hóa **chưa xác minh** |
| Luật Căn cước 2023 | 26/2023/QH15 | 46 | [Cổng TTĐT Chính phủ](https://datafiles.chinhphu.vn/cpp/files/vbpq/2024/01/luat26.pdf) | Công khai; giấy phép tái phân phối cho artifact đã chuẩn hóa **chưa xác minh** |
| Luật Bảo hiểm xã hội 2024 | 41/2024/QH15 | 141 | [Cổng TTĐT Chính phủ](https://datafiles.chinhphu.vn/cpp/files/vbpq/2024/9/41-2024-qh15.pdf) | Công khai; giấy phép tái phân phối cho artifact đã chuẩn hóa **chưa xác minh** |
| Luật Hôn nhân và gia đình 2014 | 52/2014/QH13 | 133 | [LuatVietnam](https://luatvietnam.vn/hon-nhan-gia-dinh/luat-hon-nhan-va-gia-dinh-2014-so-52-2014-qh13-87930-d1.html) | Chính sách LuatVietnam hạn chế đăng lại nội dung; chưa có bằng chứng chấp thuận bằng văn bản |
| Luật Doanh nghiệp 2020 | 59/2020/QH14 | 218 | [LuatVietnam](https://luatvietnam.vn/doanh-nghiep/luat-doanh-nghiep-2020-so-59-2020-qh14-186272-d1.html) | Chính sách LuatVietnam hạn chế đăng lại nội dung; chưa có bằng chứng chấp thuận bằng văn bản |

Nguồn xác minh điều khoản: [Quy ước sử dụng LuatVietnam](https://luatvietnam.vn/chinh-sach/quy-uoc-chung-su-dung-website-luat-viet-nam-519-12078-article.html) nêu việc đăng lại nội dung lấy từ site trên phương tiện truyền thông hoặc website khác cần đồng ý bằng văn bản và ghi nguồn. Đây là điều khoản của website nguồn; chưa có hồ sơ giấy phép riêng cho corpus này. Đối với PDF từ Cổng TTĐT Chính phủ, kiểm tra hiện tại xác nhận địa chỉ provenance nhưng chưa tìm thấy giấy phép cụ thể cho việc phát hành lại bản đã xử lý. Trạng thái pháp lý của **nội dung văn bản pháp luật** và quyền đối với **bản trình bày/cơ sở dữ liệu nguồn** cần được đánh giá riêng trước khi phân phối rộng rãi. Tài liệu này ghi nhận bằng chứng, không kết luận quyền sử dụng.

## Giới hạn corpus

- Chỉ có 7 luật; không bao phủ nghị định, thông tư, văn bản địa phương hoặc các sửa đổi/hợp nhất phát sinh sau snapshot. Không nên coi câu trả lời là tư vấn pháp lý cập nhật.
- `data/raw/documents.jsonl` là bản đã chuẩn hóa; ranh giới Điều và số chunk phụ thuộc parser/chunker. Baseline lưu 3.281 retrieval chunks và 697 full parents; candidate B2 có 6.981 chunks và 1.216 full parents. Xem [BASELINE.md](BASELINE.md) để phân biệt snapshot.
- `data/raw/parquet/` gồm ba file local **không dùng** để tạo baseline này, không đưa vào GitHub. License/provenance của chúng: **UNVERIFIED — NOT USED**.

Phương án không sử dụng dữ liệu ngoài YuITC đã được chấp nhận tại PR #31. Xem [báo cáo kiểm tra license W1-B5](experiments/W1-B5-EXTERNAL-DATASET-LICENSE.md). Các parquet khác phải được xác minh nguồn và quyền sử dụng trước mọi đề xuất sử dụng.

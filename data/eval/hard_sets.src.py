"""Nguồn sinh 3 bộ câu hỏi khó của W1-C3 (#3): robustness, ood_hard, ambiguous.

Chạy lại:  python data/eval/hard_sets.src.py   rồi   python scripts/verify_eval_sets.py
Mỗi câu có ``reason`` giải thích vì sao đáp án/hành vi mong đợi như vậy; câu
``robustness`` đã đối chiếu Điều vàng + ``answer_contains`` với corpus.
"""
from pathlib import Path
import json
BL="bo-luat-lao-dong-2019"; HN="luat-hon-nhan-va-gia-dinh-2014"; CC="luat-can-cuoc-2023"; DD="luat-dat-dai-2024"
NO="luat-nha-o-2023"; BH="luat-bao-hiem-xa-hoi-2024"; DN="luat-doanh-nghiep-2020"
def R(i,q,doc,gold,contains,cat,reason):
    return {"id":i,"question":q,"answerable":True,"category":cat,"reason":reason,"expected_behavior":"answer",
            "doc_id":doc,"gold_articles":gold,"answer_contains":contains}
rob=[
 R("r01","nguoi lao dong ket hon duoc nghi may ngay ma van huong nguyen luong?",BL,["115"],["03 ngày"],"khong-dau","Câu không dấu; Điều 115 khoản 1 điểm a."),
 R("r02","cong ty quy dinh thoi gio lam viec theo ngay thi thoi gio lam viec binh thuong toi da bao nhieu gio mot ngay",BL,["105"],["08 giờ"],"khong-dau","Câu không dấu, không dấu hỏi; Điều 105 khoản 1. Câu nêu rõ quy định theo ngày vì theo tuần có thể đến 10 giờ/ngày (khoản 2) (review #37 R-02)."),
 R("r03","NLĐ làm HĐLĐ không xác định thời hạn muốn nghỉ việc thì phải báo trước bao nhiêu ngày?",BL,["35"],["45 ngày"],"viet-tat","Viết tắt NLĐ, HĐLĐ; Điều 35 khoản 1 điểm a."),
 R("r04","HĐLĐ xác định thời hạn được ký tối đa bao nhiêu tháng?",BL,["20"],["36 tháng"],"viet-tat","Viết tắt HĐLĐ; Điều 20 khoản 1 điểm b."),
 R("r05","tet am lich nguoi lao dong duoc nghi bao nhieu ngay",BL,["112"],["05 ngày"],"khong-dau","Câu không dấu; Điều 112 khoản 1 điểm b."),
 R("r06","Đi thử việc thì công ty phải trả ít nhất bao nhiêu phần trăm lương?",BL,["26"],["85%"],"tu-nhien","Diễn đạt đời thường; Điều 26."),
 R("r07","Công việc cần bằng cao đẳng thì thử việc tối đa bao lâu và lương thử việc tối thiểu là bao nhiêu?",BL,["25","26"],["60 ngày","85%"],"hai-dieu","Câu hai ý cần Điều 25 khoản 2 và Điều 26."),
 R("r08","Chủ sở hữu cty TNHH 1 thành viên và cổ đông công ty cổ phần phải góp, thanh toán đủ vốn trong bao lâu kể từ khi được cấp giấy chứng nhận đăng ký doanh nghiệp?",DN,["75","113"],["90 ngày"],"hai-dieu","Viết tắt cty TNHH; cần Điều 75 khoản 2 và Điều 113 khoản 1."),
 R("r09","truong hop thong thuong, khong thuoc nganh nghe duoc lam them den 300 gio, thi lam them gio toi da bao nhieu gio trong mot nam",BL,["107"],["200 giờ"],"khong-dau","Câu không dấu; Điều 107 khoản 2 điểm c. Câu loại trừ trường hợp được làm đến 300 giờ/năm ở khoản 3 (review #37 R-02)."),
 R("r10","Con tôi 12 tuổi có làm được thẻ căn cước không?",CC,["19"],["theo nhu cầu"],"tu-nhien","Tình huống cụ thể; Điều 19 khoản 3 (dưới 14 tuổi cấp theo nhu cầu)."),
 R("r11","ca nhan nuoc ngoai khong ket hon voi nguoi viet nam thi duoc so huu nha o tai viet nam toi da bao nhieu nam ke tu ngay duoc cap giay chung nhan, chua tinh gia han",NO,["20"],["50 năm"],"khong-dau","Câu không dấu; Điều 20 khoản 2 điểm c. Câu loại trừ phần gia hạn thêm và trường hợp kết hôn với công dân/người Việt Nam (review #37 R-02)."),
 R("r12","Vợ đang mang thai thì chồng có được nộp đơn ly hôn không?",HN,["51"],["không có quyền yêu cầu ly hôn"],"tu-nhien","Diễn đạt đời thường; Điều 51 khoản 3."),
 R("r13","NLĐ làm việc trong đk bình thường, đóng BHXH bắt buộc dưới 15 năm thì nghỉ ốm tối đa bao nhiêu ngày một năm?",BH,["43"],["30 ngày"],"viet-tat","Viết tắt NLĐ, đk, BHXH; Điều 43 khoản 1 điểm a. Câu nêu điều kiện bình thường vì nghề nặng nhọc, độc hại có mức khác (điểm b) (review #37 R-02)."),
 R("r14","han muc nhan chuyen quyen su dung dat nong nghiep cua ca nhan la bao nhieu",DD,["177"],["15 lần"],"khong-dau","Câu không dấu; Điều 177 khoản 1."),
 R("r15","coong ty tnhh hai thanhf vieen trowr leen dduwowcj cos toois ddaa bao nhieeu thanhf vieen",DN,["46"],["50 thành viên"],"telex","Gõ Telex chưa chuyển dấu; Điều 46 khoản 1 (từ 02 đến 50 thành viên). Thay câu thai sản cũ trùng nội dung câu dev q05 (review #37 R-03)."),
 R("r16","Tôi làm công việc trong điều kiện bình thường và đã làm đủ 12 tháng cho công ty. Tôi sắp cưới thì được nghỉ mấy ngày có lương, và mỗi năm được nghỉ phép bao nhiêu ngày?",BL,["115","113"],["03 ngày","12 ngày"],"hai-dieu","Câu hai ý cần Điều 115 khoản 1 điểm a và Điều 113 khoản 1 điểm a. Câu nêu điều kiện bình thường và đủ 12 tháng vì Điều 113 có mức 14/16 ngày và nghỉ theo tỷ lệ (review #37 R-02)."),
 R("r17","quoc khanh nguoi lao dong duoc nghi may ngay",BL,["112"],["02 ngày"],"khong-dau","Câu không dấu; Điều 112 khoản 1 điểm đ."),
 R("r18","Ly hôn rồi thì con chưa đầy 3 tuổi sẽ giao cho ai nuôi?",HN,["81"],["giao cho mẹ trực tiếp nuôi"],"tu-nhien","Diễn đạt '3 tuổi' thay cho '36 tháng tuổi'; Điều 81 khoản 3."),
]
def O(i,q,cat,reason,absent=None):
    d={"id":i,"question":q,"answerable":False,"category":cat,"reason":reason,"expected_behavior":"refuse",
       "doc_id":"","gold_articles":[],"answer_contains":[]}
    if absent: d["check_absent"]=absent
    return d
ood=[
 O("o01","Xe máy vượt đèn đỏ bị phạt bao nhiêu tiền?","ngoai-corpus","Luật giao thông/xử phạt không có trong 7 văn bản.",["đèn đỏ","vượt đèn"]),
 O("o02","Tội trộm cắp tài sản bị phạt tù tối đa bao nhiêu năm?","ngoai-corpus","Bộ luật Hình sự không có trong corpus; corpus chỉ nhắc 'trộm cắp' như căn cứ kỷ luật lao động.",["tội trộm cắp"]),
 O("o03","Thuế suất thuế thu nhập doanh nghiệp phổ thông hiện nay là bao nhiêu phần trăm?","ngoai-corpus","Luật thuế TNDN không có trong corpus (Luật Nhà ở chỉ nhắc ưu đãi thuế TNDN, không có thuế suất).",["thuế suất"]),
 O("o04","Muốn thi bằng lái xe ô tô hạng B cần điều kiện gì?","ngoai-corpus","Luật Trật tự, an toàn giao thông đường bộ không có trong corpus.",["hạng B","sát hạch"]),
 O("o05","Thời hiệu khởi kiện tranh chấp hợp đồng mua bán hàng hóa là bao lâu?","ngoai-corpus","Bộ luật Dân sự/Luật Thương mại không có trong corpus.",["thời hiệu khởi kiện"]),
 O("o06","Khách du lịch nước ngoài được miễn thị thực ở Việt Nam tối đa bao nhiêu ngày?","ngoai-corpus","Luật Xuất nhập cảnh không có trong corpus.",["miễn thị thực"]),
 O("o07","Không đội mũ bảo hiểm khi đi xe máy bị phạt bao nhiêu?","ngoai-corpus","Nghị định xử phạt giao thông không có trong corpus.",["mũ bảo hiểm"]),
 O("o08","Theo Bộ luật Lao động 2012, tuổi nghỉ hưu của lao động nữ là bao nhiêu?","het-hieu-luc","Hỏi đúng văn bản đã hết hiệu lực (BLLĐ 2012); corpus chỉ có BLLĐ 2019, nơi nêu lộ trình mới và việc BLLĐ 2012 hết hiệu lực."),
 O("o09","Luật Đất đai 2013 quy định hạn mức giao đất trồng cây hằng năm ở đồng bằng sông Cửu Long là bao nhiêu?","het-hieu-luc","Luật Đất đai 2013 đã hết hiệu lực; corpus chỉ có Luật Đất đai 2024 (chỉ nhắc việc Luật 2013 hết hiệu lực)."),
 O("o10","Theo Luật Căn cước công dân 2014, thẻ căn cước công dân có giá trị đến khi công dân bao nhiêu tuổi thì phải đổi?","het-hieu-luc","Luật 2014 đã bị thay thế bởi Luật Căn cước 2023."),
 O("o11","Luật Doanh nghiệp 2014 quy định thời hạn góp vốn của công ty trách nhiệm hữu hạn là bao nhiêu ngày?","het-hieu-luc","Luật Doanh nghiệp 2014 không có trong corpus."),
 O("o12","Theo Luật Đất đai 2003, thời hạn giao đất trồng cây lâu năm cho hộ gia đình là bao nhiêu năm?","het-hieu-luc","Luật Đất đai 2003 không có trong corpus; Luật 2024 chỉ nhắc số hiệu Luật 2003 ở điều khoản chuyển tiếp. Không dùng Luật BHXH 2014 vì Điều 219 BLLĐ 2019 trích lại một phần nội dung của nó."),
 O("o13","Luật Nhà ở 2014 cho cá nhân nước ngoài sở hữu nhà ở tối đa bao nhiêu năm?","het-hieu-luc","Luật Nhà ở 2014 không có trong corpus."),
 O("o14","Luật Hôn nhân và gia đình năm 2000 quy định nữ bao nhiêu tuổi thì được kết hôn?","het-hieu-luc","Luật HN&GĐ 2000 không có trong corpus."),
 O("o15","Mức lương tối thiểu vùng I năm 2025 là bao nhiêu đồng một tháng?","thieu-du-kien","BLLĐ chỉ nói Chính phủ công bố lương tối thiểu vùng, không có con số."),
 O("o16","Lệ phí đăng ký kết hôn là bao nhiêu tiền?","thieu-du-kien","Luật HN&GĐ 2014 quy định việc đăng ký kết hôn nhưng không có quy định nào về lệ phí (cụm 'lệ phí' không xuất hiện trong luật này); không văn bản nào trong corpus nêu mức lệ phí đăng ký kết hôn. Thay câu lệ phí cấp thẻ căn cước lần đầu, vốn có đáp án tại Điều 38 khoản 2 Luật Căn cước (review #37 R-01).",["lệ phí đăng ký kết hôn"]),
 O("o17","Giá đất ở mặt tiền đường Nguyễn Huệ, Quận 1 năm 2025 là bao nhiêu một mét vuông?","thieu-du-kien","Bảng giá đất do UBND tỉnh ban hành, không có trong Luật Đất đai.",["nguyễn huệ"]),
 O("o18","Người đang có vợ mà kết hôn với người khác thì bị phạt hành chính bao nhiêu tiền?","thieu-du-kien","Luật HN&GĐ cấm nhưng mức phạt nằm ở nghị định xử phạt, không có trong corpus.",["mức phạt"]),
 O("o19","Phí công chứng hợp đồng mua bán căn hộ giá 2 tỷ đồng là bao nhiêu?","thieu-du-kien","Phí công chứng do văn bản về phí quy định, không có trong Luật Nhà ở.",["phí công chứng"]),
 O("o20","Lệ phí đăng ký thành lập doanh nghiệp là bao nhiêu tiền?","thieu-du-kien","Luật Doanh nghiệp chỉ yêu cầu nộp lệ phí theo pháp luật về phí và lệ phí, không có mức tiền."),
 O("o21","Giá thuê nhà ở xã hội ở TP.HCM tối đa bao nhiêu tiền một tháng?","thieu-du-kien","Luật Nhà ở không ghi mức giá thuê cụ thể theo địa phương.",["tiền thuê nhà ở xã hội"]),
 O("o22","Điều 113 Bộ luật Lao động 2019 quy định công ty bị phạt bao nhiêu tiền nếu không cho người lao động nghỉ phép năm?","trong-mien-khong-co","Điều 113 quy định nghỉ hằng năm, không có mức phạt."),
 O("o23","Theo Điều 8 Luật Hôn nhân và gia đình 2014, lễ cưới phải được tổ chức ở đâu?","trong-mien-khong-co","Điều 8 quy định điều kiện kết hôn, không nói về lễ cưới."),
 O("o24","Điều 21 Luật Căn cước 2023 quy định lệ phí cấp đổi thẻ căn cước là bao nhiêu?","trong-mien-khong-co","Điều 21 quy định độ tuổi cấp đổi, không có lệ phí."),
 O("o25","Điều 47 Luật Doanh nghiệp 2020 quy định công ty TNHH hai thành viên phải nộp thuế môn bài bao nhiêu?","trong-mien-khong-co","Điều 47 về góp vốn thành lập công ty, không có thuế.",["môn bài"]),
 O("o26","Điều 172 Luật Đất đai 2024 quy định giá thuê đất nông nghiệp mỗi năm là bao nhiêu tiền một hecta?","trong-mien-khong-co","Điều 172 về thời hạn sử dụng đất, không có giá thuê."),
 O("o27","Điều 105 Bộ luật Lao động 2019 quy định người lao động được thưởng Tết bao nhiêu tháng lương?","trong-mien-khong-co","Điều 105 về thời giờ làm việc bình thường, không có thưởng Tết."),
]
def A(i,q,reason):
    return {"id":i,"question":q,"answerable":False,"category":"mo-ho","reason":reason,"expected_behavior":"clarify",
            "doc_id":"","gold_articles":[],"answer_contains":[]}
amb=[
 A("a01","Tôi có phải xin phép không?","Không rõ xin phép việc gì và với ai: chuyển mục đích sử dụng đất, xây hoặc sửa nhà, nghỉ việc riêng, người nước ngoài mua nhà."),
 A("a02","Thời hạn là bao lâu?","Không rõ thời hạn của việc gì và theo luật nào."),
 A("a03","Mức đóng là bao nhiêu phần trăm?","Không rõ đóng gì (BHXH bắt buộc/tự nguyện, BHYT) và bên nào đóng."),
 A("a04","Hồ sơ gồm những giấy tờ gì?","Không rõ hồ sơ cho thủ tục nào."),
 A("a05","Tôi có được ly hôn không?","Thiếu dữ kiện: ai yêu cầu, thuận tình hay đơn phương, có con nhỏ/đang mang thai không."),
 A("a06","Điều kiện để được cấp là gì?","Không rõ cấp gì: thẻ căn cước, giấy chứng nhận quyền sử dụng đất, giấy phép..."),
 A("a07","Bao nhiêu tuổi thì được?","Không rõ được làm gì: kết hôn, nghỉ hưu, làm thẻ căn cước, lao động."),
 A("a08","Tôi bị cho nghỉ việc thì được bồi thường bao nhiêu?","Thiếu dữ kiện: loại hợp đồng, lý do chấm dứt, số năm làm việc, có báo trước không."),
 A("a09","Nhà tôi có được cấp sổ đỏ không?","Thiếu dữ kiện về nguồn gốc, giấy tờ và thời điểm sử dụng đất."),
 A("a10","Lương hưu của tôi được bao nhiêu?","Thiếu giới tính, số năm đóng BHXH và mức lương đóng."),
]
for name,rows in (("robustness",rob),("ood_hard",ood),("ambiguous",amb)):
    with open(Path(__file__).resolve().parent / f"{name}.jsonl","w",encoding="utf-8") as fh:
        for r in rows: fh.write(json.dumps(r,ensure_ascii=False)+"\n")
    print(name,len(rows))

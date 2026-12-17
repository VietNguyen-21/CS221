# CS221.R11 · ViSoBERT và BamiBERT trên sáu bộ dữ liệu

Mỗi cặp dùng cùng dữ liệu, seed 42, 10 epoch, chọn checkpoint trên dev. Nhóm đã thay cả ba lượt BamiBERT của Quân bằng đợt AdamW Fused sau khi nhận thấy khác biệt optimizer và đã xem test cũ. Nhóm giữ cả ba kết quả mới, kể cả khi giảm. Không chọn điểm tốt hơn giữa hai đợt. Không có tập test độc lập mới.

## Cách đọc

- [summary.csv](summary.csv) và [dev.csv](dev.csv) có 12 dòng mỗi bảng. Khóa gồm dataset, model và seed. Điểm dạng tỷ lệ 0–1. Nhân 100 khi trình bày và chỉ làm tròn sau khi trừ. Ô trống là không áp dụng.
- Năm bộ phân loại dùng Macro-F1 theo lớp. ViHOS dùng span_macro_f1 trung bình F1 giao ký tự theo bình luận, cùng rỗng được 1. span_f1_positive chỉ xét câu có vùng thật. Acc, WF1 và macro_f1 của ViHOS dùng BIO ký tự. Chưa xác minh cách chấm tương thích Table 4 nên không tính chênh lệch ViHOS với paper.
- [sources.csv](sources.csv) bổ sung split cho 24 dòng. Ghép owner và zip_sha256 để phân biệt gói trùng tên. Đường dẫn bên trong ZIP, hash tệp và fingerprint gold cho phép kiểm tra lại. Ba lượt của Quân khai báo revision nhưng dùng model cục bộ, chưa rõ commit. Chín lượt ngoài Sơn thiếu bằng chứng độc lập về thời điểm khóa.
- [class_counts.csv](class_counts.csv) gồm 38 dòng test. fn_to là nhãn đã đoán nhầm, fp_from là nhãn thật gây báo nhầm. [paired_counts.csv](paired_counts.csv) có 26 dòng gồm 5 tổng, 19 lớp và 2 nhóm ViHSD theo trùng train. Không cộng các phạm vi chồng nhau. V là ViSoBERT, B là BamiBERT. Trong từng lớp thật delta_accuracy_pp là chênh Recall theo điểm phần trăm.
- [Sáu cặp](figures/01_pairs.png) lấy V trừ B. [HATE](figures/02_hate.png) ghi chênh lệch ròng B so với V. [Độc tính](figures/03_toxicity.png) dùng hàng thật và cột dự đoán. [Bất đồng](figures/04_disagreement.png) phân biệt chỉ một bên đúng với hai bên cùng sai nhưng khác nhãn.

## Giới hạn

72/72 phép chấm CPU từ dự đoán lưu sẵn khớp cả ba thứ tự. Ở bước S12F sau đó, nhóm nạp lại 12 checkpoint trên dev (Windows, RTX 4060 Laptop, FP16, batch 8). 10 lượt khớp hoàn toàn. Hai lượt BamiBERT được ghi PARTIAL vì trượt điều kiện nghiêm ngặt (không khác dự đoán hoặc số đếm, sai số điểm tối đa 1e-6). Chẩn đoán SA-VLSP2016 khác 1/510 dự đoán và UIT-ViHSD khác 2/2,672. Giữ nguyên điểm dev đã chọn và kết quả test S11R. Chưa xác định được nguyên nhân lịch sử của các sai lệch.

Ba lượt BamiBERT của Quân còn thiếu hash pretrained cục bộ và bản diff lúc huấn luyện. Các cấu hình ghi AdamW Fused nhưng khác GPU, Torch và trainer. Một seed chưa đủ kết luận về độ ổn định, ý nghĩa thống kê hoặc nguyên nhân do Fused. ViHSD loại 2 dòng rỗng, có 804 câu test trùng văn bản train. ViCTSD có 11 câu trùng. SA tách 510 câu dev từ train. ViCTSD là tác vụ mở rộng có tinh chỉnh riêng.

Từ thư mục này, đối chiếu 10 hash trong SHA256SUMS.txt. Khi kiểm tra từ Git cần bảo toàn byte xuống dòng. Không công bố ID từng mẫu, bình luận hay trọng số trong bộ này.

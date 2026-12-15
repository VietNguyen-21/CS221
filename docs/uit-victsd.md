# UIT-ViCTSD · Phân loại bình luận độc hại

Nguồn [tarudesu/ViCTSD](https://huggingface.co/datasets/tarudesu/ViCTSD/tree/65a073f2c48401410b264213229a6c52417f367a). Đây là bộ đối chứng bổ sung của nhóm. Dùng cùng manifest cho ViSoBERT và BamiBERT.

| Tập | Tệp nguồn | NON_TOXIC (0) | TOXIC (1) | Tổng |
|---|---|---:|---:|---:|
| Train | ViCTSD_train.csv | 6241 | 759 | 7000 |
| Dev | ViCTSD_valid.csv | 1768 | 232 | 2000 |
| Test | ViCTSD_test.csv | 890 | 110 | 1000 |
| Tổng | | 8899 | 1101 | 10000 |

Bộ xử lý lấy Comment làm text và Toxicity làm label. Giữ nguyên thứ tự, không chia lại và không loại dòng. Mỗi dòng JSONL có sample_id, text và label dạng chuỗi. Ví dụ ID đầu tiên là uit-victsd_train_000000. Dùng label2id trong manifest khi mã hóa.

## Tạo lại từ thư mục gốc repo

Cài các thư viện trong requirements.txt. Chạy hai lệnh sau từ thư mục chứa src. Lệnh đầu tự tải CSV nếu thiếu. Nếu đã có CSV, có thể thêm --no-download. Tùy chọn --output-manifest lưu tóm tắt riêng để giữ nguyên all_datasets.json của nhóm.

~~~bash
python -m src.data.build_datasets --datasets uit-victsd --output-manifest data/processed/uit-victsd/summary.json
python -c "import runpy; runpy.run_path('tests/test_uit_victsd.py', run_name='__main__')"
~~~

Dữ liệu train.jsonl, dev.jsonl và test.jsonl nằm trong data/processed/uit-victsd/. Giữ raw và processed ở máy cá nhân. Gói bàn giao chỉ chứa cấu hình, manifest, tài liệu và kiểm thử. Chỉ định rõ --datasets uit-victsd vì danh sách mặc định của nhóm vẫn gồm 5 bộ gốc.

## Lưu ý khi đánh giá

Có 16 nội dung trùng train/dev, 8 train/test và 4 dev/test sau chuẩn hóa nhẹ. Một nội dung có nhãn khác nhau giữa uit-victsd_train_001426 và uit-victsd_dev_001469. Các số đếm theo cặp là số văn bản duy nhất. Xem duplicate_report.json trong thư mục processed để rà soát. Giữ nguyên split để so sánh, ghi nhận nguy cơ điểm bị ảnh hưởng bởi trùng lặp.

Lớp TOXIC chiếm 11,01%. Dùng seed 42, chọn checkpoint trên dev, sau đó báo cáo Macro-F1, F1 và recall của lớp TOXIC trên test.

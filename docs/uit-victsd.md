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

Dùng môi trường [README mục 7.1–7.2](../README.md#gpu) trên nhánh `main`. Lệnh mặc định dựng sáu bộ. Nếu đã dựng đủ sáu bộ, bỏ qua lệnh đầu và chỉ chạy lệnh kiểm tra.

Để dựng riêng UIT-ViCTSD trong bản sao mới, dùng các lệnh sau trên Windows PowerShell hoặc Linux Bash. Thêm `--no-download` vào lệnh đầu nếu đã có đủ ba CSV trong `data/raw/uit-victsd/`.

```text
python -m src.data.build_datasets --datasets uit-victsd
python -m pytest -q tests/test_uit_victsd.py
```

Kiểm tra `Processed 1/1 ready datasets` nếu chỉ dựng UIT-ViCTSD. Lệnh thứ hai cần trả về `1 passed`. Nếu thấy `skipped`, kiểm tra lại sự hiện diện của dữ liệu cục bộ.

- Ba tệp `train.jsonl`, `dev.jsonl`, `test.jsonl` nằm trong `data/processed/uit-victsd/`.
- Trong `data/processed/_manifests/`, tệp `uit-victsd.json` mô tả riêng bộ này. Tệp tổng hợp là `subset.json` khi dùng `--datasets` và `all_six.json` khi dựng đủ sáu bộ với đường dẫn mặc định.
- Giữ dữ liệu thô và dữ liệu đã xử lý trên máy. Đối chiếu với [manifest tham chiếu](../data/manifests/uit-victsd.json) trước khi chạy `python -m scripts.run_benchmark --dataset uit-victsd --model visobert --dry-run`. Nếu đã dựng dữ liệu, bỏ qua lệnh dựng ở [hướng dẫn chạy riêng](../README.md#subset).

## Lưu ý khi đánh giá

Có 16 nội dung trùng train/dev, 8 train/test và 4 dev/test sau chuẩn hóa nhẹ. Một nội dung có nhãn khác nhau giữa uit-victsd_train_001426 và uit-victsd_dev_001469. Các số đếm theo cặp là số văn bản duy nhất. Xem duplicate_report.json trong thư mục processed để rà soát. Giữ nguyên split để so sánh, ghi nhận nguy cơ điểm bị ảnh hưởng bởi trùng lặp.

Lớp TOXIC chiếm 11,01%. Dùng seed 42, chọn checkpoint trên dev, sau đó báo cáo Macro-F1, F1 và recall của lớp TOXIC trên test.

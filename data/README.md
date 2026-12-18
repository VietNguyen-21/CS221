# Dữ liệu

Thư mục `raw/` và `processed/` chỉ lưu cục bộ (đã chặn bởi `.gitignore`). Các tệp trong `configs/datasets/`, `data/manifests/` và `data/examples/` được đưa lên Git để cả nhóm dùng chung cùng phiên bản, cùng `sample_id` và cùng fingerprint SHA-256.

> Nhóm đánh giá **6 bộ dữ liệu**. Bảng dưới liệt kê 5 bộ gốc của ViSoBERT (EMNLP 2023, Bảng 2). Bộ thứ sáu là [UIT-ViCTSD](../docs/uit-victsd.md), dùng riêng nhãn độc tính của 10.000 bình luận (7.000 train, 2.000 dev, 1.000 test).

## Tổng quan 5 bộ dữ liệu gốc (5/5 sẵn sàng)

| Dataset | Nguồn chính thức | License / Điều khoản | Truy cập & Ngày tải | Thư mục thô (`data/raw/`) | Tập nhãn | Số mẫu thật (`train / dev / test`) | Số theo Table 2 paper | Ghi chú đối chiếu |
|---|---|---|---|---|---|---|---|---|
| `uit-vsmec` | [ura-hcmut/UIT-VSMEC](https://huggingface.co/datasets/ura-hcmut/UIT-VSMEC) | `CC-BY-NC-SA-4.0` (học thuật, ghi nguồn) | Công khai — tự động tải (`2026-12-14`) | `data/raw/uit-vsmec/` | 7 lớp: `Anger`, `Disgust`, `Enjoyment`, `Fear`, `Other`, `Sadness`, `Surprise` | `5,548 / 686 / 693` | `5,548 / 686 / 693` | Khớp 100% (0 dòng loại). |
| `uit-vihsd` | [uitnlp/vihsd](https://huggingface.co/datasets/uitnlp/vihsd) | `MIT` (gated — bấm đồng ý điều khoản trên HF) | Đã cấp quyền & tải thủ công (`2026-12-14`) | `data/raw/uit-vihsd/` | 3 lớp: `CLEAN` (0), `OFFENSIVE` (1), `HATE` (2) | `24,046 / 2,672 / 6,680` | `24,048 / 2,672 / 6,680` | Train gốc có `24,048` dòng; **loại 2 dòng rỗng** (`row 10950` nhãn `1`, `row 20880` nhãn `0`). |
| `vispamreviews` | [sonlam1102/vispamdetection](https://github.com/sonlam1102/vispamdetection) (v1) | `CC-BY-NC-4.0` (nghiên cứu, không thương mại) | Công khai trên GitHub tác giả — tự động tải (`2026-12-14`) | `data/raw/vispamreviews/` | 4 lớp (`SpamLabel`): `NO-SPAM` (0), `SPAM-1` (1), `SPAM-2` (2), `SPAM-3` (3) | `14,306 / 1,590 / 3,974` | `14,306 / 1,590 / 3,974` | Khớp 100% (0 dòng loại), dùng cột `Comment` và `SpamLabel`. |
| `sa-vlsp2016` | [ura-hcmut/vlsp2016](https://huggingface.co/datasets/ura-hcmut/vlsp2016) (mirror của [VLSP 2016](https://vlsp.org.vn/resources-vlsp2016)) | `CC-BY-NC-SA-4.0` (cần trích dẫn & xin phép nguồn gốc VLSP theo README mirror) | Nhóm chốt dùng bản HF — tự động tải (`2026-12-15`) | `data/raw/sa-vlsp2016/` | 3 lớp: `NEG` (`negative`), `NEU` (`neutral`), `POS` (`positive`) | `4,590 / 510 / 1,050` | `5,100 / — / 1,050` | `train` gốc `5,100` (0 dòng loại) tách 10% phân tầng (`seed=42`) thành `4,590 train / 510 dev` khóa tại `data/manifests/sa-vlsp2016_dev_ids.json`. |
| `vihos` | [phusroyal/ViHOS](https://huggingface.co/datasets/phusroyal/ViHOS) | `MIT` | Công khai — tự động tải (`2026-12-14`) | `data/raw/vihos/` | Span ký tự (`index_spans`, `char_spans`), BIO: `O`, `B-T`, `I-T` | `8,844 / 1,106 / 1,106` | `8,844 / 1,106 / 1,106` | Khớp 100% (0 dòng loại). Giữ nguyên chuỗi `content` gốc để bảo toàn offset ký tự. |

## Hướng dẫn tải thủ công `uit-vihsd` (Hugging Face gated-auto)

1. Đăng nhập tài khoản Hugging Face và truy cập [uitnlp/vihsd](https://huggingface.co/datasets/uitnlp/vihsd).
2. Bấm đồng ý điều khoản truy cập (*Agree and access repository*).
3. Mở tab **Files and versions**, tải lần lượt 3 tệp: `train.csv`, `dev.csv`, `test.csv`.
4. Đặt cả 3 tệp vào thư mục cục bộ `data/raw/uit-vihsd/`.

> Ghi chú cho `sa-vlsp2016`: Nhóm thống nhất dùng bản mirror `ura-hcmut/vlsp2016` (`vlsp2016_train.csv`, `vlsp2016_test.csv`, được pipeline tự tải về `data/raw/sa-vlsp2016/`). Thành viên vẫn cần tuân thủ điều khoản `CC-BY-NC-SA-4.0` và xin phép/trích dẫn công trình VLSP 2016 gốc khi công bố báo cáo.

## Tái tạo dữ liệu chuẩn hóa và manifest

Từ thư mục gốc trên nhánh `main`, dùng môi trường ở [README mục 7.1–7.2](../README.md#gpu). Chuẩn bị ba CSV của UIT-ViHSD như trên. Chương trình có thể tải năm bộ công khai còn lại khi thiếu tệp.

**Dựng đủ sáu bộ** trên Windows PowerShell hoặc Linux Bash.

```text
python -m src.data.build_datasets
```

Khi đã có đủ tệp nguồn, thêm `--no-download`. Kiểm tra thông báo `Processed 6/6 ready datasets` và `data/processed/_manifests/all_six.json`. Nếu có bộ chưa sẵn sàng, xem [hướng dẫn xử lý](../README.md#build) trước khi tiếp tục.

**Dựng một phần** nếu chỉ cần đối chiếu dữ liệu. Chọn một dòng thay cho lệnh trên trong bản sao có thư mục đầu ra trống.

| Phạm vi | Lệnh | Tệp tổng hợp trong `data/processed/_manifests/` |
|---|---|---|
| Năm bộ gốc | `python -m src.data.build_datasets --paper-only` | `paper.json` |
| Chỉ UIT-ViCTSD | `python -m src.data.build_datasets --datasets uit-victsd` | `subset.json` |

Giữ nguyên các tệp tham chiếu trong `data/manifests/`. Tệp `all_datasets.json` ở đó chỉ mô tả năm bộ gốc. Mỗi lần dựng mới cần đường dẫn đầu ra chưa tồn tại.

Sau khi dựng **đủ sáu bộ**, chạy [bộ kiểm thử](../README.md#tests) từ thư mục gốc.

```text
python -m pytest -q
```

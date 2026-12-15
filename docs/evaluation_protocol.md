# Giao thức đánh giá và chuẩn hóa dữ liệu

## 1. Quy ước Schema dữ liệu và dự đoán (`schema_version: 1.0.0`)

- **Phân loại văn bản** (`uit-vsmec`, `uit-vihsd`, `vispamreviews`, `sa-vlsp2016`):
  - Tệp chuẩn hóa (`data/processed/<dataset>/{train,dev,test}.jsonl`): mỗi dòng là một JSON object gồm đúng 3 khóa `sample_id`, `text`, `label`.
  - `sample_id` được sinh cố định theo thứ tự dòng gốc (`<dataset>_<split>_<row_index:06d>`), không xáo trộn để bảo đảm ghép dự đoán giữa hai mô hình luôn khớp 100%.
  - Tệp dự đoán (`outputs/<dataset>/<model>/seed_<seed>/predictions.jsonl`): mỗi dòng gồm `sample_id` và `predicted_label` (tên nhãn chuỗi đúng theo `label2id`).
- **Trích xuất span (`vihos`)**:
  - Tệp chuẩn hóa (`data/processed/vihos/{train,dev,test}.jsonl`): mỗi dòng gồm `sample_id`, `text`, `index_spans` (danh sách chỉ số ký tự tăng dần), `char_spans` (danh sách đoạn nửa mở `[start, end]`).
  - Dự đoán ViHOS quy đổi về khoảng ký tự trên văn bản gốc `text` và đối chiếu theo `sample_id`.

## 2. Chuẩn hóa văn bản và mapping nhãn

- **Chuẩn hóa nhẹ (áp dụng cho 4 bộ phân loại):**
  1. Chuẩn hóa Unicode sang dạng `NFC`.
  2. Loại bỏ ký tự điều khiển (`Cc`, giữ lại `\t`, `\n`, `\r`) và ký tự zero-width (`U+200B`, `U+200C`, `U+FEFF`, `U+2060`, `U+00AD`, `U+200E`, `U+200F`; giữ `U+200D` khi ghép nối emoji non-ASCII).
  3. Gộp mọi chuỗi khoảng trắng liên tiếp thành một dấu cách và cắt khoảng trắng hai đầu (`strip`).
  4. **Không** tách từ, **không** chuyển chữ thường (`lowercase`), **không** xóa emoji hay dấu câu.
  5. Mọi dòng rỗng hoặc thiếu nhãn sau chuẩn hóa đều được ghi nhận vào `dropped_samples` trong manifest (số lượng, `sample_id`, vị trí gốc, lý do), không loại bỏ âm thầm.
- **Ngoại lệ cho `vihos`:** giữ nguyên chuỗi `content` gốc (`preserve_raw_text_offsets: true`) để không làm dịch chuyển vị trí ký tự `index_spans`.
- **Mapping nhãn cố định** được khai báo tường minh bằng `label2id` và `id2label` trong từng tệp `configs/datasets/<dataset>.yaml` (thứ tự cố định `0..N-1`, không sinh ngẫu nhiên theo thứ tự xuất hiện).

## 3. SA-VLSP2016: cách tạo `dev` và quy tắc giữ kín `test`

- **Quy tắc giữ kín `test`:** Tập `test` của mọi bộ dữ liệu (bao gồm `vlsp2016_test.csv` của `SA-VLSP2016`) chỉ dùng để ghi nhận thống kê vào manifest và đánh giá cuối cùng sau khi đã khóa checkpoint tốt nhất trên `dev`. Tuyệt đối không dùng tập `test` để tách `dev`, chọn siêu tham số hay điều chỉnh cách xử lý dữ liệu.
- **Cách tạo `dev` cho `SA-VLSP2016`:**
  - Nguồn dữ liệu: `ura-hcmut/vlsp2016` (`vlsp2016_train.csv` gồm `5,100` mẫu, `vlsp2016_test.csv` gồm `1,050` mẫu; ánh xạ nhãn `negative -> NEG`, `neutral -> NEU`, `positive -> POS`).
  - Thứ tự đầu vào cố định: giữ nguyên thứ tự dòng `0..5099` trong `vlsp2016_train.csv` (khối `negative` → `positive` → `neutral`), mỗi mẫu gán `sample_id = sa-vlsp2016_rawtrain_<row_index:06d>` trước khi tách.
  - Thuật toán tách: `sklearn.model_selection.train_test_split` (`scikit-learn==1.10.0`) với `test_size=0.1` (10%), `stratify=labels`, `random_state=42`.
  - Kết quả tách: `4,590` mẫu `train` (`1,530 NEG`, `1,530 NEU`, `1,530 POS`) và `510` mẫu `dev` (`170 NEG`, `170 NEU`, `170 POS`). Sau khi tách, chỉ số mẫu trong mỗi split được sắp xếp tăng dần để giữ nguyên thứ tự gốc.
  - Khóa split cho nhóm: danh sách 510 `sample_id` của tập `dev` và `dev_ids_fingerprint` được lưu tại `data/manifests/sa-vlsp2016_dev_ids.json` để `ViSoBERT` (Thành) và `BamiBERT` (Quân) dùng chính xác cùng split `train/dev/test`.

## 4. Kiểm tra trùng lặp và xung đột nhãn

- Pipeline (`src/data/duplicates.py`) kiểm tra cả **trùng chính xác** (trên `text` chuẩn hóa nhẹ) lẫn **gần trùng** (sau khi `lowercase` và bỏ dấu câu Unicode) trong từng split (`train`, `dev`, `test`) và giữa các cặp split (`train_vs_dev`, `train_vs_test`, `dev_vs_test`).
- Các trường hợp cùng văn bản nhưng khác nhãn được thống kê riêng thành `label_conflict_groups`.
- **Nguyên tắc xử lý:** chỉ báo cáo thống kê vào `data/manifests/<dataset>.json` và chi tiết đầy đủ vào tệp cục bộ `data/processed/<dataset>/duplicate_report.json`; **không tự động xóa mẫu** để bảo toàn split gốc đối chiếu với bài báo và đảm bảo công bằng giữa hai mô hình đối chứng.

## 5. Mã hash Fingerprint (SHA-256)

- **Hash mẫu (`text_hash`):** `SHA-256(text_utf8)`.
- **Fingerprint split:** `SHA-256` trên chuỗi nối bằng `\n` các dòng `<sample_id>\t<serialized_label>\t<text_hash>` theo đúng thứ tự bản ghi (với `vihos`, `<serialized_label>` là `json.dumps(index_spans, sort_keys=True)`).
- **Fingerprint bộ dữ liệu:** `SHA-256` trên chuỗi nối bằng `\n` các dòng `<split_name>\t<split_fingerprint>` theo thứ tự khóa tăng dần (`dev`, `test`, `train`). Tất cả tệp JSON/JSONL được ghi UTF-8 với xuống dòng `LF` (`\n`) để hash giống hệt nhau trên mọi hệ điều hành.

## 6. Độ đo đánh giá

- **Phân loại (`uit-vsmec`, `uit-vihsd`, `vispamreviews`, `sa-vlsp2016`, `uit-victsd`):** báo cáo `Accuracy`, `Weighted-F1`, `Macro-F1` (làm `primary_metric`), kèm Precision/Recall/F1/Support theo từng lớp trọng tâm.
- **Span `ViHOS`:** `span_macro_f1` và giao thức quy đổi offset chi tiết do cụm trainer và Sơn thống nhất kiểm chứng trong `src/evaluation/span.py`.

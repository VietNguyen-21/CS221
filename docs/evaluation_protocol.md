# Giao thức đánh giá và chuẩn hóa dữ liệu

## 1. Quy ước Schema dữ liệu và dự đoán (`schema_version: 1.0.0`)

- **Phân loại văn bản** gồm bốn bộ gốc (`uit-vsmec`, `uit-vihsd`, `vispamreviews`, `sa-vlsp2016`) và [UIT-ViCTSD](uit-victsd.md) mở rộng. Riêng UIT-ViCTSD dùng cột `Toxicity` với hai nhãn `NON_TOXIC` (0) và `TOXIC` (1).
  - Tệp chuẩn hóa (`data/processed/<dataset>/{train,dev,test}.jsonl`): mỗi dòng là một JSON object gồm đúng 3 khóa `sample_id`, `text`, `label`.
  - Ghép dự đoán theo `sample_id`, kiểm tra ID thiếu, thừa và trùng. ID có dạng `<dataset>_<split>_<row_index:06d>`. Riêng train và dev của SA-VLSP2016 giữ ID `rawtrain` như mục 3.
  - Trong `outputs/<dataset>/<model>/seed_<seed>/`, dự đoán dev nằm ở `predictions_dev.jsonl`, dự đoán test nằm ở `predictions.jsonl`. Mỗi dòng chứa `sample_id` và `predicted_label` theo `label2id`.
- **Trích xuất span (`vihos`)**:
  - Tệp chuẩn hóa (`data/processed/vihos/{train,dev,test}.jsonl`): mỗi dòng gồm `sample_id`, `text`, `index_spans` (danh sách chỉ số ký tự tăng dần), `char_spans` (danh sách đoạn nửa mở `[start, end)`).
  - Dự đoán ViHOS quy đổi về khoảng ký tự trên văn bản gốc `text` và đối chiếu theo `sample_id`.

## 2. Chuẩn hóa văn bản và mapping nhãn

- **Chuẩn hóa nhẹ cho cả 5 bộ phân loại**

  1. Chuẩn hóa Unicode sang dạng `NFC`.
  2. Loại bỏ ký tự điều khiển (`Cc`, giữ lại `\t`, `\n`, `\r`) và ký tự zero-width (`U+200B`, `U+200C`, `U+FEFF`, `U+2060`, `U+00AD`, `U+200E`, `U+200F`; giữ `U+200D` khi cả hai ký tự liền kề đều ngoài ASCII).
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

- Pipeline (`src/data/duplicates.py`) kiểm tra cả **trùng chính xác** (trên `text` đã chuẩn hóa nhẹ cho phân loại hoặc giữ nguyên cho ViHOS) lẫn **gần trùng** (sau khi `lowercase` và bỏ dấu câu Unicode) trong từng split (`train`, `dev`, `test`) và giữa các cặp split (`train_vs_dev`, `train_vs_test`, `dev_vs_test`).
- Các trường hợp cùng văn bản nhưng khác nhãn được thống kê riêng thành `label_conflict_groups`.
- **Giữ nguyên các mẫu trùng** để bảo toàn cách chia tập. Xem thống kê tại `data/processed/_manifests/<dataset>.json` và chi tiết tại `data/processed/<dataset>/duplicate_report.json`. Các tệp trong `data/manifests/` là bản tham chiếu để đối chiếu.

## 5. Mã hash Fingerprint (SHA-256)

- **Hash mẫu (`text_hash`):** `SHA-256(text_utf8)`.
- **Fingerprint split:** `SHA-256` trên chuỗi nối bằng `\n` các dòng `<sample_id>\t<serialized_label>\t<text_hash>` theo đúng thứ tự bản ghi (với `vihos`, `<serialized_label>` là `json.dumps(index_spans, sort_keys=True)`).
- **Fingerprint bộ dữ liệu:** `SHA-256` trên chuỗi nối bằng `\n` các dòng `<split_name>\t<split_fingerprint>` theo thứ tự khóa tăng dần (`dev`, `test`, `train`). Tất cả tệp JSON/JSONL được ghi UTF-8 với xuống dòng `LF` (`\n`) để hash giống hệt nhau trên mọi hệ điều hành.

## 6. Độ đo đánh giá

- **Phân loại (`uit-vsmec`, `uit-vihsd`, `vispamreviews`, `sa-vlsp2016`, `uit-victsd`):** báo cáo `Accuracy`, `Weighted-F1`, `Macro-F1` (làm `primary_metric`), kèm Precision/Recall/F1/Support theo từng lớp trọng tâm.
- **ViHOS** dùng `span_macro_f1` trên dev để chọn checkpoint theo mục 7.

Khi chạy chính thức, chọn checkpoint theo điểm dev, nạp lại để kiểm tra trên dev rồi tạo khóa bằng tùy chọn `--lock-dev` của `src.evaluate`. Chỉ chấm test từ checkpoint sau khi khóa thành công. Xem [ví dụ phân loại](../README.md#execute) và [quy trình ViHOS](vihos.md). Chấm lại dự đoán đã lưu bằng `--predictions` là [quy trình riêng](../README.md#archive).

## 7. Giao thức ViHOS cho ViSoBERT và BamiBERT

[Hướng dẫn kiểm chéo, pilot và chấm lại](vihos.md) · [Evaluator](../src/evaluation/span.py) · [Ca kiểm](../tests/test_span.py)

### Vị trí và định dạng

Đếm code point từ 0 trên chuỗi Python gốc, không chuẩn hóa Unicode. Khoảng `[start, end)` tương ứng `text[start:end]`. Nhãn thật theo `validate_span_records`. Mỗi dòng dự đoán có đúng hai trường, kể cả khi dự đoán rỗng.

```jsonl
{"sample_id":"demo_01","predicted_char_spans":[[10,13]]}
{"sample_id":"demo_02","predicted_char_spans":[]}
```

Ghép theo ID duy nhất, từ chối ID trống, thiếu, trùng hoặc thừa. Mỗi cặp gồm hai số nguyên (loại bool) trong miền `0 <= start < end <= len(text)`. Các khoảng tăng dần, không chồng lấn. Hai khoảng chạm biên vẫn giữ riêng để dựng BIO. Khi chấm điểm chính, lấy hợp các vị trí.

### Căn chỉnh và huấn luyện

1. Mỗi encoder dùng tokenizer fast riêng. Cắt bên phải ở 128 token gồm token đặc biệt, một cửa sổ mỗi câu. Giữ cả độ phủ trước khi cắt để kiểm tra ký tự bị mất. Bỏ padding, token đặc biệt, khoảng rỗng. Tỉa ký tự `isspace()` hai đầu offset, bỏ token toàn khoảng trắng. Giữ token lạ có offset hợp lệ.
2. Sắp theo `(start, end, token_index)`. Gộp bắc cầu khi `start < end_nhóm`. Nếu bằng nhau thì mở nhóm mới. Mỗi nhóm giữ chỉ số các token gốc. Mở rộng biên phải qua các dấu có `unicodedata.combining(c) != 0` liền sau chữ hoặc dấu tổ hợp, chỉ khi dấu chưa được token nào phủ **trước khi cắt**. Dấu có token riêng bị cắt vẫn tính là mất do cắt.
3. Khi tạo nhãn, lấy tập C các vị trí ngoài khoảng trắng của nhóm và G là gold. Nhóm dương khi `2 * len(C & G) >= len(C)`. Chọn đoạn gold có nhiều vị trí chung nhất, hòa lấy đoạn sớm hơn. Gán I-T nếu nhóm liền trước dương cho cùng đoạn, B-T nếu bắt đầu đoạn và O nếu âm. Đặt lại ở đầu câu. Ngưỡng chỉ áp dụng khi tạo nhãn. Nhánh giải mã không đọc gold.
4. Trung bình logits thô trong mỗi nhóm theo thứ tự O, B-T, I-T. Tính cross-entropy một lần mỗi nhóm, truyền gradient qua phép trung bình. Chia tổng loss cho tổng số nhóm hợp lệ trong **cả lần tích lũy**, kể cả lần cuối ngắn hơn. Micro-batch rỗng đóng góp 0. Nếu cả lần rỗng, không bước optimizer hay scheduler. Khi suy luận chọn argmax, hòa lấy chỉ số nhỏ nhất.
5. Dùng cùng split, fingerprint, seed 42, batch hiệu dụng 40 và ngân sách huấn luyện cho hai encoder. Chọn `span_macro_f1` dev cao nhất khi chưa làm tròn, hòa chọn epoch sớm hơn. Chỉ chấm test sau khi khóa checkpoint.

### Giải mã

O đóng đoạn, B-T luôn mở đoạn mới. I-T nối vào đoạn đang mở nếu khe rỗng hoặc chỉ chứa khoảng trắng, giữ các khoảng trắng này. Nếu chưa có đoạn mở hoặc khe chứa ký tự khác thì mở đoạn mới và ghi nhận một lần sửa BIO. Không lấp khe trước B-T. Phần ngoài dự đoán nhận O, kể cả phần bị cắt. Luôn chấm trên toàn bộ câu gốc.

### Điểm báo cáo

| Khóa | Cách tính |
|---|---|
| `span_macro_f1` | Với mỗi câu, G và P là tập vị trí thật và dự đoán, gồm cả khoảng trắng trong đoạn. Nếu cả hai rỗng, F1 bằng 1. Nếu chỉ một bên rỗng, F1 bằng 0. Còn lại tính hai lần số vị trí giao chia cho tổng kích thước hai tập. Lấy trung bình đều trên các câu, không chấp nhận split rỗng. |
| `span_f1_positive`, `positive_count` | Trung bình F1 trên các câu có gold khác rỗng và số câu đó. Nếu không có, trả `null` và 0. |
| `accuracy`, `weighted_f1`, `macro_f1` | Dựng lại BIO theo ký tự từ từng khoảng. Ký tự đầu B-T, phần còn lại I-T, bên ngoài O. Đặt lại ở đầu mỗi câu rồi ghép cả split để gọi hàm phân loại chung. Dùng đủ ba nhãn, mẫu số bằng 0 cho F1 lớp bằng 0. |

Với `Mày là đồ ngu`, gold `[[7,13]]` bao gồm vị trí 9. Dự đoán `[[10,13]]` trùng 3 trong 6 vị trí thật, F1 bằng 2/3. Thêm một câu sạch dự đoán rỗng cho điểm chính 5/6 và điểm nhóm dương 2/3. Lưu điểm ở thang 0–1.

Điểm chính theo [SemEval-2021 Task 5 §5.1](https://aclanthology.org/2021.semeval-1.6.pdf#page=6). Cách căn chỉnh và loss là quy ước của nhóm. [ViHOS §4.3](https://aclanthology.org/2023.eacl-main.47.pdf#page=6) và [ViSoBERT, chú thích 20](https://aclanthology.org/2023.emnlp-main.315.pdf#page=6) chưa đủ để xác minh cùng giao thức. So sánh trực tiếp hai lượt của nhóm. Giữ Acc 91,62%, WF1 91,57%, MF1 86,80% của Table 4 để tham khảo, chưa tính chênh lệch.

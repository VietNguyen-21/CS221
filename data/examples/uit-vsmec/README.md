# Lát mẫu pilot UIT-VSMEC (bàn giao Sơn và Việt)

Lát mẫu phân tầng từ tập `train` và `dev` gốc của **UIT-VSMEC** (`ura-hcmut/UIT-VSMEC`, license `CC-BY-NC-SA-4.0`) với `seed = 42`. Không sử dụng hay chạm vào tập `test`.

## Danh sách tệp

- `data/examples/uit-vsmec/train.jsonl`: 70 mẫu (10 mẫu/lớp × 7 lớp).
- `data/examples/uit-vsmec/dev.jsonl`: 35 mẫu (5 mẫu/lớp × 7 lớp).
- `data/examples/uit-vsmec/sample_predictions.jsonl`: 35 dự đoán mẫu khớp thứ tự `sample_id` của `dev.jsonl`.
- `data/manifests/uit-vsmec_pilot.json`: manifest pilot (số mẫu, phân bố nhãn, `label2id`/`id2label`, fingerprint SHA-256).
- `configs/datasets/uit-vsmec.yaml`: cấu hình dataset và mapping 7 nhãn (`Anger: 0`, `Disgust: 1`, `Enjoyment: 2`, `Fear: 3`, `Other: 4`, `Sadness: 5`, `Surprise: 6`).

## Schema I/O

- Dữ liệu chuẩn (`train.jsonl`, `dev.jsonl`): mỗi dòng JSON gồm `sample_id`, `text`, `label`.
- Dự đoán chuẩn (`sample_predictions.jsonl`): mỗi dòng JSON gồm `sample_id`, `predicted_label`.

## Hướng dẫn dùng nhanh cho Sơn và Việt

1. **Đỗ Thành Sơn (`src/evaluation/classification.py`):**
   - Dùng `data/examples/uit-vsmec/dev.jsonl` làm nhãn thật (`label`) và `data/examples/uit-vsmec/sample_predictions.jsonl` làm đầu vào dự đoán (`predicted_label`), ghép theo khóa `sample_id`.
   - Đối chiếu mapping 7 nhãn trong `configs/datasets/uit-vsmec.yaml` (`primary_metric: macro_f1`, kèm `accuracy` và `weighted_f1`).
2. **Nguyễn Quốc Việt (`src/train.py`, `src/evaluate.py`):**
   - Nạp `data/examples/uit-vsmec/train.jsonl` và `data/examples/uit-vsmec/dev.jsonl` để chạy thử luồng train, lưu/nạp lại checkpoint và xuất dự đoán theo đúng schema (`sample_id`, `predicted_label`).

## Lệnh tái lập và kiểm tra

```bash
python -m src.data.vsmec_pilot --config configs/datasets/uit-vsmec.yaml
pytest -v tests/test_vsmec_pilot.py
```

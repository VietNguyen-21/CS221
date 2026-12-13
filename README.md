# ViSoBERT và BamiBERT

Tái lập ViSoBERT (EMNLP 2023) trên năm tác vụ gốc và đối chứng với BamiBERT trên sáu bộ dữ liệu tiếng Việt.

Repo mới có khung thư mục. Cách cài đặt, lấy dữ liệu và ba luồng chạy (demo, chấm lại, fine-tune) sẽ được bổ sung khi mã đã chạy thử.

- Model: `visobert`, `bamibert`
- Dataset: `uit-vihsd`, `uit-vsmec`, `vispamreviews`, `sa-vlsp2016`, `vihos`, `uit-victsd`
- Config: `configs/experiments/<model>/<dataset>.yaml`
- Kết quả: `outputs/<dataset>/<model>/seed_<seed>/` (không đưa lên Git)

# CS221 · Tái lập ViSoBERT và so sánh với BamiBERT

> **Bản khung để nhóm duyệt.** Các mục ghi “Cần bổ sung” sẽ được hoàn thiện trước buổi thuyết trình. Luồng B chưa được kiểm thử từ môi trường mới.

Nhóm tái lập năm tác vụ trong [bài báo ViSoBERT tại EMNLP 2023](https://aclanthology.org/2023.emnlp-main.315/), bổ sung bài toán phát hiện bình luận độc hại trên UIT-ViCTSD và so sánh hai mô hình trên cùng sáu bộ dữ liệu. Mỗi mô hình chạy một lần trên mỗi bộ với seed 42, tổng cộng 12 lượt.

[Mã nguồn](https://github.com/VietNguyen-21/CS221) · [Dữ liệu và nhãn](data/README.md) · [Kết quả test](results/summary.csv) · [Biểu đồ](results/figures/) · [Thư mục slide](docs/slides/)

**Cần bổ sung trước khi nộp** — Lớp, giảng viên, bảng họ tên/MSSV và đóng góp của bốn thành viên, liên kết trực tiếp đến slide sau khi tải lên và cách liên hệ để xin quyền truy cập tài liệu riêng.

## Chọn cách sử dụng

| Bạn muốn làm gì? | Cần chuẩn bị | Bắt đầu ở đâu? |
|---|---|---|
| Xem điểm và biểu đồ ngay trên GitHub | Quyền đọc kho mã | [Bảng kết quả](#scores) |
| A. Kiểm tra các tệp kết quả đã công bố | Windows, Linux hoặc macOS, Python và PyYAML. Không cần GPU, dữ liệu gốc hay ZIP riêng | [Tải mã](#start) → [Luồng A](#verify) |
| B. Tự huấn luyện và đánh giá cả hai mô hình | Windows hoặc Linux, một GPU NVIDIA dùng CUDA, quyền tải dữ liệu và mô hình | [Tải mã](#start) → [Luồng B](#train) → [Đối chiếu](#compare) |

<a id="start"></a>
## 1. Tải mã và xác định thư mục làm việc

Cài [Git](https://git-scm.com/downloads) và [Python 3.12](https://www.python.org/downloads/release/python-31210/). Mở PowerShell trên Windows hoặc Terminal trên Linux/macOS. Đăng nhập GitHub bằng tài khoản có quyền đọc kho mã khi được yêu cầu.

```text
git --version
git clone --branch main https://github.com/VietNguyen-21/CS221.git
cd CS221
git rev-parse HEAD
```

Bản mã dùng để soạn hướng dẫn là [4fe443d](https://github.com/VietNguyen-21/CS221/tree/4fe443dbe644e1563aff040a382709ede867a31c). Chạy các lệnh tiếp theo từ thư mục chứa `requirements.txt`. Nếu đã tải mã, mở thư mục đó và kiểm tra phiên bản trước khi tiếp tục.

| Đường dẫn | Bạn sẽ tìm thấy gì? |
|---|---|
| [configs/](configs/) | Nguồn dữ liệu, nhãn, mô hình, phiên bản trọng số và tham số huấn luyện |
| [data/](data/) | Ví dụ và danh sách mã băm tham chiếu. Dữ liệu đầy đủ cần chuẩn bị ở B2 |
| [src/](src/), [scripts/](scripts/), [tests/](tests/) | Mã xử lý, lệnh chạy thực nghiệm và bộ kiểm thử |
| [results/](results/) | Bảng và hình đã khóa SHA-256. Giữ nguyên khi chạy lại |
| `outputs/` | Nơi lưu trọng số, dự đoán và điểm do máy bạn tạo |

**Cần bổ sung** — Các bước cài Git và Python theo hệ điều hành, cách kiểm tra PATH, đăng nhập khi kho mã riêng tư và mở lại môi trường sau khi đóng Terminal.

<a id="verify"></a>
## 2. Luồng A · Kiểm tra kết quả có sẵn

### A1. Tạo môi trường riêng

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux Bash và macOS zsh**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### A2. Kiểm tra tệp trên cả ba hệ điều hành

```text
python -m pip install PyYAML==6.0.4
python -m pip check
python -B -m scripts.verify_results --results results
```

**Dấu hiệu thành công** — `PASS: 10 files, 12 pairs, 24 sources`. Chương trình kiểm tra 10 tệp, 12 tổ hợp dữ liệu–mô hình và 24 nguồn dev/test. Lệnh này không tạo tệp mới hay chấm lại dự đoán.

**Cần bổ sung** — Lệnh kiểm SHA-256 của chính `results/SHA256SUMS.txt` cho PowerShell, Bash và zsh. Mã tham chiếu tại bản bàn giao là `f63e748a0a8c047765f5c77a667836dc2e3b921b8cbc8514085f153b17105016`.

<a id="scores"></a>
### A3. Đọc điểm test

Điểm dưới đây lấy từ [summary.csv](results/summary.csv), cột `primary_score` nhân 100, làm tròn hai chữ số. Mỗi hàng so sánh hai mô hình trên cùng tập test.

| Bộ dữ liệu | Tác vụ | Chỉ số chính | ViSoBERT (%) | BamiBERT (%) |
|---|---|---|---:|---:|
| UIT-VSMEC | Nhận diện cảm xúc | Macro-F1 | 62,61 | 60,89 |
| UIT-ViHSD | Phát hiện ngôn từ thù ghét | Macro-F1 | 67,63 | 65,59 |
| SA-VLSP2016 | Phân tích sắc thái | Macro-F1 | 74,97 | 76,08 |
| ViSpamReviews | Phân loại đánh giá spam | Macro-F1 | 79,89 | 80,59 |
| ViHOS | Xác định đoạn văn bản xúc phạm | Span Macro-F1 | 82,86 | 82,19 |
| UIT-ViCTSD | Phát hiện bình luận độc hại | Macro-F1 | 76,13 | 72,44 |

Ví dụ, trên UIT-ViCTSD, ViSoBERT cao hơn BamiBERT **3,68 điểm phần trăm**. Hãy trừ hai điểm gốc trước khi nhân 100 và làm tròn. Với ViHOS, dùng `span_macro_f1` theo bình luận, tránh nhầm với `macro_f1` theo nhãn ký tự.

Xem [dev.csv](results/dev.csv) để biết nhóm chọn mô hình ở epoch nào và [hướng dẫn đọc kết quả](results/README.md) để tra nguồn, lỗi từng lớp và các trường hợp hai mô hình dự đoán khác nhau. **Bạn có thể dừng tại đây nếu chỉ cần kiểm tra kết quả công bố.**

### A4. Tùy chọn cho người có tệp thực nghiệm riêng

**Cần bổ sung** — Cách kiểm mã băm bốn ZIP, sắp xếp `archive/outputs/`, dựng lại bảng bằng `--sources` và chấm dự đoán bằng CPU với nhãn chuẩn đúng phiên bản. Tách ví dụ phân loại và ViHOS. Ghi rõ tệp nào phải xin nhóm và tệp nào có trên Git.

<a id="train"></a>
## 3. Luồng B · Chạy lại từ dữ liệu nguồn

Mỗi bước trong bản hoàn chỉnh sẽ có **đầu vào → lệnh chạy → đầu ra → cách kiểm tra → cách xử lý khi lỗi**. Các lệnh dùng chung chỉ viết một lần. Lệnh khác nhau sẽ có khối PowerShell và Bash riêng. Người dùng macOS có thể thực hiện luồng A.

### B1. Chuẩn bị môi trường GPU

**Cần bổ sung** — Tạo `.venv-gpu` riêng, kiểm tra trình điều khiển NVIDIA, chọn bản [PyTorch](https://pytorch.org/get-started/locally/) tương thích và cài [requirements.txt](requirements.txt). Ghi rõ vai trò của từng thư viện, lệnh kiểm tra phiên bản, chọn GPU và chạy kiểm thử.

Môi trường tham chiếu của hai thành viên dùng Python 3.12.10, Torch 2.15.0+cu132 và Transformers 4.57.6. Cần xác nhận gói cài đặt trên từng hệ điều hành. Chỉ tiếp tục khi PyTorch nhận CUDA và thấy đúng một GPU.

### B2. Lấy sáu bộ dữ liệu

Đặt tệp thô trong `data/raw/<tên bộ dữ liệu>/`. Các tên dưới đây trùng với [cấu hình dữ liệu](configs/datasets/). Mở liên kết nguồn để xem điều khoản trước khi tải.

| Tên thư mục và nguồn | Tệp cần có | Cách chuẩn bị |
|---|---|---|
| [uit-vihsd](https://huggingface.co/datasets/uitnlp/vihsd) | `train.csv`, `dev.csv`, `test.csv` | Xin quyền và tải thủ công trước B3 |
| [uit-vsmec](https://huggingface.co/datasets/ura-hcmut/UIT-VSMEC) | `train.csv`, `validation.csv`, `test.csv` | Tải qua B3 |
| [sa-vlsp2016](https://huggingface.co/datasets/ura-hcmut/vlsp2016) | `vlsp2016_train.csv`, `vlsp2016_test.csv` | B3 tách 510 mẫu dev từ train theo danh sách cố định |
| [vispamreviews](https://github.com/sonlam1102/vispamdetection) | `train.csv`, `dev.csv`, `test.csv` | Tải qua B3 |
| [vihos](https://huggingface.co/datasets/phusroyal/ViHOS) | `train.csv`, `dev.csv`, `test.csv` | B3 giữ vị trí ký tự gốc |
| [uit-victsd](https://huggingface.co/datasets/tarudesu/ViCTSD) | `ViCTSD_train.csv`, `ViCTSD_valid.csv`, `ViCTSD_test.csv` | B3 dùng nhãn Toxicity |

**Cần bổ sung** — Minh họa thao tác xin quyền UIT-ViHSD, các cột CSV, nhãn và số dòng từng tập trước và sau xử lý.

### B3. Chuẩn hóa và kiểm tra dữ liệu

Chạy `python -m src.data.build_datasets` để tải các nguồn được phép và xử lý dữ liệu. Nếu đã có đủ CSV, dùng `python -m src.data.build_datasets --no-download` thay cho lệnh trên.

Kiểm tra đủ 6/6 bộ sẵn sàng và đối chiếu 18 mã băm với [bản tham chiếu](data/manifests/). Mỗi bộ có ba tệp JSONL trong `data/processed/<dataset>/`. Dùng `train` để học, `dev` để chọn mô hình và `test` để chấm sau khi khóa lựa chọn.

**Ví dụ phân loại** — Mỗi dòng là một đối tượng JSON. So sánh [đầu vào UIT-VSMEC](data/examples/uit-vsmec/dev.jsonl) với [dự đoán mẫu](data/examples/uit-vsmec/sample_predictions.jsonl) qua cùng `sample_id`.

```json
{"sample_id":"uit-vsmec_dev_000002","text":"bị từ chối rồi","label":"Sadness"}
```

```json
{"sample_id":"uit-vsmec_dev_000002","predicted_label":"Sadness"}
```

**Cần bổ sung** — Ví dụ ViHOS với `index_spans`, `char_spans`, khoảng ký tự `[start, end)` và dự đoán tương ứng. Hướng dẫn đọc `data/processed/_manifests/all_six.json` và xử lý sai mã băm.

### B4. Kiểm tra cấu hình và lập kế hoạch

Đối chiếu phiên bản [ViSoBERT](https://huggingface.co/uitnlp/visobert) và [BamiBERT](https://huggingface.co/Qualcomm-AI-Research/BamiBERT) với trường `revision` trong [YAML thực nghiệm](configs/experiments/). Cấu hình chính dùng seed 42, 10 epoch, tối đa 128 token, FP16, batch 8, tích lũy gradient 5 bước, tốc độ học 2e-5 và epsilon 1e-8.

```text
python -m scripts.run_benchmark --dry-run
```

Kiểm tra 12 lượt chính thức, các tập thiếu hoặc sai và trạng thái CUDA. Lệnh này chỉ lập kế hoạch. `NEW` là lượt mới, `COMPLETE` sẽ được bỏ qua, `CONFLICT` cần kiểm tra đầu ra cũ trước khi tiếp tục.

### B5. Chọn một cách chạy

**Cách 1 · Chạy đủ 12 lượt** trên thư mục đầu ra sạch sau khi B4 đạt yêu cầu.

```text
python -m scripts.run_benchmark --execute
```

**Cách 2 · Theo dõi từng bước của một lượt** với ViSoBERT trên UIT-ViHSD. Dừng ngay nếu một lệnh lỗi. Không áp dụng cả hai cách vào cùng thư mục đầu ra.

```text
python -m src.train --config configs/experiments/visobert/uit-vihsd.yaml --seed 42
python -m src.evaluate --run-dir outputs/uit-vihsd/visobert/seed_42 --split dev
python -m src.evaluate --run-dir outputs/uit-vihsd/visobert/seed_42 --lock-dev
python -m src.evaluate --run-dir outputs/uit-vihsd/visobert/seed_42 --split test
```

| Bước | Đầu vào | Tệp sinh trong `outputs/<dataset>/<model>/seed_42/` |
|---|---|---|
| Fine-tuning | YAML, trọng số ban đầu, train và dev | `checkpoint/`, `resolved_config.json`, `selection.json` |
| Chấm lại dev | Checkpoint đã chọn và dev | `metrics_dev.json`, `predictions_dev.jsonl` |
| Khóa lựa chọn | Cấu hình, checkpoint và kết quả dev | `dev_lock.sha256.json` |
| Chấm test | Lựa chọn đã khóa và test | `metrics.json`, `predictions.jsonl` |

### B6. Tổng hợp 12 lượt mới

Sau khi chạy đủ 12 lượt, chọn một thư mục đích chưa tồn tại.

```text
python -m scripts.summarize_results --runs outputs --new-runs --out scratch/new-results
```

Khi thấy `Wrote 12 dev and 12 test rows`, mở `scratch/new-results/dev.csv` và `scratch/new-results/summary.csv`. Đối chiếu theo bộ dữ liệu, mô hình, seed và chỉ số chính với [bảng ở A3](#scores). Giữ riêng các bảng mới.

<a id="compare"></a>
## 4. Đánh giá và giới hạn tái lập

- **Cần bổ sung** — Giải thích Accuracy, Weighted-F1, Macro-F1 và Span Macro-F1 bằng ví dụ. Đối chiếu với bài báo khi cách chấm tương thích. Tách kết quả mở rộng UIT-ViCTSD.
- **Nạp lại checkpoint trên dev** — Nhóm ghi nhận 10/12 lượt khớp hoàn toàn. BamiBERT khác 1/510 dự đoán trên SA-VLSP2016 và 2/2.672 trên UIT-ViHSD. Nếu điểm dev lệch quá ngưỡng, giữ log và dừng trước khi khóa hoặc chấm test.
- **Giới hạn** — Nhóm đã xem test cũ trước khi thay cả ba lượt của Quân bằng AdamW Fused và giữ cả ba kết quả mới. Chưa có tập test độc lập mới. Một seed chưa đủ để kết luận về độ ổn định.
- **Cần bổ sung** — Quy trình nạp lại trên bản sao riêng, bằng chứng còn thiếu cho ba lượt của Quân, thời điểm khóa dev và bảng phân biệt các bước đã kiểm trên Windows với các bước chưa kiểm trên Linux/macOS.

## 5. Xử lý lỗi thường gặp

**Cần bổ sung** — Bảng triệu chứng, nguyên nhân, lệnh kiểm tra và cách khắc phục cho lỗi quyền GitHub/Hugging Face, PowerShell chặn kích hoạt, thiếu thư viện, CUDA không khả dụng, sai mã băm, thiếu tập dữ liệu, đầu ra đã tồn tại và lệch điểm dev.

## 6. Tài liệu tham khảo và trích dẫn

[Bài báo gốc và BibTeX](https://aclanthology.org/2023.emnlp-main.315/) · [Giao thức đánh giá](docs/evaluation_protocol.md) · [ViHOS](docs/vihos.md) · [UIT-ViCTSD](docs/uit-victsd.md)

**Cần bổ sung** — Trích dẫn mô hình, sáu bộ dữ liệu và điều kiện sử dụng lại dữ liệu, trọng số và dự đoán.

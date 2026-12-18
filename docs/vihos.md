# Kiểm chéo ViHOS trước khi chạy chính thức

Dùng nhánh `main`. Bắt đầu từ thư mục gốc, làm theo [cách tải mã nguồn](../README.md#clone) và [cài môi trường GPU](../README.md#gpu). Chạy `git branch --show-current` và `git rev-parse HEAD` để hai người đối chiếu nhánh và commit. Xem [giao thức chấm](evaluation_protocol.md#7-giao-thức-vihos-cho-visobert-và-bamibert).

Giữ môi trường `.venv-gpu` đã kích hoạt trong cùng cửa sổ. Chạy từng lệnh và dừng nếu có lỗi. Các lệnh dùng `python` trực tiếp chạy được trên PowerShell và Bash. Với các khối riêng theo hệ điều hành, chỉ chạy khối tương ứng. Nếu chỉ muốn kiểm tra kết quả công bố, dùng [luồng A](../README.md#verify).

## 1. Môi trường và 29 ca kiểm CPU

Dùng Python 3.12 và các phiên bản thư viện ở [mục 7.2](../README.md#libs). Các ca CPU dùng dữ liệu tự soạn. Pilot và huấn luyện chính thức cần GPU NVIDIA có CUDA và hỗ trợ FP16.

```text
python -c "import torch, transformers, tokenizers, sentencepiece; print(torch.__version__, torch.cuda.is_available(), transformers.__version__, tokenizers.__version__, sentencepiece.__version__)"
python -m pytest tests/test_span.py -v
```

Đối chiếu Transformers 4.57.6, tokenizers 0.22.2, sentencepiece 0.2.3. F01–F07 kiểm F1, A01–A05 kiểm gộp logits và gradient, U01–U04 kiểm Unicode, G01–G04 kiểm nhãn, D01–D04 kiểm giải mã, V01–V05 kiểm ID, biên, câu sạch, độc lập với gold và chọn checkpoint.

## 2. Chuẩn bị dữ liệu và chọn cấu hình

Nếu đã dựng đủ sáu bộ theo [mục 7.4](../README.md#build), bỏ qua lệnh dựng và chuyển đến bước kiểm tra fingerprint. Nếu chỉ cần ViHOS, chạy lệnh sau trong bản sao có thư mục đầu ra trống. Có thể thêm `--no-download` khi đã có đủ CSV trong `data/raw/vihos/`.

```text
python -m src.data.build_datasets --datasets vihos --output-manifest data/processed/_manifests/vihos_only.json
```

Khi dựng riêng, cần thấy `Processed 1/1 ready datasets`. Tệp `vihos_only.json` tóm tắt lượt dựng. Cả hai cách dựng đều tạo `data/processed/_manifests/vihos.json`. Kiểm tra tệp này với bản tham chiếu trong Git trước khi tiếp tục.

```text
python -c "import json, pathlib; read=lambda p: json.loads(pathlib.Path(p).read_text(encoding='utf-8-sig')); a=read('data/processed/_manifests/vihos.json'); b=read('data/manifests/vihos.json'); assert a['status']=='ready' and a['dataset_fingerprint']==b['dataset_fingerprint'], 'Fingerprint mismatch'; print('ViHOS OK')"
```

Dùng trực tiếp [YAML của ViSoBERT](../configs/experiments/visobert/vihos.yaml) hoặc [YAML của BamiBERT](../configs/experiments/bamibert/vihos.yaml). Cả hai đã có trên `main`.

## 3. Kiểm hai tokenizer trên 1.106 câu dev

**Windows PowerShell**

```powershell
$env:VIHOS_INTEGRATION = '1'
try {
    python -m pytest tests/test_vihos_integration.py -v -s
    if ($LASTEXITCODE -ne 0) { throw 'ViHOS tokenizer checks failed' }
} finally {
    Remove-Item Env:VIHOS_INTEGRATION
}
```

**Linux Bash**

```bash
VIHOS_INTEGRATION=1 python -m pytest tests/test_vihos_integration.py -v -s
```

Bài kiểm lấy tên và revision tokenizer từ hai config pilot đã ghim trong repo. Lần đầu có thể cần mạng để tải tokenizer. Không tải trọng số. Đối chiếu `outputs/vihos-audit/<model>/alignment.json` và `cases.jsonl`. Các tệp này ghi phép chiếu từ gold sang BIO rồi giải mã lại, **không phải điểm mô hình**. Đưa gold trực tiếp vào hàm chấm phải được 1. Dự đoán rỗng hết trên dev phải được 569/1.106, điểm nhóm dương 0.

Mốc tham khảo Sơn đo với Transformers 4.57.3. Nếu khác, kiểm phiên bản, revision và các ID bên dưới trước khi kết luận.

| Hiện tượng | ViSoBERT | BamiBERT | Hậu tố ID sau `vihos_dev_` |
|---|---:|---:|---|
| Câu chồng offset trên gold | 1 | 11 | 000034, 000035 (BamiBERT) |
| Dấu tổ hợp trong gold được phủ thêm | 11 | 0 | 000430, 000436, 000473 |
| Nhóm giao một phần với gold | 6 | 6 | 000275, 000516, 001103 |
| Câu cắt ở 128 token | 2 | 2 | 000875, 001000 |
| Vị trí gold ngoài khoảng trắng mất do cắt | 114 | 132 | 000875, 001000 |
| F1 khi chiếu gold qua BIO | 99,8951% | 99,8830% | Kiểm các dòng F1 dưới 1 |

## 4. Pilot và nạp lại checkpoint

Ví dụ dưới đây dùng ViSoBERT. Đổi `visobert` thành `bamibert` khi kiểm tra mô hình còn lại. Pilot dùng 80 dòng đầu train, một epoch và toàn bộ dev để bao gồm các ca biên. Không chấm test ở pilot. Nếu thư mục đích đã có, trainer dừng để bảo toàn kết quả. Hai lượt ViHOS dùng fp16 với hệ số nhân loss ban đầu 4.096 và tự điều chỉnh khi huấn luyện.

**Windows PowerShell**

```powershell
$model = 'visobert'
$cfg = "configs/experiments/$model/vihos.yaml"
$run = "outputs/vihos-pilot/$model/seed_42"
python -m src.train --config $cfg --seed 42 --pilot
if ($LASTEXITCODE -ne 0) { throw 'Pilot failed' }
python -m src.evaluate --run-dir $run --split dev
if ($LASTEXITCODE -ne 0) { throw 'Reload or dev score mismatch' }
```

**Linux Bash**

```bash
model=visobert
cfg="configs/experiments/$model/vihos.yaml"
run="outputs/vihos-pilot/$model/seed_42"
python -m src.train --config "$cfg" --seed 42 --pilot &&
python -m src.evaluate --run-dir "$run" --split dev
```

Đối chiếu `resolved_config.json` (revision, phiên bản, fingerprint, bộ đếm, GPU), `selection.json` (loss hữu hạn và điểm dev), `metrics_dev.json`, `diagnostics_dev.json` và `trace_dev.jsonl`. Lệnh chấm dev kiểm sai lệch với điểm đã chọn ở ngưỡng 1e-6. Các ID trong trace có token ID, offset, nhóm, BIO dự đoán và khoảng giải mã. Kiểm thêm câu sạch và câu nhiều span trong dự đoán. Gửi nhau SHA, lệnh, cấu hình và kết quả kiểm qua kênh nhóm. Giữ dữ liệu, log, dự đoán và checkpoint ngoài Git.

### Chấm độc lập từ tệp đã đảo dòng (tùy chọn)

Giữ biến `$run` của lượt pilot vừa hoàn thành. Bước này kiểm tra việc ghép dự đoán theo ID, kể cả khi thứ tự dòng thay đổi.

**Windows PowerShell**

```powershell
$rows = @(Get-Content "$run/predictions_dev.jsonl" -Encoding UTF8)
if ($rows.Count -ne 1106) { throw 'Expected 1106 dev IDs' }
[Array]::Reverse($rows)
$reversed = Join-Path (Resolve-Path $run).Path 'reversed_dev.jsonl'
[IO.File]::WriteAllLines($reversed, [string[]]$rows, [Text.UTF8Encoding]::new($false))
$result = python -m src.evaluate --run-dir $run --split dev --predictions $reversed
if ($LASTEXITCODE -ne 0) { throw 'Rescore failed' }
$check = ($result -join [Environment]::NewLine) | ConvertFrom-Json
$saved = Get-Content "$run/metrics_dev.json" -Raw -Encoding UTF8 | ConvertFrom-Json
foreach ($k in 'accuracy','macro_f1','weighted_f1','span_macro_f1','span_f1_positive','positive_count','sample_count') {
    if ($check.$k -ne $saved.$k) { throw "Mismatch $k" }
}
Write-Output 'Rescore OK'
```

**Linux Bash**

```bash
python - "$run" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

run = Path(sys.argv[1])
rows = (run / "predictions_dev.jsonl").read_text(encoding="utf-8-sig").splitlines()
if len(rows) != 1106:
    raise ValueError("Expected 1106 dev IDs")
rev = run / "reversed_dev.jsonl"
rev.write_text("\n".join(reversed(rows)) + "\n", encoding="utf-8")
cmd = [sys.executable, "-m", "src.evaluate", "--run-dir", str(run),
       "--split", "dev", "--predictions", str(rev)]
check = json.loads(subprocess.check_output(cmd))
saved = json.loads((run / "metrics_dev.json").read_text(encoding="utf-8-sig"))
for key in ("accuracy", "macro_f1", "weighted_f1", "span_macro_f1",
            "span_f1_positive", "positive_count", "sample_count"):
    if check[key] != saved[key]:
        raise ValueError(f"Mismatch {key}")
print("Rescore OK")
PY
```

Mỗi khối tạo `reversed_dev.jsonl` trong thư mục pilot. Chế độ `--predictions` dùng CPU, đọc dữ liệu đã xử lý, manifest tham chiếu, dự đoán và `resolved_config.json`, rồi in điểm ra màn hình. Tệp dự đoán gốc và tệp điểm được giữ nguyên.

## 5. Tinh chỉnh và đánh giá một lượt chính thức

Chọn cách chạy thủ công dưới đây hoặc [benchmark tự động](../README.md#benchmark). Không chạy lại vào thư mục đã có kết quả. Các lệnh dưới đây dùng ViSoBERT trên Windows PowerShell và Linux Bash. Với BamiBERT, thay `visobert` bằng `bamibert` trong **cả đường dẫn YAML và mọi đường dẫn đầu ra**.

**Bước 1.** Tinh chỉnh và kiểm tra checkpoint đã chọn trong `selection.json`. Lượt chính thức dùng thư mục `vihos`, tách biệt với `vihos-pilot`.

```text
python -m src.train --config configs/experiments/visobert/vihos.yaml --seed 42
```

**Bước 2.** Nạp lại checkpoint và chấm dev. Dừng nếu `span_macro_f1` lệch quá `1e-6` so với điểm đã chọn hoặc lệnh báo lỗi. Giữ log để kiểm tra.

```text
python -m src.evaluate --run-dir outputs/vihos/visobert/seed_42 --split dev
```

**Bước 3.** Khóa checkpoint sau khi dev khớp. Lệnh chạy thành công sẽ tạo `dev_lock.sha256.json` trong thư mục lượt chạy. Nếu khóa đã tồn tại hoặc lệnh báo lỗi, dừng và [kiểm tra trạng thái](../README.md#errors). Giữ nguyên khóa và các tệp đã khóa.

```text
python -m src.evaluate --run-dir outputs/vihos/visobert/seed_42 --lock-dev
```

**Bước 4.** Chỉ chấm test khi khóa hợp lệ. Chương trình kiểm tra lại khóa trước khi nạp mô hình.

```text
python -m src.evaluate --run-dir outputs/vihos/visobert/seed_42 --split test
```

Kết quả test nằm trong `metrics.json`, `predictions.jsonl` và `diagnostics.json`. Kiểm tra đủ 1.106 ID, trong đó 531 câu có span thật. Để [chấm lại trên CPU](../README.md#archive) từ dự đoán đã lưu, thêm `--predictions outputs/vihos/visobert/seed_42/predictions.jsonl` vào lệnh cuối. Cách này không nạp lại checkpoint.

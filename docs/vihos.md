# Kiểm chéo ViHOS trước khi chạy chính thức

Dùng nhánh `feature/trainer`. Chạy từng khối PowerShell từ thư mục gốc repo, trong cùng cửa sổ. Dừng và xem lỗi nếu lệnh trả mã khác 0. Ghi lại SHA để hai người dùng cùng bản. Xem [giao thức chấm](evaluation_protocol.md#7-giao-thức-vihos-cho-visobert-và-bamibert).

Nếu chưa có nhánh này trên máy, từ một bản clone có cây làm việc sạch, lấy nhánh bằng `git fetch origin` rồi `git switch --track origin/feature/trainer`. Nếu đã có nhánh, dùng `git switch feature/trainer` rồi `git pull --ff-only origin feature/trainer`.

## 1. Môi trường và 29 ca kiểm CPU

Với bản clone mới, dùng Python 3.12, tạo môi trường bằng `py -3.12 -m venv .venv` rồi cài PyTorch 2.15.0 có CUDA phù hợp driver trước khi cài requirements. Lệnh bên dưới giả định đã có môi trường này. Các ca CPU dùng dữ liệu tự soạn. Pilot mặc định dùng CUDA và fp16.

```powershell
git branch --show-current
git rev-parse HEAD
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements.txt
& $py -c "import torch, transformers, tokenizers, sentencepiece; print(torch.__version__, torch.cuda.is_available(), transformers.__version__, tokenizers.__version__, sentencepiece.__version__)"
& $py -m pytest tests/test_span.py -v
```

Đối chiếu Transformers 4.57.6, tokenizers 0.22.2, sentencepiece 0.2.3. F01–F07 kiểm F1, A01–A05 kiểm gộp logits và gradient, U01–U04 kiểm Unicode, G01–G04 kiểm nhãn, D01–D04 kiểm giải mã, V01–V05 kiểm ID, biên, câu sạch, độc lập với gold và chọn checkpoint.

## 2. Chuẩn bị dữ liệu và cấu hình riêng của Sơn

Lệnh tạo bản sao cấu hình trong `outputs/` để pipeline tải dữ liệu và ghi manifest cục bộ. Giữ nguyên manifest và cấu hình dữ liệu chung. Các split được chuẩn bị cùng lúc, bước train chỉ đọc JSONL train và dev.

```powershell
$work = 'outputs/vihos-setup'
New-Item -ItemType Directory -Path $work -Force | Out-Null
$source = Get-Content configs/datasets/vihos.yaml -Raw -Encoding UTF8
$local = $source.Replace('manifest_path: data/manifests/vihos.json', "manifest_path: $work/vihos.json")
if ($source -eq $local) { throw 'Check manifest_path before building' }
Set-Content "$work/vihos.yaml" -Value $local -Encoding UTF8
& $py -m src.data.build_datasets --config-dir $work --datasets vihos --output-manifest "$work/summary.json"
if ($LASTEXITCODE -ne 0) { throw 'Dataset build failed' }
$expected = Get-Content data/manifests/vihos.json -Raw -Encoding UTF8 | ConvertFrom-Json
$actual = Get-Content "$work/vihos.json" -Raw -Encoding UTF8 | ConvertFrom-Json
if ($actual.status -ne 'ready' -or $actual.dataset_fingerprint -ne $expected.dataset_fingerprint) { throw 'Fingerprint mismatch' }
```

BamiBERT đã có config. Sơn tạo bản ViSoBERT trên máy mình, chỉ thay tên model, checkpoint gốc và revision. Khối này không ghi đè nếu Sơn đã có tệp.

```powershell
$bami = 'configs/experiments/bamibert/vihos.yaml'
$viso = 'configs/experiments/visobert/vihos.yaml'
if (!(Test-Path -LiteralPath $viso)) {
    $yaml = Get-Content $bami -Raw -Encoding UTF8
    $yaml = $yaml.Replace('model: bamibert','model: visobert')
    $yaml = $yaml.Replace('Qualcomm-AI-Research/BamiBERT','uitnlp/visobert')
    $yaml = $yaml.Replace('57bc1340debbe4e348ec549047a763caebe4a977','80164d176be1df83c1c6ded102ae222efa10d6fb')
    Set-Content -LiteralPath $viso -Value $yaml -Encoding UTF8
}
Get-Content $viso -Encoding UTF8
```

## 3. Kiểm hai tokenizer trên 1.106 câu dev

```powershell
$env:VIHOS_INTEGRATION = '1'
& $py -m pytest tests/test_vihos_integration.py -v -s
Remove-Item Env:VIHOS_INTEGRATION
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

Chọn `$model = 'visobert'` cho Sơn hoặc `$model = 'bamibert'` cho Việt. Đổi biến và lặp lại khối này khi cần kiểm cả hai. Pilot dùng 80 dòng đầu train, một epoch và toàn bộ dev để bao gồm các ca biên. Không chấm test ở pilot. Nếu thư mục đích đã có, trainer dừng để bảo toàn kết quả. Hai lượt ViHOS dùng fp16 với hệ số nhân loss ban đầu 4.096 và tự điều chỉnh khi huấn luyện.

```powershell
$model = 'visobert'
$cfg = "configs/experiments/$model/vihos.yaml"
$run = "outputs/vihos-pilot/$model/seed_42"
& $py -m src.train --config $cfg --seed 42 --pilot
if ($LASTEXITCODE -ne 0) { throw 'Pilot failed' }
& $py -m src.evaluate --run-dir $run --split dev
if ($LASTEXITCODE -ne 0) { throw 'Reload or dev score mismatch' }
```

Đối chiếu `resolved_config.json` (revision, phiên bản, fingerprint, bộ đếm, GPU), `selection.json` (loss hữu hạn và điểm dev), `metrics_dev.json`, `diagnostics_dev.json` và `trace_dev.jsonl`. Lệnh chấm dev kiểm sai lệch với điểm đã chọn ở ngưỡng 1e-6. Các ID trong trace có token ID, offset, nhóm, BIO dự đoán và khoảng giải mã. Kiểm thêm câu sạch và câu nhiều span trong dự đoán. Gửi nhau SHA, lệnh, cấu hình và kết quả kiểm qua kênh nhóm. Giữ dữ liệu, log, dự đoán và checkpoint ngoài Git.

### Chấm độc lập từ tệp đã đảo dòng

```powershell
$rows = @(Get-Content "$run/predictions_dev.jsonl" -Encoding UTF8)
if ($rows.Count -ne 1106) { throw 'Expected 1106 dev IDs' }
[Array]::Reverse($rows)
$reversed = Join-Path (Resolve-Path $run).Path 'reversed_dev.jsonl'
[IO.File]::WriteAllLines($reversed, [string[]]$rows, [Text.UTF8Encoding]::new($false))
$result = & $py -m src.evaluate --run-dir $run --split dev --predictions $reversed
if ($LASTEXITCODE -ne 0) { throw 'Rescore failed' }
$check = ($result -join [Environment]::NewLine) | ConvertFrom-Json
$saved = Get-Content "$run/metrics_dev.json" -Raw -Encoding UTF8 | ConvertFrom-Json
foreach ($k in 'accuracy','macro_f1','weighted_f1','span_macro_f1','span_f1_positive','positive_count','sample_count') {
    if ($check.$k -ne $saved.$k) { throw "Mismatch $k" }
}
Write-Output 'Rescore OK'
```

Chế độ `--predictions` dùng CPU và chỉ cần dữ liệu, tệp dự đoán, `resolved_config.json` cùng môi trường đã cài thư viện. Điểm được in ra màn hình, không ghi đè tệp.

## 5. Chạy chính thức sau khi hai bên kiểm chéo

Chỉ thực hiện sau khi xác nhận pilot và đã đối chiếu hai config. Chạy từng lệnh riêng. Kiểm `selection.json` và chấm lại dev trước khi khóa checkpoint. Chỉ chạy lệnh cuối khi checkpoint đã khóa.

```powershell
$run = "outputs/vihos/$model/seed_42"
& $py -m src.train --config $cfg --seed 42
```

```powershell
& $py -m src.evaluate --run-dir $run --split dev
```

```powershell
& $py -m src.evaluate --run-dir $run --split test
```

Kết quả test nằm trong `metrics.json`, `predictions.jsonl` và `diagnostics.json`. Đủ 1.106 ID, 531 câu có span. Để kiểm độc lập, dùng `--split test --predictions "$run/predictions.jsonl"`.

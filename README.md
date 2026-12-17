# CS221.R11 · Tái lập ViSoBERT và so sánh với BamiBERT

**Nhóm 16 · Lớp CS221.R11**

**Giảng viên hướng dẫn** Nguyễn Thị Quý

**GitHub của nhóm** — <https://github.com/VietNguyen-21/CS221>

Nhóm tái lập năm tác vụ trong [bài báo ViSoBERT tại EMNLP 2023](https://aclanthology.org/2023.emnlp-main.315/), bổ sung bài toán phát hiện bình luận độc hại trên UIT-ViCTSD và so sánh hai mô hình trên cùng sáu bộ dữ liệu. Mỗi mô hình chạy một lần trên mỗi bộ với seed 42, tổng cộng 12 lượt.

[Dữ liệu và nhãn](https://github.com/VietNguyen-21/CS221/blob/main/data/README.md) · [Kết quả test](https://github.com/VietNguyen-21/CS221/blob/main/results/summary.csv) · [Biểu đồ](https://github.com/VietNguyen-21/CS221/tree/main/results/figures) · [Thư mục slide](https://github.com/VietNguyen-21/CS221/tree/main/docs/slides)

## Thành viên và phạm vi thực nghiệm

Mỗi hàng dưới đây tương ứng với ba lượt chạy trong [bảng nguồn kết quả](https://github.com/VietNguyen-21/CS221/blob/main/results/sources.csv).

| MSSV | Họ và tên | Mô hình | Bộ dữ liệu |
|---|---|---|---|
| 24521525 | Đỗ Thành Sơn | ViSoBERT | UIT-ViHSD, ViHOS, UIT-ViCTSD |
| 24522001 | Nguyễn Quốc Việt | BamiBERT | UIT-VSMEC, ViSpamReviews, ViHOS |
| 24521424 | Đào Minh Quân | BamiBERT | SA-VLSP2016, UIT-ViHSD, UIT-ViCTSD |
| 24521625 | Nguyễn Duy Thành | ViSoBERT | UIT-VSMEC, SA-VLSP2016, ViSpamReviews |

Thư mục slide hiện chưa có bản trình chiếu. Để hỏi về quyền đọc kho mã hoặc các gói kết quả riêng, liên hệ [chủ kho mã](https://github.com/VietNguyen-21) qua kênh liên lạc của lớp.

## Chọn cách sử dụng

| Bạn muốn làm gì? | Cần chuẩn bị | Bắt đầu ở đâu? |
|---|---|---|
| Xem điểm và biểu đồ ngay trên GitHub | Quyền đọc kho mã | [Bảng kết quả](#scores) |
| A. Kiểm tra các tệp kết quả đã công bố | Windows, Linux hoặc macOS, Python và PyYAML. Không cần GPU, dữ liệu gốc hay ZIP riêng | [Tải mã](#start) → [Luồng A](#verify) |
| B. Tự huấn luyện và đánh giá cả hai mô hình | Windows hoặc Linux, một GPU NVIDIA dùng CUDA, quyền tải dữ liệu và mô hình | [Tải mã](#start) → [Luồng B](#train) → [Đối chiếu](#compare) |

<a id="start"></a>
## 1. Tải mã và xác định thư mục làm việc

### 1.1. Cài công cụ

Dùng Python 3.12 bản 64 bit. Nếu chỉ xem bảng và biểu đồ trên GitHub, bỏ qua phần cài đặt. Các lệnh trong cùng một khối chạy lần lượt từ trên xuống. Chỉ sao chép nội dung khối phù hợp với máy bạn. Khi có lỗi, dừng ở lệnh đó và xem [mục xử lý lỗi](#errors).

**Windows 10/11 · PowerShell**

1. Cài [Git for Windows](https://git-scm.com/download/win) với tùy chọn dùng Git từ dòng lệnh.
2. Trên [trang Python 3.12.10](https://www.python.org/downloads/release/python-31210/), chọn **Windows installer (64-bit)**. Bật **Add python.exe to PATH**, giữ Python Launcher và pip, sau đó chọn **Install Now**.
3. Đóng cửa sổ terminal cũ. Mở Start → PowerShell, chạy từng lệnh sau.

```powershell
git --version
py -3.12 --version
Set-Location $HOME
```

**Linux · Bash** (ví dụ Ubuntu 24.04)

```bash
sudo apt update
sudo apt install git python3.12 python3.12-venv
git --version
python3.12 --version
cd "$HOME"
```

Với bản phân phối khác, dùng trình quản lý gói tương ứng để cài Git, Python 3.12 và mô-đun venv. Xem [hướng dẫn cài Git](https://git-scm.com/download/linux) và [Python trên Unix](https://docs.python.org/3.12/using/unix.html).

**macOS · Terminal, zsh** (luồng A)

Chạy `xcode-select --install` nếu chưa có Git và hoàn tất hộp thoại cài công cụ. Cài gói **macOS 64-bit universal2 installer** từ [Python 3.12.10](https://www.python.org/downloads/release/python-31210/). Mở lại Terminal.

```zsh
git --version
python3.12 --version
cd "$HOME"
```

Bạn cần thấy phiên bản Git và `Python 3.12.x`. Chưa thấy phiên bản thì kiểm tra lại cài đặt trước khi tải mã.

### 1.2. Tải mã nguồn một lần

Mở [trang dự án](https://github.com/VietNguyen-21/CS221) trong trình duyệt. Nếu kho ở chế độ riêng tư, đăng nhập đúng tài khoản và nhận lời mời của nhóm trước. Khi Git hỏi xác thực, dùng trình quản lý thông tin đăng nhập hoặc làm theo [hướng dẫn HTTPS của GitHub](https://docs.github.com/en/get-started/git-basics/about-remote-repositories). Tránh ghi token trong URL hoặc README.

**Dùng chung cho ba hệ điều hành**

```text
git --version
git clone --branch main https://github.com/VietNguyen-21/CS221.git
cd CS221
git rev-parse HEAD
```

Bản mã dùng để soạn hướng dẫn là [4fe443d](https://github.com/VietNguyen-21/CS221/tree/4fe443dbe644e1563aff040a382709ede867a31c). Chạy các lệnh tiếp theo từ thư mục chứa `requirements.txt`. Nếu đã tải mã, mở thư mục đó và kiểm tra phiên bản trước khi tiếp tục.

| Đường dẫn | Bạn sẽ tìm thấy gì? |
|---|---|
| [configs/](https://github.com/VietNguyen-21/CS221/tree/main/configs) | Nguồn dữ liệu, nhãn, mô hình, phiên bản trọng số và tham số huấn luyện |
| [data/](https://github.com/VietNguyen-21/CS221/tree/main/data) | Ví dụ và danh sách mã băm tham chiếu. Dữ liệu đầy đủ cần chuẩn bị ở B2 |
| [src/](https://github.com/VietNguyen-21/CS221/tree/main/src), [scripts/](https://github.com/VietNguyen-21/CS221/tree/main/scripts), [tests/](https://github.com/VietNguyen-21/CS221/tree/main/tests) | Mã xử lý, lệnh chạy thực nghiệm và bộ kiểm thử |
| [results/](https://github.com/VietNguyen-21/CS221/tree/main/results) | Bảng và hình đã khóa SHA-256. Giữ nguyên khi chạy lại |
| `outputs/` | Nơi lưu trọng số, dự đoán và điểm do máy bạn tạo |

Nếu mở cửa sổ mới, quay về thư mục dự án bằng `Set-Location "$HOME\CS221"` (Windows) hoặc `cd "$HOME/CS221"` (Linux/macOS), rồi chạy lại dòng kích hoạt môi trường tương ứng ở A1 hoặc B1. Nếu bạn đã chọn chỗ lưu khác, thay đường dẫn cho phù hợp.

Kiểm tra bằng `git status --short`. Bản vừa tải sẽ không liệt kê thay đổi. Muốn tái hiện đúng bản mã bàn giao trong một thư mục khác, từ thư mục cha hãy chạy `git clone https://github.com/VietNguyen-21/CS221.git CS221-pinned`, `cd CS221-pinned` rồi `git switch --detach 4fe443dbe644e1563aff040a382709ede867a31c`. Giữ trang hướng dẫn này mở vì README ở commit cũ ngắn hơn.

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

Môi trường ảo tách thư viện của dự án khỏi Python hệ thống. Sau khi kích hoạt, chạy `python -c "import sys; print(sys.executable)"`. Đường dẫn cần chứa `.venv`. Nếu PowerShell chặn Activate.ps1, thay từ `python` đầu mỗi lệnh bằng `& .\.venv\Scripts\python.exe`. Trên Linux/macOS có thể dùng `.venv/bin/python`. Khi dùng đường dẫn trực tiếp, không cần kích hoạt.

### A2. Kiểm tra tệp trên cả ba hệ điều hành

Chạy từ gốc dự án. Lệnh đầu cài thư viện đọc YAML, lệnh thứ hai kiểm tra phụ thuộc và lệnh cuối xác minh bảng, hình và tệp hướng dẫn trong `results/`.

```text
python -m pip install PyYAML==6.0.4
python -m pip check
python -B -m scripts.verify_results --results results
```

**Dấu hiệu thành công** — `PASS: 10 files, 12 pairs, 24 sources`. Chương trình kiểm tra 10 tệp, 12 tổ hợp dữ liệu–mô hình và 24 nguồn dev/test. Lệnh này không tạo tệp mới hay chấm lại dự đoán.

Tiếp theo kiểm tra chính danh sách mã băm. SHA-256 là chuỗi nhận diện nội dung tệp. Chỉ một thay đổi xuống dòng cũng có thể làm mã này khác đi.

**Windows PowerShell**

```powershell
Get-FileHash -Algorithm SHA256 .\results\SHA256SUMS.txt | Format-List
```

**Linux Bash**

```bash
sha256sum results/SHA256SUMS.txt
(cd results && sha256sum -c SHA256SUMS.txt)
```

**macOS zsh**

```zsh
shasum -a 256 results/SHA256SUMS.txt
(cd results && shasum -a 256 -c SHA256SUMS.txt)
```

Đối chiếu mã của `SHA256SUMS.txt` với bản bàn giao [4fe443d](https://github.com/VietNguyen-21/CS221/tree/4fe443dbe644e1563aff040a382709ede867a31c/results). Không phân biệt chữ hoa và thường.

```text
f63e748a0a8c047765f5c77a667836dc2e3b921b8cbc8514085f153b17105016
```

Nếu khác, kiểm tra phiên bản, `.gitattributes` và các tệp thiếu trước khi đọc số liệu. Không mở rồi lưu CSV bằng Excel hoặc tự tạo lại danh sách mã băm để bỏ qua lỗi.

<a id="scores"></a>
### A3. Đọc điểm test

Điểm dưới đây lấy từ [summary.csv](https://github.com/VietNguyen-21/CS221/blob/main/results/summary.csv), cột `primary_score` nhân 100, làm tròn hai chữ số. Mỗi hàng so sánh hai mô hình trên cùng tập test.

| Bộ dữ liệu | Tác vụ | Chỉ số chính | ViSoBERT (%) | BamiBERT (%) |
|---|---|---|---:|---:|
| UIT-VSMEC | Nhận diện cảm xúc | Macro-F1 | 62,61 | 60,89 |
| UIT-ViHSD | Phát hiện ngôn từ thù ghét | Macro-F1 | 67,63 | 65,59 |
| SA-VLSP2016 | Phân tích sắc thái | Macro-F1 | 74,97 | 76,08 |
| ViSpamReviews | Phân loại đánh giá spam | Macro-F1 | 79,89 | 80,59 |
| ViHOS | Xác định đoạn văn bản xúc phạm | Span Macro-F1 | 82,86 | 82,19 |
| UIT-ViCTSD | Phát hiện bình luận độc hại | Macro-F1 | 76,13 | 72,44 |

Ví dụ, trên UIT-ViCTSD, ViSoBERT cao hơn BamiBERT **3,68 điểm phần trăm**. Hãy trừ hai điểm gốc trước khi nhân 100 và làm tròn. Với ViHOS, dùng `span_macro_f1` theo bình luận, tránh nhầm với `macro_f1` theo nhãn ký tự.

Xem [dev.csv](https://github.com/VietNguyen-21/CS221/blob/main/results/dev.csv) để biết nhóm chọn mô hình ở epoch nào và [hướng dẫn đọc kết quả](https://github.com/VietNguyen-21/CS221/blob/main/results/README.md) để tra nguồn, lỗi từng lớp và các trường hợp hai mô hình dự đoán khác nhau. **Bạn có thể dừng tại đây nếu chỉ cần kiểm tra kết quả công bố.**

### A4. Tùy chọn cho người có tệp thực nghiệm riêng

<details>
<summary>Dựng lại bảng từ ZIP hoặc chấm lại dự đoán trên CPU</summary>

Hai thao tác này phục vụ kiểm tra sâu. Người tự chạy từ dữ liệu nguồn có thể sang thẳng B1.

**Dựng lại bảng gốc**

1. Xin bốn gói từ các thành viên ở đầu trang cùng danh sách SHA-256 riêng. Đặt mỗi ZIP vào một thư mục theo người gửi. Sơn và Thành cùng dùng tên `KetQua_ViSoBERT.zip`, Việt và Quân cùng dùng tên `KetQua_BamiBERT.zip`. Chọn đợt AdamW Fused của Quân.
2. Mở [sources.csv](https://github.com/VietNguyen-21/CS221/blob/main/results/sources.csv), lọc theo `owner` rồi so sánh `zip_sha256`. Ví dụ dưới đây giả sử đã đặt gói của Sơn trong `archive/son/`. Thay đường dẫn khi kiểm ba gói còn lại.
3. Sau khi mã khớp, giải nén từng gói riêng. Chỉ chép các thư mục con từ `outputs/` theo cột `config_path`, `selection_path`, `metrics_path` và `prediction_path` vào `archive/outputs/`. Nếu có đường dẫn trùng, dừng và kiểm tra người gửi. Giữ bản gốc riêng.

| Hệ điều hành | Lệnh kiểm ZIP |
|---|---|
| Windows | `Get-FileHash -Algorithm SHA256 -LiteralPath .\archive\son\KetQua_ViSoBERT.zip` |
| Linux | `sha256sum archive/son/KetQua_ViSoBERT.zip` |
| macOS | `shasum -a 256 archive/son/KetQua_ViSoBERT.zip` |

Cần 12 thư mục dạng `archive/outputs/uit-vihsd/visobert/seed_42/`. Mỗi thư mục có sáu tệp gồm `resolved_config.json`, `selection.json`, `metrics_dev.json`, `predictions_dev.jsonl`, `metrics.json`, `predictions.jsonl`. Tổng cộng 72 tệp, không cần checkpoint. Chạy khi `scratch/rebuilt` chưa tồn tại.

```text
python -m scripts.summarize_results --runs archive/outputs --sources results/sources.csv --out scratch/rebuilt
```

Chương trình kiểm mã băm tệp nguồn và tổng hợp điểm đã lưu vào `scratch/rebuilt/dev.csv` và `scratch/rebuilt/summary.csv`. Đối chiếu theo khóa `dataset, model, seed` với A3.

**Tính lại điểm từ dự đoán**

Cần thêm tập nhãn chuẩn (gold) ở `data/processed/<dataset>/test.jsonl` từ B3 hoặc bản đã xử lý được phép chia sẻ. Nếu chỉ có môi trường A, hãy xin đúng tệp đã xử lý. Chọn lệnh theo tác vụ.

```text
python -m src.evaluate --run-dir archive/outputs/uit-vihsd/visobert/seed_42 --split test --predictions archive/outputs/uit-vihsd/visobert/seed_42/predictions.jsonl
python -m src.evaluate --run-dir archive/outputs/vihos/visobert/seed_42 --split test --predictions archive/outputs/vihos/visobert/seed_42/predictions.jsonl
```

Với dev, đổi đồng thời `--split test` thành `--split dev` và tên tệp thành `predictions_dev.jsonl`. Chương trình kiểm nhãn, mã băm và ID, rồi in JSON ra màn hình. So các chỉ số với tệp metrics tương ứng. Giữ `--predictions` để chạy trên CPU mà không ghi tệp. Nếu chỉ có bảng CSV công bố, bạn chỉ thực hiện được A1–A3.

</details>

<a id="train"></a>
## 3. Luồng B · Chạy lại từ dữ liệu nguồn

Đi theo thứ tự [môi trường](#gpu) → [dữ liệu](#data) → [chuẩn hóa](#build) → [kiểm tra](#plan) → [huấn luyện](#execute) → [tổng hợp](#summary). Dự án bắt đầu từ trọng số đã huấn luyện sẵn và tinh chỉnh cho từng tác vụ. Bạn không cần huấn luyện mô hình ngôn ngữ từ đầu.

<a id="gpu"></a>
### B1. Chuẩn bị môi trường GPU

**Điều kiện** — Máy Windows hoặc Linux 64 bit, một GPU NVIDIA có CUDA và hỗ trợ FP16, Internet để tải thư viện, dữ liệu và trọng số. Giữ đủ dung lượng cho bộ nhớ đệm mô hình, checkpoint tạm trong lúc huấn luyện và 12 checkpoint đã chọn. Nhóm đã nạp lại mô hình trên RTX 4060 Laptop. Dung lượng tối thiểu và thời gian chạy đủ 12 lượt chưa được đo thống nhất. Quy trình chính thức dùng AdamW Fused trên CUDA. Trên macOS hoặc máy chỉ có CPU, dùng luồng A hoặc chuyển luồng B sang máy NVIDIA.

**1. Kiểm tra trình điều khiển.** Mở terminal ở gốc dự án. Nếu đang kích hoạt môi trường A, chạy `deactivate`. Chạy `nvidia-smi`. Kiểm tra tên GPU, số thứ tự và bộ nhớ trống. Nếu lệnh không nhận thiết bị, cài [trình điều khiển NVIDIA](https://www.nvidia.com/Download/index.aspx), khởi động lại rồi kiểm tra lại. Giá trị CUDA ở đây phản ánh khả năng của driver. Bước 3 sẽ kiểm tra trực tiếp bằng Torch.

**2. Tạo môi trường riêng và chọn GPU.** Ví dụ chọn GPU số 0. Nếu máy dùng GPU khác, thay 0 bằng số thứ tự từ `nvidia-smi`. Khi mở lại terminal, chỉ kích hoạt và đặt biến môi trường, bỏ qua dòng tạo venv.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv-gpu
.\.venv-gpu\Scripts\Activate.ps1
$env:CUDA_VISIBLE_DEVICES = "0"
```

**Linux Bash**

```bash
python3.12 -m venv .venv-gpu
source .venv-gpu/bin/activate
export CUDA_VISIBLE_DEVICES=0
```

Nếu bị chặn kích hoạt, dùng đường dẫn Python trực tiếp như A1, đổi `.venv` thành `.venv-gpu`.

**3. Cài thư viện và kiểm tra thiết bị** (Windows và Linux)

Môi trường tham chiếu của Sơn và Việt dùng Python 3.12.10, Torch 2.15.0+cu132 và Transformers 4.57.6. [Kho gói cu132](https://download.pytorch.org/whl/cu132/torch/) có bản CPython 3.12 cho Windows x64 và Linux x86-64. Đối chiếu [hướng dẫn PyTorch](https://pytorch.org/get-started/locally/) với máy trước khi cài. Cài Torch trước để chọn đúng bản CUDA.

```text
python -c "import sys; print(sys.executable, sys.version)"
python -m pip install --upgrade pip
python -m pip install "torch==2.15.0+cu132" --index-url https://download.pytorch.org/whl/cu132
python -m pip install -r requirements.txt
python -m pip check
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())"
```

Dòng đầu cần trỏ vào `.venv-gpu`. Mong đợi `No broken requirements found.` và `2.15.0+cu132 13.2 True 1`. Nếu thấy `False`, `None` hoặc số GPU khác 1, dừng ở đây. Không đổi sang bản CPU để chạy benchmark.

| Thư viện trong [requirements.txt](https://github.com/VietNguyen-21/CS221/blob/main/requirements.txt) | Công dụng |
|---|---|
| torch, transformers, accelerate | Tính toán trên GPU, tải mô hình và quản lý huấn luyện |
| tokenizers, sentencepiece, protobuf | Đọc bộ tách từ và mã hóa văn bản thành token |
| pandas, requests, PyYAML | Xử lý bảng, tải nguồn và đọc cấu hình |
| scikit-learn, pytest | Chia tập, hỗ trợ đánh giá và kiểm thử mã |

**4. Kiểm tra mã trước khi chạy lâu**

```text
python -m pytest -q
```

Đọc tổng kết cuối màn hình. Nếu có `failed` hoặc `error`, giữ thông báo và kiểm tra môi trường trước khi tiếp tục. Bộ kiểm thử không thay thế việc kiểm tra dữ liệu thật ở B4.

<a id="data"></a>

### B2. Lấy sáu bộ dữ liệu

Đặt tệp thô trong `data/raw/<tên bộ dữ liệu>/`. Các tên dưới đây trùng với [cấu hình dữ liệu](https://github.com/VietNguyen-21/CS221/tree/main/configs/datasets). Mở liên kết nguồn để xem điều khoản trước khi tải.

| Tên thư mục và nguồn | Tệp cần có | Cách chuẩn bị |
|---|---|---|
| [uit-vihsd](https://huggingface.co/datasets/uitnlp/vihsd) | `train.csv`, `dev.csv`, `test.csv` | Xin quyền và tải thủ công trước B3 |
| [uit-vsmec](https://huggingface.co/datasets/ura-hcmut/UIT-VSMEC) | `train.csv`, `validation.csv`, `test.csv` | Tải qua B3 |
| [sa-vlsp2016](https://huggingface.co/datasets/ura-hcmut/vlsp2016) | `vlsp2016_train.csv`, `vlsp2016_test.csv` | B3 tách 510 mẫu dev từ train theo danh sách cố định |
| [vispamreviews](https://github.com/sonlam1102/vispamdetection) | `train.csv`, `dev.csv`, `test.csv` | Tải qua B3 |
| [vihos](https://huggingface.co/datasets/phusroyal/ViHOS) | `train.csv`, `dev.csv`, `test.csv` | B3 giữ vị trí ký tự gốc |
| [uit-victsd](https://huggingface.co/datasets/tarudesu/ViCTSD) | `ViCTSD_train.csv`, `ViCTSD_valid.csv`, `ViCTSD_test.csv` | B3 dùng nhãn Toxicity |

**1. Chuẩn bị UIT-ViHSD trước.** Đây là bộ duy nhất trình tải yêu cầu CSV có sẵn trên máy.

- [Tạo tài khoản Hugging Face](https://huggingface.co/join) nếu cần, đăng nhập và vào [UIT-ViHSD](https://huggingface.co/datasets/uitnlp/vihsd). Đọc điều kiện, thực hiện yêu cầu cấp quyền trên trang và đợi đến khi tài khoản xem được tệp.
- Mở [Files and versions](https://huggingface.co/datasets/uitnlp/vihsd/tree/main). Tải từng tệp `train.csv`, `dev.csv`, `test.csv` bằng nút tải. Giữ nguyên nội dung và thứ tự dòng.
- Tạo thư mục đích bằng lệnh dưới đây, rồi dùng File Explorer hoặc trình quản lý tệp chép ba tệp vừa tải vào đó. Bật hiển thị phần mở rộng để phát hiện tên dạng `train.csv.csv` hoặc `train (1).csv`.

**Windows PowerShell**

```powershell
New-Item -ItemType Directory -Force -Path .\data\raw\uit-vihsd
```

**Linux Bash**

```bash
mkdir -p data/raw/uit-vihsd
```

**2. Kiểm tra vị trí trước khi chạy B3** (Windows và Linux)

```text
python -c "from pathlib import Path; p=Path('data/raw/uit-vihsd'); print([(f.name, f.stat().st_size) for f in sorted(p.glob('*.csv'))])"
```

Phải thấy đủ ba tên trên với kích thước lớn hơn 0. Mở bằng trình đọc văn bản nếu cần kiểm tra tiêu đề. Trang đăng nhập HTML lưu nhầm đuôi CSV sẽ không có cột đúng. Năm bộ còn lại có URL trong từng YAML. Nếu tải thủ công, dùng đúng `split_urls` hoặc `archive_url` trong YAML, với ViSpamReviews lấy ba CSV bên trong `dataset/` của [ZIP nguồn](https://raw.githubusercontent.com/sonlam1102/vispamdetection/main/dataset/vispamdetection_dataset.zip). Tệp ZIP này chứa dữ liệu, khác với bốn gói kết quả A4.

**3. Đối chiếu định dạng đầu vào và số mẫu sau xử lý**

| Cấu hình | Cột văn bản / nhãn gốc | Nhãn sau xử lý | Train / dev / test |
|---|---|---|---:|
| [UIT-ViHSD](https://github.com/VietNguyen-21/CS221/blob/main/configs/datasets/uit-vihsd.yaml) | `free_text` / `label_id` | 0 CLEAN, 1 OFFENSIVE, 2 HATE | 24.046 / 2.672 / 6.680 |
| [UIT-VSMEC](https://github.com/VietNguyen-21/CS221/blob/main/configs/datasets/uit-vsmec.yaml) | `Sentence` / `Emotion` | Anger, Disgust, Enjoyment, Fear, Other, Sadness, Surprise | 5.548 / 686 / 693 |
| [SA-VLSP2016](https://github.com/VietNguyen-21/CS221/blob/main/configs/datasets/sa-vlsp2016.yaml) | `Data` / `Class` | negative → NEG, neutral → NEU, positive → POS | 4.590 / 510 / 1.050 |
| [ViSpamReviews](https://github.com/VietNguyen-21/CS221/blob/main/configs/datasets/vispamreviews.yaml) | `Comment` / `SpamLabel` | NO-SPAM, SPAM-1, SPAM-2, SPAM-3 | 14.306 / 1.590 / 3.974 |
| [ViHOS](https://github.com/VietNguyen-21/CS221/blob/main/configs/datasets/vihos.yaml) | `content` / `index_spans` | Vị trí ký tự, mô hình dùng O, B-T, I-T | 8.844 / 1.106 / 1.106 |
| [UIT-ViCTSD](https://github.com/VietNguyen-21/CS221/blob/main/configs/datasets/uit-victsd.yaml) | `Comment` / `Toxicity` | 0 NON_TOXIC, 1 TOXIC | 7.000 / 2.000 / 1.000 |

UIT-ViHSD ban đầu có 24.048 dòng train, chương trình loại hai dòng trống. SA-VLSP2016 ban đầu có 5.100 mẫu train, chương trình chia theo tỷ lệ nhãn với seed 42 rồi đối chiếu [ID dev](https://github.com/VietNguyen-21/CS221/blob/main/data/manifests/sa-vlsp2016_dev_ids.json). Các tập còn lại dùng số mẫu như bảng. Không tự lọc thêm, xáo trộn hay tách lại dữ liệu.

<a id="build"></a>

### B3. Chuẩn hóa và kiểm tra dữ liệu

**Chọn đúng một lệnh** trong bản sao sạch. Nếu đã đặt UIT-ViHSD và cần tải các bộ còn lại, chạy

```text
python -m src.data.build_datasets
```

Nếu đã có tất cả CSV ở B2, dùng lệnh sau để xử lý ngoại tuyến

```text
python -m src.data.build_datasets --no-download
```

Dòng thành công bắt đầu bằng `Processed 6/6 ready datasets`. Mở `data/processed/_manifests/all_six.json` và đối chiếu `ready_count`, `total_count`, `status` và `split_counts` với bảng B2. Nếu thấy `pending_manual_download`, xử lý nguồn thiếu trước khi chạy tiếp. Dùng thư mục mới cho lần dựng mới vì chương trình bảo vệ các tệp đầu ra. Để thử riêng trong bản sao khác, có thể chọn `--paper-only` cho năm bộ gốc hoặc `--datasets uit-victsd` cho một bộ.

Kiểm tra đủ 6/6 bộ sẵn sàng và đối chiếu 18 mã băm với [bản tham chiếu](https://github.com/VietNguyen-21/CS221/tree/main/data/manifests). Mỗi bộ có ba tệp JSONL trong `data/processed/<dataset>/`. Dùng `train` để học, `dev` để chọn mô hình và `test` để chấm sau khi khóa lựa chọn.

**Ví dụ phân loại** — Mỗi dòng là một đối tượng JSON. So sánh [đầu vào UIT-VSMEC](https://github.com/VietNguyen-21/CS221/blob/main/data/examples/uit-vsmec/dev.jsonl) với [dự đoán mẫu](https://github.com/VietNguyen-21/CS221/blob/main/data/examples/uit-vsmec/sample_predictions.jsonl) qua cùng `sample_id`.

```json
{"sample_id":"uit-vsmec_dev_000002","text":"bị từ chối rồi","label":"Sadness"}
```

```json
{"sample_id":"uit-vsmec_dev_000002","predicted_label":"Sadness"}
```

**Ví dụ ViHOS** — JSONL là văn bản UTF-8, mỗi dòng chứa một đối tượng JSON độc lập. Ví dụ giả lập dưới đây đánh dấu chữ “xấu” trong “rất xấu”. Ký tự đầu tiên có chỉ số 0. Đoạn `[4, 7)` gồm các vị trí 4, 5, 6. Dấu ngoặc tròn cho biết vị trí 7 nằm ngoài đoạn.

```json
{"sample_id":"vihos_dev_000001","text":"rất xấu","index_spans":[4,5,6],"char_spans":[[4,7]]}
```

Dự đoán đúng đoạn trên có dạng

```json
{"sample_id":"vihos_dev_000001","predicted_char_spans":[[4,7]]}
```

Dùng `[]` khi không có đoạn. Giữ nguyên khoảng trắng, dấu và chữ hoa vì thay đổi văn bản có thể làm lệch vị trí. Nhãn BIO lần lượt mô tả bắt đầu vùng (B-T), bên trong vùng (I-T) và bên ngoài (O). Xem [quy tắc ViHOS](https://github.com/VietNguyen-21/CS221/blob/main/docs/vihos.md).

<a id="plan"></a>

### B4. Kiểm tra cấu hình và lập kế hoạch

Đối chiếu phiên bản [ViSoBERT](https://huggingface.co/uitnlp/visobert) và [BamiBERT](https://huggingface.co/Qualcomm-AI-Research/BamiBERT) với trường `revision` trong [YAML thực nghiệm](https://github.com/VietNguyen-21/CS221/tree/main/configs/experiments). Cấu hình chính dùng seed 42, 10 epoch, tối đa 128 token, FP16, batch 8, tích lũy gradient 5 bước, tốc độ học 2e-5 và epsilon 1e-8.

Ví dụ mở [cấu hình ViSoBERT trên UIT-ViHSD](https://github.com/VietNguyen-21/CS221/blob/main/configs/experiments/visobert/uit-vihsd.yaml). Ba trường `train_file`, `dev_file`, `test_file` phải trỏ vào dữ liệu vừa tạo. Một epoch là một lượt đi qua tập train. Tích lũy 5 lần, mỗi lần 8 mẫu, cho batch hiệu dụng tối đa 40 mẫu trên một GPU. Hai tệp uit-vsmec-pilot.yaml chỉ dùng để chạy thử, không thuộc 12 lượt chính thức.

Mở hai trang trọng số cố định [ViSoBERT 80164d1](https://huggingface.co/uitnlp/visobert/tree/80164d176be1df83c1c6ded102ae222efa10d6fb) và [BamiBERT 57bc134](https://huggingface.co/Qualcomm-AI-Research/BamiBERT/tree/57bc1340debbe4e348ec549047a763caebe4a977). Trình huấn luyện tải mô hình và tokenizer theo YAML vào bộ nhớ đệm Hugging Face lần đầu. Giữ kết nối mạng và mở shell mới nếu trước đó đã đặt `HF_HUB_OFFLINE=1`.

```text
python -m scripts.run_benchmark --dry-run
```

Lệnh đọc lại ba tập của từng bộ và tính mã băm từ nội dung JSONL theo [hàm fingerprint](https://github.com/VietNguyen-21/CS221/blob/main/src/data/hashing.py). Cả 12 khối đều phải có `bad/missing splits: []`. Mỗi bộ xuất hiện hai lần vì dùng cho hai mô hình. Với máy mới, tìm dòng `NEW bad/missing splits: []` và cuối cùng `CUDA single device: True execute: False`. Mã thoát 0 ở bước này chỉ có nghĩa là đã lập xong kế hoạch.

Kiểm tra 12 lượt chính thức, các tập thiếu hoặc sai và trạng thái CUDA. Lệnh này chỉ lập kế hoạch. `NEW` là lượt mới, `COMPLETE` sẽ được bỏ qua, `CONFLICT` cần kiểm tra đầu ra cũ trước khi tiếp tục.

<a id="execute"></a>
### B5. Chọn một cách chạy

Từ bước này, lệnh thực sự sử dụng GPU và ghi tệp. Nếu lệnh thất bại, lưu thông báo lỗi cùng tên lượt chạy. Để xem mã thoát, gõ ngay `$LASTEXITCODE` trên PowerShell hoặc `echo $?` trên Bash. Mã 0 là hoàn thành, mã 2 thường báo sai đối số, mã 1 thường liên quan dữ liệu hoặc môi trường.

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

Lệnh đầu đánh giá sau mỗi epoch, chọn điểm dev cao nhất và ưu tiên epoch sớm hơn nếu bằng điểm. Lệnh thứ hai nạp lại checkpoint để đối chiếu điểm chọn. Lệnh thứ ba tạo `dev_lock.sha256.json` từ cấu hình, lựa chọn, điểm, dự đoán dev và checkpoint. Có thể lưu mã băm của khóa ở nơi độc lập trước khi chấm test để ghi nhận thời điểm. Lệnh cuối kiểm khóa rồi mới đánh giá trên test. Không tạo khóa hồi tố cho lượt đã có kết quả test.

Nếu chỉ chạy một lượt, mở `outputs/uit-vihsd/visobert/seed_42/metrics.json` và xem `macro_f1`. Muốn kiểm tra lượt đó khi đã có kết quả, dùng `--predictions` như A4 và thay `archive/outputs/` bằng `outputs/`. Đừng chạy lại lệnh ghi kết quả vào cùng chỗ.

<a id="summary"></a>
### B6. Tổng hợp 12 lượt mới

Sau khi chạy đủ 12 lượt, chọn một thư mục đích chưa tồn tại.

```text
python -m scripts.summarize_results --runs outputs --new-runs --out scratch/new-results
```

Khi thấy `Wrote 12 dev and 12 test rows`, mở `scratch/new-results/dev.csv` và `scratch/new-results/summary.csv`. Đối chiếu theo bộ dữ liệu, mô hình, seed và chỉ số chính với [bảng ở A3](#scores). Giữ riêng các bảng mới.

<a id="compare"></a>
## 4. Đánh giá và giới hạn tái lập

### 4.1. Đọc chỉ số

| Chỉ số | Cách đọc |
|---|---|
| Accuracy | Tỷ lệ mẫu đúng. Đúng 90 trong 100 mẫu cho 90%. |
| F1 của một lớp | `2 × TP / (2 × TP + FP + FN)`. TP là số dự đoán đúng lớp đó, FP là số báo nhầm và FN là số bỏ sót. |
| Macro-F1 | Trung bình F1 các lớp với trọng số bằng nhau. Hai lớp có F1 là 0,9 và 0,5 cho Macro-F1 bằng 0,7. |
| Weighted-F1 | Trung bình F1 theo số mẫu thật mỗi lớp. Với tỷ lệ 80% và 20% ở ví dụ trên, điểm là 0,82. |
| Span Macro-F1 | ViHOS tính F1 trên tập vị trí ký tự của từng bình luận rồi lấy trung bình. Đúng 2 trong 3 ký tự thật với 2 ký tự dự đoán cho `2 × 2 / (3 + 2) = 0,8`. Hai tập rỗng cho 1. |

Với ViHOS, `span_f1_positive` chỉ tính trên bình luận có vùng thật. Accuracy, Weighted-F1 và Macro-F1 thông thường của bộ này chấm BIO theo từng ký tự. Khi so hai lần chạy, luôn kiểm tra cùng `split`, `n`, `primary_unit` và `primary_metric`.

[Phân tích theo lớp](https://github.com/VietNguyen-21/CS221/blob/main/results/class_counts.csv) cho biết mô hình nhầm sang đâu (`fn_to`) và nhầm từ đâu (`fp_from`). [Bảng ghép cặp](https://github.com/VietNguyen-21/CS221/blob/main/results/paired_counts.csv) cho biết số mẫu chỉ một mô hình đúng. Không cộng dòng tổng với từng lớp. Trong từng lớp thật, chênh lệch Accuracy tương ứng chênh lệch Recall. Xem [sáu cặp](https://github.com/VietNguyen-21/CS221/blob/main/results/figures/01_pairs.png), [lớp HATE](https://github.com/VietNguyen-21/CS221/blob/main/results/figures/02_hate.png), [độc tính](https://github.com/VietNguyen-21/CS221/blob/main/results/figures/03_toxicity.png) và [bất đồng ViHSD](https://github.com/VietNguyen-21/CS221/blob/main/results/figures/04_disagreement.png). Đọc chiều phép trừ trên từng hình.

### 4.2. Đối chiếu ViSoBERT với bài báo

Bốn tác vụ dưới đây cùng báo cáo Macro-F1 theo lớp. Cột cuối lấy điểm nhóm trừ số đã làm tròn trong [bảng 4 của bài báo](https://aclanthology.org/2023.emnlp-main.315.pdf#page=6). Đây là so sánh mô tả vì có khác biệt về xử lý dữ liệu và cách chọn mô hình.

| Bộ dữ liệu | Bài báo (%) | Nhóm (%) | Chênh lệch (điểm phần trăm) |
|---|---:|---:|---:|
| UIT-VSMEC | 65,88 | 62,61 | −3,27 |
| UIT-ViHSD | 68,77 | 67,63 | −1,14 |
| SA-VLSP2016 | 77,75 | 74,97 | −2,78 |
| ViSpamReviews | 79,06 | 79,89 | +0,83 |

Với ViHOS, nhóm chưa xác nhận cách tính điểm trong bảng 4 tương đương cách chấm theo đoạn ký tự nên không tính chênh lệch. UIT-ViCTSD là phần mở rộng có tinh chỉnh riêng. Trong [sáu cặp của nhóm](#scores), ViSoBERT có điểm chính cao hơn trên bốn bộ. BamiBERT cao hơn trên SA-VLSP2016 và ViSpamReviews.

### 4.3. Nạp lại checkpoint trên dev để kiểm tra (tùy chọn)

Chỉ dùng khi có checkpoint đầy đủ và môi trường B1. Bước này kiểm tra một mô hình đã lưu, độc lập với việc huấn luyện ở B5. Ví dụ dưới đây dùng kết quả mới của ViSoBERT trên UIT-ViHSD. Với gói lưu trữ, kiểm tra SHA-256 trước rồi thay `outputs/` bằng `archive/outputs/` nếu đã giải nén cả checkpoint.

1. Kiểm tra `data/processed/uit-vihsd/dev.jsonl` đúng phiên bản và thư mục nguồn có `checkpoint/` chứa mô hình, tokenizer, cùng hai tệp `resolved_config.json`, `selection.json` ở cấp thư mục lượt chạy.
2. Dùng thư mục `scratch/run` chưa tồn tại. Chép đúng ba thành phần trên, giữ `metrics_dev.json` và `predictions_dev.jsonl` gốc ở nơi cũ để đối chiếu. Nếu tạo thư mục lỗi, dừng ngay.
3. Từ môi trường GPU đã kích hoạt, chạy khối tương ứng. Dùng shell mới sau khi kiểm tra để tải mô hình qua mạng trở lại.

**Windows PowerShell**

```powershell
$run = "outputs/uit-vihsd/visobert/seed_42"
New-Item -ItemType Directory -Path scratch/run -ErrorAction Stop
Copy-Item "$run/checkpoint" -Destination scratch/run -Recurse
Copy-Item "$run/resolved_config.json","$run/selection.json" -Destination scratch/run
Get-FileHash -Algorithm SHA256 scratch/run/selection.json
$env:HF_HUB_OFFLINE = "1"
python -B -m src.evaluate --run-dir scratch/run --split dev
```

**Linux Bash**

```bash
run="outputs/uit-vihsd/visobert/seed_42"
mkdir -p scratch
mkdir scratch/run &&
cp -R "$run/checkpoint" "$run/resolved_config.json" "$run/selection.json" scratch/run/ &&
sha256sum scratch/run/selection.json &&
HF_HUB_OFFLINE=1 python -B -m src.evaluate --run-dir scratch/run --split dev
```

Đối chiếu hai tệp mới trong `scratch/run/` với bản gốc. Ghép dự đoán theo `sample_id` và so mọi trường, gồm cả `predicted_char_spans` khi kiểm ViHOS. Số đếm phải trùng, sai số tuyệt đối từng điểm tối đa `1e-6`. Dừng tại dev. Nếu gặp `Reloaded dev Macro-F1 differs from selection`, chương trình có thể dừng trước khi ghi tệp. Giữ log, không tăng ngưỡng, đổi batch để lấy kết quả khớp hoặc tiếp tục chấm test.

### 4.4. Phạm vi đã kiểm tra

| Phép kiểm | Kết quả và giới hạn |
|---|---|
| Kiểm gói công bố | Đạt trên Windows trong môi trường mới Python 3.12.14 và PyYAML 6.0.4. |
| Chấm lại dự đoán có sẵn | Theo [biên bản kết quả](https://github.com/VietNguyen-21/CS221/blob/main/results/README.md), 72/72 phép chấm CPU khớp khi thử ba thứ tự. Phép kiểm này không nạp mô hình. |
| Nạp lại dev | Windows, RTX 4060 Laptop, FP16, batch 8. Có 10/12 lượt khớp hoàn toàn. BamiBERT trên SA-VLSP2016 khác 1/510 dự đoán và trên UIT-ViHSD khác 2/2.672. Cả hai chưa đạt ngưỡng. Giữ điểm gốc trong [dev.csv](https://github.com/VietNguyen-21/CS221/blob/main/results/dev.csv). |
| Cài mới đầy đủ và chạy 12 lượt | Chưa xác minh toàn bộ từ bản tải sạch. Chưa kiểm trực tiếp trên Linux hoặc macOS. |

Nhóm đã xem điểm test cũ trước khi thay cả ba lượt BamiBERT của Quân bằng AdamW Fused và giữ cả ba kết quả mới, kể cả khi giảm. Chưa có tập test độc lập mới. Ba lượt này thiếu mã băm trọng số cục bộ và bản ghi khác biệt mã nguồn lúc chạy. Chín lượt ngoài Sơn thiếu bằng chứng độc lập về thời điểm khóa dev.

UIT-ViHSD có 804 câu test trùng văn bản train và UIT-ViCTSD có 11 câu. Các lượt dùng GPU, Torch và trình huấn luyện khác nhau. Một seed chưa đủ để kết luận về độ ổn định, ý nghĩa thống kê hoặc tác động riêng của optimizer.

<a id="errors"></a>
## 5. Xử lý lỗi thường gặp

| Hiện tượng | Cách kiểm tra và xử lý |
|---|---|
| `Repository not found` hoặc 403 | Mở liên kết trong trình duyệt, kiểm tài khoản, lời mời GitHub hoặc quyền UIT-ViHSD. Với ViHSD, đăng nhập và tải thủ công theo B2. |
| `git`, `py` hoặc `python3.12` không được nhận diện | Mở terminal mới sau khi cài. Kiểm tra `Get-Command git,py` trên Windows hoặc `command -v git python3.12` trên Linux/macOS rồi quay lại 1.1. |
| PowerShell chặn `Activate.ps1` | Chạy trực tiếp `& .\.venv\Scripts\python.exe -m pip check` hoặc đổi sang `.venv-gpu`. Áp dụng cùng cách cho các lệnh Python tiếp theo. |
| `No module named src` hoặc `scripts` | Chạy `git rev-parse --show-toplevel`, chuyển đến thư mục được in ra. Dùng `python -m` như ví dụ. |
| Thiếu `yaml`, `torch` hoặc thư viện khác | Kiểm `python -m pip --version` và `python -c "import sys; print(sys.executable)"`. Cài lại theo A2 hoặc B1 trong đúng môi trường. |
| `No matching distribution found` | Kiểm tra Python 3.12 64 bit, hệ điều hành, kết nối và kho wheel ở B1. Nếu phiên bản không tương thích, lưu log và thông báo cho nhóm trước khi thay cấu hình. |
| `CUDA single device: False` hoặc hết VRAM | Xem `nvidia-smi`, chọn một GPU trống, đóng tác vụ GPU của mình nếu cần, chạy lại kiểm tra B1. Đổi batch hoặc FP16 sẽ làm khác giao thức. |
| `pending_manual_download`, `bad/missing splits` | Kiểm tên CSV, cột và bộ còn thiếu tại B2. So với mã băm gốc trong `data/manifests/`. Dựng lại trên bản sao sạch nếu đã có đầu ra dở. |
| `Fingerprint mismatch` hoặc SHA sai | Kiểm đúng phiên bản, thứ tự dòng, định dạng và nguồn tải. Giữ tệp lỗi để đối chiếu, không sửa mã băm tham chiếu. |
| `CONFLICT`, `FileExistsError` hoặc `Lock mismatch` | Giữ lượt cũ và log. Dùng thư mục đích mới khi tổng hợp hoặc bản sao sạch khi chạy lại. `COMPLETE` chỉ báo đã qua kiểm tra sơ bộ và sẽ được bỏ qua. |
| `Mismatched sample_id sets` hoặc sai nhãn | Kiểm việc ghép đúng bộ, đúng dev/test và đúng phiên bản dự đoán. Không tự đổi ID hoặc nhãn để vượt kiểm tra. |
| Điểm dev nạp lại khác lúc chọn | Dừng trước khi khóa hoặc chấm test. Xem mục 4.3 và lưu phiên bản GPU, Torch, Transformers cùng thông báo sai khác. |

Khi cần hỗ trợ, gửi nhóm hệ điều hành, mã commit từ `git rev-parse HEAD`, bước đang chạy, lệnh và phần lỗi đã ẩn thông tin cá nhân. Không gửi token, dữ liệu thô hoặc dự đoán riêng lên GitHub. Khi hoàn tất, chạy `deactivate` nếu đã kích hoạt venv. Lệnh này giữ nguyên tệp và môi trường để sử dụng lần sau.

## 6. Tài liệu tham khảo và trích dẫn

- Nguyen và cộng sự (2023), [ViSoBERT: A Pre-Trained Language Model for Vietnamese Social Media Text Processing](https://aclanthology.org/2023.emnlp-main.315/), EMNLP 2023. Có thể lấy BibTeX từ trang ACL Anthology.
- Thẻ mô hình và hướng dẫn sử dụng trọng số của [UIT NLP](https://huggingface.co/uitnlp/visobert) và [Qualcomm AI Research](https://huggingface.co/Qualcomm-AI-Research/BamiBERT).
- Khi sử dụng lại dữ liệu, mở từng nguồn ở [B2](#data), đọc điều khoản và trích dẫn công trình gốc tương ứng. Với SA-VLSP2016, xem thêm [nguồn VLSP](https://vlsp.org.vn/resources-vlsp2016). Không phân phối lại dữ liệu, dự đoán hoặc trọng số nếu chưa có quyền.
- Tài liệu dự án gồm [giao thức đánh giá](https://github.com/VietNguyen-21/CS221/blob/main/docs/evaluation_protocol.md), [ViHOS](https://github.com/VietNguyen-21/CS221/blob/main/docs/vihos.md), [UIT-ViCTSD](https://github.com/VietNguyen-21/CS221/blob/main/docs/uit-victsd.md) và [nguồn số liệu](https://github.com/VietNguyen-21/CS221/blob/main/results/sources.csv).

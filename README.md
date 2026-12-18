# CS221.R11 · Tái lập ViSoBERT và so sánh với BamiBERT

**Nhóm 16 · Lớp CS221.R11**

**Giảng viên hướng dẫn** — Nguyễn Thị Quý

**GitHub của nhóm** — <https://github.com/VietNguyen-21/CS221>

[Bài báo gốc](https://aclanthology.org/2023.emnlp-main.315/) · [Dữ liệu và nhãn](https://github.com/VietNguyen-21/CS221/blob/main/data/README.md) · [Kết quả test](https://github.com/VietNguyen-21/CS221/blob/main/results/summary.csv) · [Biểu đồ](https://github.com/VietNguyen-21/CS221/tree/main/results/figures) · [Thư mục slide](https://github.com/VietNguyen-21/CS221/tree/main/docs/slides)

## Thành viên và phạm vi thực nghiệm

Mỗi hàng dưới đây tương ứng với ba lượt chạy trong [bảng nguồn kết quả](https://github.com/VietNguyen-21/CS221/blob/main/results/sources.csv).

| MSSV | Họ và tên | Mô hình | Bộ dữ liệu |
|---|---|---|---|
| 24521525 | Đỗ Thành Sơn | ViSoBERT | UIT-ViHSD, ViHOS, UIT-ViCTSD |
| 24522001 | Nguyễn Quốc Việt | BamiBERT | UIT-VSMEC, ViSpamReviews, ViHOS |
| 24521424 | Đào Minh Quân | BamiBERT | SA-VLSP2016, UIT-ViHSD, UIT-ViCTSD |
| 24521625 | Nguyễn Duy Thành | ViSoBERT | UIT-VSMEC, SA-VLSP2016, ViSpamReviews |

Thư mục slide hiện chưa có bản trình chiếu. Để hỏi về quyền đọc kho mã hoặc các gói kết quả riêng, liên hệ [chủ kho mã](https://github.com/VietNguyen-21) qua kênh liên lạc của lớp.

## Bắt đầu nhanh

| Mục tiêu | Các bước cần làm | Khi nào có thể dừng? |
|---|---|---|
| Xem kết quả | Đọc [bảng 3.1](#scores) và [giới hạn thực nghiệm](#limits) | Có thể xem ngay trong README |
| Kiểm tra bảng và hình bằng CPU | [Cài công cụ](#install) → [Tải mã](#clone) → [Mục 6.1–6.3](#verify) | Chương trình báo `PASS` và mã SHA-256 khớp |
| Thử huấn luyện trên GPU | [Cài công cụ](#install) → [Tải mã](#clone) → [Mục 7.1–7.2](#gpu) → [Pilot](#pilot) | BamiBERT học trên 70 mẫu và chấm được 35 mẫu dev |
| Tái lập đủ 12 lượt | [Cài công cụ](#install) → [Tải mã](#clone) → [Mục 7.1–7.9](#gpu) → [Chạy tự động](#benchmark) → [Kiểm tra đầu ra](#evaluate) → [Tổng hợp](#summary) | Có hai bảng mới, mỗi bảng đủ 12 dòng dữ liệu |

**Chưa có quyền tải UIT-ViHSD?** Bạn vẫn có thể kiểm tra bằng CPU, chạy pilot hoặc [thử riêng UIT-ViCTSD](#subset). [Mục 6.4](#archive) giải thích cách xin gói kết quả riêng để dựng lại bảng hoặc chấm lại dự đoán cũ.

## Mục lục

1. [Giới thiệu đồ án](#intro)
2. [Tổng quan thực nghiệm](#overview)
3. [Kết quả thực nghiệm](#scores)
4. [Cấu trúc thư mục dự án](#repo)
5. [Hướng dẫn bắt đầu](#start)
6. [Luồng A · Kiểm tra kết quả có sẵn](#verify)
7. [Luồng B · Chạy lại toàn bộ thực nghiệm](#train)
8. [Phương pháp đánh giá và giới hạn tái lập](#compare)
9. [Xử lý lỗi thường gặp](#errors)
10. [Tài liệu tham khảo và trích dẫn](#references)

<a id="intro"></a>
## 1. Giới thiệu đồ án

### 1.1. Bài báo gốc

Bình luận “đỉnh quá 😂” có thể mang ý khen hoặc mỉa mai tùy ngữ cảnh. Từ viết tắt, cách viết biến thể và biểu tượng cảm xúc khiến văn bản mạng xã hội khác với văn bản biên tập. Trong [ViSoBERT: A Pre-Trained Language Model for Vietnamese Social Media Text Processing](https://aclanthology.org/2023.emnlp-main.315/) (EMNLP 2023), Nguyen và cộng sự nghiên cứu cách huấn luyện một mô hình ngôn ngữ chuyên cho tiếng Việt trên mạng xã hội và đánh giá trên năm tác vụ.

### 1.2. ViSoBERT và BamiBERT

| Mô hình | Dữ liệu huấn luyện ban đầu | Vai trò trong đồ án |
|---|---|---|
| [ViSoBERT](https://huggingface.co/uitnlp/visobert) | Văn bản mạng xã hội tiếng Việt | Mô hình chính để đối chiếu với bài báo |
| [BamiBERT](https://huggingface.co/Qualcomm-AI-Research/BamiBERT) | Văn bản tiếng Việt đa lĩnh vực, hỗ trợ đầu vào chưa tách từ | Mô hình đối chứng để xem kết quả thay đổi thế nào khi dùng bộ mã hóa đa lĩnh vực |

Cả hai mô hình chuyển văn bản thành biểu diễn số có xét ngữ cảnh. Khi tinh chỉnh (fine-tuning), chương trình cập nhật trọng số đã học để dự đoán nhãn của bình luận hoặc xác định một đoạn ký tự trong câu.

### 1.3. Mục tiêu đồ án

Nhóm tái lập năm tác vụ trong [bài báo ViSoBERT tại EMNLP 2023](https://aclanthology.org/2023.emnlp-main.315/), bổ sung bài toán phát hiện bình luận độc hại trên UIT-ViCTSD và so sánh hai mô hình trên cùng sáu bộ dữ liệu. Mỗi mô hình chạy một lần trên mỗi bộ với seed 42, tổng cộng 12 lượt.

Nhóm đặt hai câu hỏi. Điểm ViSoBERT trên các tác vụ gốc gần kết quả bài báo đến đâu? Khi hai mô hình dùng cùng cách chia dữ liệu, mô hình nào nhận diện tốt hơn từng loại bình luận, đặc biệt là các lớp ít gặp?

### 1.4. Phạm vi tái lập và mở rộng

| Nội dung | Bài báo ViSoBERT | Đồ án nhóm 16 |
|---|---|---|
| Huấn luyện ban đầu | Xây dựng ViSoBERT từ dữ liệu mạng xã hội | Dùng trọng số đã công bố của cả hai mô hình |
| Tinh chỉnh và đánh giá | Năm tác vụ gốc | Năm tác vụ gốc và UIT-ViCTSD |
| Đối chứng | Các mô hình trong bảng 4 của bài báo | So sánh trực tiếp với BamiBERT |
| Đối chiếu điểm | Báo cáo kết quả theo tác vụ | Đối chiếu Macro-F1 của bốn bộ phân loại gốc. ViHOS có cách chấm riêng ở [mục 8.1](#metrics) |

<a id="overview"></a>
## 2. Tổng quan thực nghiệm

### 2.1. Sáu bộ dữ liệu và tác vụ

| Bộ dữ liệu | Câu hỏi mô hình cần trả lời | Đầu ra |
|---|---|---|
| UIT-VSMEC | Người viết thể hiện cảm xúc gì? | Một trong 7 nhãn cảm xúc |
| UIT-ViHSD | Bình luận có xúc phạm hoặc chứa ngôn từ thù ghét không? | CLEAN, OFFENSIVE hoặc HATE |
| SA-VLSP2016 | Thái độ của người viết là gì? | Tiêu cực, trung lập hoặc tích cực |
| ViSpamReviews | Đánh giá có phải spam và thuộc nhóm nào? | Một trong 4 nhãn |
| ViHOS | Vùng văn bản nào chứa ngôn từ xúc phạm? | Danh sách khoảng ký tự, có thể rỗng |
| UIT-ViCTSD (mở rộng) | Bình luận có độc hại không? | NON_TOXIC hoặc TOXIC |

### 2.2. Sơ đồ quy trình thực nghiệm

```text
CSV gốc → Chuẩn hóa → Kiểm tra 18 tập train/dev/test
                             │
                 ┌───────────┴───────────┐
                 ▼                       ▼
           ViSoBERT × 6            BamiBERT × 6
                 └───────────┬───────────┘
                             ▼
            Mỗi lượt tinh chỉnh trên train
                             ↓
           Chọn và nạp lại mô hình trên dev
                             ↓
            Khóa lựa chọn → Chấm trên test
                             ↓
             Tổng hợp 12 lượt → So sánh 6 cặp
```

### 2.3. Cách đếm 12 lượt thực nghiệm

Một lượt là một mô hình trên một bộ dữ liệu. Mỗi lượt dùng `train` để học, `dev` để chọn phiên bản mô hình và `test` để báo cáo điểm cuối. Sáu bộ tạo thành 18 tập dữ liệu dùng chung. Hai mô hình tạo ra 12 lượt và 24 dòng nguồn kết quả vì mỗi lượt lưu cả dev và test. Hai cấu hình thử nghiệm nhỏ (pilot) nằm ngoài số liệu này.

<a id="scores"></a>
## 3. Kết quả thực nghiệm

### 3.1. Bảng kết quả tổng hợp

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

### 3.2. Biểu đồ so sánh

![Điểm test của ViSoBERT và BamiBERT trên sáu bộ dữ liệu](https://github.com/VietNguyen-21/CS221/blob/main/results/figures/01_pairs.png?raw=true)

Biểu đồ lấy điểm ViSoBERT trừ điểm BamiBERT. Giá trị dương nghiêng về ViSoBERT. Nếu trình đọc Markdown không hiển thị ảnh, mở [biểu đồ trên GitHub](https://github.com/VietNguyen-21/CS221/blob/main/results/figures/01_pairs.png) bằng tài khoản có quyền đọc hoặc xem bảng 3.1 ngay phía trên.

### 3.3. Đối chiếu ViSoBERT với bài báo

Bốn tác vụ dưới đây cùng báo cáo Macro-F1 theo lớp. Bảng này chỉ tính chênh lệch Macro-F1, còn Slide 20 lấy trung bình chênh lệch (Δ) của ba độ đo nên hai bảng có thể cho số khác nhau. Cột cuối lấy điểm nhóm trừ số đã làm tròn trong [bảng 4 của bài báo](https://aclanthology.org/2023.emnlp-main.315.pdf#page=6). Đây là so sánh mô tả vì có khác biệt về xử lý dữ liệu và cách chọn mô hình.

| Bộ dữ liệu | Bài báo (%) | Nhóm (%) | Chênh lệch (điểm phần trăm) |
|---|---:|---:|---:|
| UIT-VSMEC | 65,88 | 62,61 | −3,27 |
| UIT-ViHSD | 68,77 | 67,63 | −1,14 |
| SA-VLSP2016 | 77,75 | 74,97 | −2,78 |
| ViSpamReviews | 79,06 | 79,89 | +0,83 |

Với ViHOS, nhóm chưa xác nhận cách tính điểm trong bảng 4 tương đương cách chấm theo đoạn ký tự nên không tính chênh lệch. UIT-ViCTSD là phần mở rộng có tinh chỉnh riêng.

### 3.4. Nhận xét kết quả

Trong [sáu cặp của nhóm](#scores), ViSoBERT có điểm chính cao hơn trên bốn bộ. BamiBERT cao hơn trên SA-VLSP2016 và ViSpamReviews.

Trên UIT-ViCTSD, Accuracy chỉ chênh 0,5 điểm phần trăm (90,8% và 90,3%). Tuy nhiên, trong 110 bình luận độc hại, ViSoBERT nhận diện đúng 62 mẫu, BamiBERT nhận diện đúng 49 mẫu. Đổi lại, ViSoBERT báo nhầm 44 bình luận bình thường, nhiều hơn 8 mẫu so với BamiBERT. [Số đếm từng lớp](https://github.com/VietNguyen-21/CS221/blob/main/results/class_counts.csv) cho thấy vì sao chỉ nhìn Accuracy dễ bỏ qua khác biệt ở lớp ít gặp.

Kết quả phản ánh một lần chạy với seed 42. Xem [giới hạn tái lập](#limits) trước khi kết luận về độ ổn định của hai mô hình.

<a id="repo"></a>
## 4. Cấu trúc thư mục dự án

### 4.1. Cây thư mục chính

```text
CS221/
├── configs/
│   ├── datasets/
│   └── experiments/
│       ├── visobert/
│       └── bamibert/
├── data/
│   ├── raw/          ← CSV tải về
│   ├── processed/    ← JSONL tạo ở mục 7.4
│   ├── manifests/
│   └── examples/
├── src/
├── scripts/
├── tests/
├── outputs/          ← kết quả chạy trên máy bạn
├── results/          ← kết quả công bố của nhóm
│   └── figures/
├── docs/
│   └── slides/
├── requirements.txt
└── README.md
```

### 4.2. Chức năng từng thư mục

| Đường dẫn | Bạn sẽ tìm thấy gì? |
|---|---|
| [configs/](https://github.com/VietNguyen-21/CS221/tree/main/configs) | Nguồn dữ liệu, nhãn, mô hình, phiên bản trọng số và tham số huấn luyện |
| [data/](https://github.com/VietNguyen-21/CS221/tree/main/data) | Ví dụ và danh sách mã băm tham chiếu. Dữ liệu đầy đủ cần chuẩn bị ở 7.3 |
| [src/](https://github.com/VietNguyen-21/CS221/tree/main/src), [scripts/](https://github.com/VietNguyen-21/CS221/tree/main/scripts), [tests/](https://github.com/VietNguyen-21/CS221/tree/main/tests) | Mã xử lý, lệnh chạy thực nghiệm và bộ kiểm thử |
| [results/](https://github.com/VietNguyen-21/CS221/tree/main/results) | Bảng và hình đã khóa SHA-256. Giữ nguyên khi chạy lại |
| `outputs/` | Nơi lưu trọng số, dự đoán và điểm do máy bạn tạo |
| [docs/](https://github.com/VietNguyen-21/CS221/tree/main/docs) | Tài liệu đánh giá, ghi chú từng tác vụ và thư mục slide |

Trong bản tải mới, `raw/`, `processed/` và `outputs/` chưa có dữ liệu thực nghiệm đầy đủ. Giữ nguyên `results/` để dùng làm mốc đối chiếu.

<a id="start"></a>
## 5. Hướng dẫn bắt đầu

### 5.1. Chọn cách sử dụng

| Bạn muốn làm gì? | Cần chuẩn bị | Bắt đầu ở đâu? |
|---|---|---|
| Xem điểm và biểu đồ ngay trên GitHub | Quyền đọc kho mã | [Bảng kết quả](#scores) |
| A. Kiểm tra các tệp kết quả đã công bố | Windows, Linux hoặc macOS, Python và PyYAML. Không cần GPU, dữ liệu gốc hay ZIP riêng | [Cài công cụ](#install) → [Luồng A](#verify) |
| B. Tự huấn luyện và đánh giá cả hai mô hình | Windows hoặc Linux, một GPU NVIDIA dùng CUDA, quyền tải dữ liệu và mô hình | [Cài công cụ](#install) → [Luồng B](#train) → [Đối chiếu](#compare) |

### 5.2. Yêu cầu phần cứng và phần mềm

| Thành phần | Luồng A · Kiểm tra gói công bố | Luồng B · Huấn luyện lại |
|---|---|---|
| Hệ điều hành | Windows, Linux hoặc macOS | Windows hoặc Linux 64 bit |
| GPU | Không cần | Một GPU NVIDIA hỗ trợ CUDA và FP16 |
| Công cụ | Git và Python 3.12.10 | Git và Python 3.12.10 |
| Thư viện | PyYAML 6.0.4 | [requirements.txt](https://github.com/VietNguyen-21/CS221/blob/main/requirements.txt), gồm PyYAML, Torch 2.15.0+cu132 (cài trước theo [7.2](#libs)) và Transformers |
| Dữ liệu | Mã nguồn và thư mục `results/` có sẵn trong kho | Sáu bộ dữ liệu, cần quyền tải UIT-ViHSD |
| Trọng số | Không cần | Tải tự động khi tinh chỉnh lần đầu |

Chỉ xem bảng ở [mục 3](#scores) thì bạn có thể đọc ngay trong tệp này. Nếu muốn chấm lại dự đoán cũ, xem điều kiện bổ sung ở [mục 6.4](#archive).

<a id="install"></a>
### 5.3. Cài Git và Python

Môi trường cài đặt chuẩn của nhóm dùng Python 3.12.10 bản 64 bit. Nếu chỉ xem bảng và biểu đồ trên GitHub, bỏ qua phần cài đặt. Các lệnh trong cùng một khối chạy lần lượt từ trên xuống. Chỉ sao chép nội dung khối phù hợp với máy bạn. Khi có lỗi, dừng ở lệnh đó và xem [mục xử lý lỗi](#errors).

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

Kiểm tra phiên bản Git và Python trước khi tải mã. Môi trường chuẩn cần hiện `Python 3.12.10`. Trên Linux, gói `python3.12` của hệ điều hành có thể cung cấp bản vá khác. Nếu dùng bản khác để kiểm thử bổ sung, hãy ghi lại phiên bản thực tế.

<a id="clone"></a>
### 5.4. Tải mã nguồn

Mở [trang dự án](https://github.com/VietNguyen-21/CS221) trong trình duyệt. Nếu kho ở chế độ riêng tư, đăng nhập đúng tài khoản và nhận lời mời của nhóm trước. Khi Git hỏi xác thực, dùng trình quản lý thông tin đăng nhập hoặc làm theo [hướng dẫn HTTPS của GitHub](https://docs.github.com/en/get-started/git-basics/about-remote-repositories). Tránh ghi token trong URL hoặc README.

**Dùng chung cho ba hệ điều hành**

```text
git --version
git clone --config core.autocrlf=false --branch main https://github.com/VietNguyen-21/CS221.git CS221
cd CS221
git rev-parse HEAD
```

Tùy chọn `--config core.autocrlf=false` giữ nguyên kiểu xuống dòng LF của tệp mẫu trên Windows. Thiết lập chỉ áp dụng cho bản tải này. Nếu Git báo thư mục `CS221` đã tồn tại, giữ nguyên thư mục cũ. Chọn tên mới như `CS221-clean` ở cuối lệnh clone rồi chạy `cd CS221-clean`.

**Kiểm tra vị trí làm việc.** Lệnh `cd CS221` đưa bạn vào thư mục gốc dự án. Dòng đầu bên dưới in đường dẫn hiện tại, dòng sau liệt kê nội dung.

**Windows PowerShell**

```powershell
Get-Location
Get-ChildItem -Name
```

**Linux Bash và macOS zsh**

```bash
pwd
ls
```

Bạn cần thấy `requirements.txt`, `README.md` và các thư mục `configs`, `data`, `docs`, `outputs`, `results`, `scripts`, `src`, `tests`. Nếu thiếu `src` hoặc `requirements.txt`, chạy `git rev-parse --show-toplevel` để tìm gốc kho hiện tại rồi dùng `cd` với đường dẫn đó. Nếu Git báo bạn đang ở ngoài kho, mở lại thư mục vừa tải.

**Kiểm tra phiên bản.** Bản mã dùng để kiểm thử hướng dẫn là [4fe443d](https://github.com/VietNguyen-21/CS221/tree/4fe443dbe644e1563aff040a382709ede867a31c). Chạy `git status --short` trong thư mục vừa tải. Bản mới sẽ không liệt kê thay đổi.

Nếu `git rev-parse HEAD` đã trả về mã bên dưới, bỏ qua khối này. Nếu khác và muốn dùng đúng phiên bản đã kiểm thử, giữ hướng dẫn này mở rồi chạy trong bản sao mới, sạch. README tại commit cũ có thể ngắn hơn.

```text
git switch --detach 4fe443dbe644e1563aff040a382709ede867a31c
git rev-parse HEAD
```

Nếu mở cửa sổ mới, quay về thư mục dự án bằng `Set-Location "$HOME\CS221"` (Windows) hoặc `cd "$HOME/CS221"` (Linux/macOS), rồi chạy lại dòng kích hoạt môi trường tương ứng ở 6.1 hoặc 7.1. Nếu bạn đã chọn chỗ lưu khác, thay đường dẫn cho phù hợp.

Chạy mọi lệnh tiếp theo từ thư mục chứa `requirements.txt`. Khi mở lại môi trường GPU, nhớ chọn lại thiết bị theo [mục 7.1](#gpu).

Khi đã ở thư mục chứa `requirements.txt`, chọn [luồng A](#verify) hoặc [luồng B](#train). Hai luồng dùng môi trường riêng và có thể thực hiện độc lập.

<a id="verify"></a>
## 6. Luồng A · Kiểm tra kết quả có sẵn

### 6.1. Cài đặt môi trường nhẹ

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

### 6.2. Kiểm tra tính toàn vẹn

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

### 6.3. Đọc và kiểm chứng kết quả

Trong [summary.csv](https://github.com/VietNguyen-21/CS221/blob/main/results/summary.csv), tìm dòng `dataset=uit-victsd`, `model=visobert`, `seed=42` và `split=test`. Kiểm tra `n=1000` và `primary_metric=macro_f1`. Điểm `primary_score` xấp xỉ 0,761252, tương ứng 76,13% ở [bảng 3.1](#scores). Lặp lại với `model=bamibert` để đối chiếu cả cặp.

Xem [dev.csv](https://github.com/VietNguyen-21/CS221/blob/main/results/dev.csv) để biết nhóm chọn mô hình ở epoch nào và [hướng dẫn đọc kết quả](https://github.com/VietNguyen-21/CS221/blob/main/results/README.md) để tra nguồn, lỗi từng lớp và các trường hợp hai mô hình dự đoán khác nhau. **Bạn có thể dừng tại đây nếu chỉ cần kiểm tra kết quả công bố.**

<a id="archive"></a>
### 6.4. Dựng lại bảng và chấm lại dự đoán có sẵn (tùy chọn)

<details>
<summary>Dựng lại bảng từ ZIP hoặc chấm lại dự đoán trên CPU</summary>

Hai thao tác này phục vụ kiểm tra sâu. Người tự chạy từ dữ liệu nguồn có thể sang thẳng 7.1.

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

Chương trình kiểm mã băm tệp nguồn và tổng hợp điểm đã lưu vào `scratch/rebuilt/dev.csv` và `scratch/rebuilt/summary.csv`. Đối chiếu theo khóa `dataset, model, seed` với 6.3.

**Tính lại điểm từ dự đoán**

Để chấm một lượt trên CPU, bạn chỉ cần gói có lượt đó và dữ liệu chuẩn tương ứng. Với test, cần `data/processed/<dataset>/test.jsonl`. Với dev, cần `data/processed/<dataset>/dev.jsonl`. Thay `<dataset>` bằng tên bộ dữ liệu, ví dụ `uit-vihsd`. Dùng tệp tạo ở [mục 7.4](#build) hoặc xin bản đã xử lý được phép chia sẻ nếu chỉ có môi trường A. Chọn lệnh theo tác vụ.

```text
python -m src.evaluate --run-dir archive/outputs/uit-vihsd/visobert/seed_42 --split test --predictions archive/outputs/uit-vihsd/visobert/seed_42/predictions.jsonl
python -m src.evaluate --run-dir archive/outputs/vihos/visobert/seed_42 --split test --predictions archive/outputs/vihos/visobert/seed_42/predictions.jsonl
```

Với dev, đổi đồng thời `--split test` thành `--split dev` và tên tệp thành `predictions_dev.jsonl`. Chương trình kiểm nhãn, mã băm và ID, rồi in JSON ra màn hình. So các chỉ số với tệp metrics tương ứng. Giữ `--predictions` để chạy trên CPU mà không ghi tệp. Nếu chỉ có bảng CSV công bố, bạn chỉ thực hiện được 6.1–6.3.

</details>

<a id="train"></a>
## 7. Luồng B · Chạy lại toàn bộ thực nghiệm

Đi theo thứ tự [môi trường](#gpu) → [dữ liệu](#data) → [chuẩn hóa](#build) → [kiểm thử](#tests) → [kiểm tra GPU và dữ liệu](#plan) → [huấn luyện](#benchmark) → [tổng hợp](#summary). Dự án bắt đầu từ trọng số đã huấn luyện sẵn và tinh chỉnh cho từng tác vụ. Bạn không cần huấn luyện mô hình ngôn ngữ từ đầu.

<a id="gpu"></a>
### 7.1. Thiết lập môi trường GPU

**Điều kiện** — Máy Windows hoặc Linux 64 bit, một GPU NVIDIA có CUDA và hỗ trợ FP16, Internet để tải thư viện, dữ liệu và trọng số. Giữ đủ dung lượng cho bộ nhớ đệm mô hình, checkpoint tạm trong lúc huấn luyện và 12 checkpoint đã chọn. Nhóm đã nạp lại mô hình trên RTX 4060 Laptop. Dung lượng tối thiểu và thời gian chạy đủ 12 lượt chưa được đo thống nhất. Quy trình chính thức dùng AdamW Fused trên CUDA. Trên macOS hoặc máy chỉ có CPU, dùng luồng A hoặc chuyển luồng B sang máy NVIDIA.

**Dung lượng và thời gian tham khảo trên Windows**

Trong lần cài thử, gói Torch tải về khoảng 2,1 GB. Thư mục `.venv-gpu` sau cài đặt chiếm khoảng 3,75 GB và `data/` sau khi dựng đủ sáu bộ chiếm khoảng 32 MB. Cần thêm chỗ cho bộ nhớ đệm pip, mô hình Hugging Face, checkpoint tạm và kết quả. Kiểm tra ổ đĩa bằng `Get-PSDrive -PSProvider FileSystem` trên PowerShell hoặc `df -h . "$HOME"` trên Linux. Nếu thư mục dự án và thư mục người dùng ở hai ổ khác nhau, kiểm tra cả hai.

Các số đo thời gian và VRAM bên dưới chỉ dùng để tham khảo. Quân chạy ba lượt BamiBERT này trên RTX 4060 Laptop với Torch 2.7.1+cu118. Khi cài đặt, dùng Torch 2.15.0+cu132 theo [mục 7.2](#libs). Các số dưới đây lấy từ `train_seconds` và `peak_vram_allocated_bytes` trong `resolved_config.json` có mã băm khớp [sources.csv](https://github.com/VietNguyen-21/CS221/blob/main/results/sources.csv).

| Bộ dữ liệu | Thời gian huấn luyện 10 epoch | VRAM tối đa do PyTorch cấp phát |
|---|---:|---:|
| SA-VLSP2016 | 7 phút 03 giây | 2,34 GB |
| UIT-ViCTSD | 14 phút 16 giây | 2,35 GB |
| UIT-ViHSD | 37 phút 04 giây | 2,34 GB |

Đây là số đo của từng lượt, chưa gồm thời gian cài đặt, tải mô hình và chấm lại sau huấn luyện. VRAM do PyTorch cấp phát chỉ là một phần bộ nhớ GPU được sử dụng. Nhóm chưa xác định RAM, VRAM và ổ đĩa tối thiểu cho toàn bộ quy trình.

**1. Kiểm tra trình điều khiển.** Mở terminal ở gốc dự án. Nếu đang kích hoạt môi trường A, chạy `deactivate`. Chạy `nvidia-smi`. Kiểm tra tên GPU, số thứ tự và bộ nhớ trống. Nếu lệnh không nhận thiết bị, cài [trình điều khiển NVIDIA](https://www.nvidia.com/Download/index.aspx), khởi động lại rồi kiểm tra lại. Giá trị CUDA ở đây phản ánh khả năng của driver. Mục 7.2 sẽ kiểm tra trực tiếp bằng Torch.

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

Nếu bị chặn kích hoạt, dùng đường dẫn Python trực tiếp như 6.1, đổi `.venv` thành `.venv-gpu`.

<a id="libs"></a>
### 7.2. Cài thư viện và kiểm tra thiết bị

Môi trường cài đặt chuẩn của nhóm cho luồng B dùng **Python 3.12.10**, **Torch 2.15.0+cu132** và Transformers 4.57.6. [Kho gói cu132](https://download.pytorch.org/whl/cu132/torch/) có bản CPython 3.12 cho Windows x64 và Linux x86-64. Đối chiếu [hướng dẫn PyTorch](https://pytorch.org/get-started/locally/) với máy trước khi cài. Cài Torch trước để chọn đúng bản CUDA.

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

> **Chưa chạy toàn bộ pytest tại đây.** Một số bài kiểm thử đọc dữ liệu sẽ được tạo ở mục 7.4. Nếu đã sẵn sàng chạy đủ sáu bộ, đi tới [7.3](#data). Nếu muốn thử nhanh trước, dùng ví dụ dưới đây.

<a id="pilot"></a>
#### Chạy thử nhanh với 70 mẫu UIT-VSMEC (tùy chọn)

Sau khi cài xong mục 7.2, bạn có thể thử BamiBERT bằng 70 mẫu train và 35 mẫu dev trong `data/examples/uit-vsmec/`. Cần một GPU CUDA và Internet trong lần tải đầu. Chưa cần tải sáu bộ dữ liệu hay xin quyền UIT-ViHSD.

**Bước 1.** Chạy từ gốc dự án trong môi trường `.venv-gpu`. Cấu hình pilot đã nằm trong tên YAML, không thêm cờ `--pilot` cho bài phân loại này.

```text
python -m src.train --config configs/experiments/bamibert/uit-vsmec-pilot.yaml --seed 42
```

Đợi đến khi thấy `Saved run to` và đường dẫn kết thúc bằng `outputs/uit-vsmec-pilot/bamibert/seed_42`. Kiểm tra thư mục đó có `checkpoint/`, `selection.json` và `resolved_config.json`. Nếu lệnh lỗi, dừng tại đây.

**Bước 2.** Nạp lại mô hình đã lưu và chấm trên dev.

```text
python -m src.evaluate --run-dir outputs/uit-vsmec-pilot/bamibert/seed_42 --split dev
```

Khi thành công, terminal in `dev Macro-F1` và thư mục trên có thêm `metrics_dev.json`, `predictions_dev.jsonl`. Lần thử trên RTX 4060 Laptop mất khoảng 15 giây cho riêng phần huấn luyện sau khi tải mô hình. Mục đích là kiểm tra chương trình chạy được. Không dùng điểm pilot để so sánh với bảng 3.1. Pilot không có test, không khóa dev và không tính vào 12 lượt chính. Nếu đã có đầu ra, tránh chạy lại hai lệnh vào cùng thư mục.

Bạn có thể tiếp tục mục 7.3 ngay trên bản sao này vì pilot dùng thư mục riêng.

<a id="data"></a>
### 7.3. Thu thập sáu bộ dữ liệu

> **Nếu chưa có quyền UIT-ViHSD**, bạn có thể dùng [luồng A](#verify), [chạy thử nhanh](#pilot) hoặc [chạy riêng UIT-ViCTSD](#subset). Chỉ tiếp tục quy trình đủ 12 lượt khi có ba CSV hợp lệ của UIT-ViHSD.

Đặt tệp thô trong `data/raw/<tên bộ dữ liệu>/`. Các tên dưới đây trùng với [cấu hình dữ liệu](https://github.com/VietNguyen-21/CS221/tree/main/configs/datasets). Mở liên kết nguồn để xem điều khoản trước khi tải.

| Tên thư mục và nguồn | Tệp cần có | Cách chuẩn bị |
|---|---|---|
| [uit-vihsd](https://huggingface.co/datasets/uitnlp/vihsd) | `train.csv`, `dev.csv`, `test.csv` | Xin quyền và tải thủ công trước 7.4 |
| [uit-vsmec](https://huggingface.co/datasets/ura-hcmut/UIT-VSMEC) | `train.csv`, `validation.csv`, `test.csv` | Tải qua 7.4 |
| [sa-vlsp2016](https://huggingface.co/datasets/ura-hcmut/vlsp2016) | `vlsp2016_train.csv`, `vlsp2016_test.csv` | 7.4 tách 510 mẫu dev từ train theo danh sách cố định |
| [vispamreviews](https://github.com/sonlam1102/vispamdetection) | `train.csv`, `dev.csv`, `test.csv` | Tải qua 7.4 |
| [vihos](https://huggingface.co/datasets/phusroyal/ViHOS) | `train.csv`, `dev.csv`, `test.csv` | 7.4 giữ vị trí ký tự gốc |
| [uit-victsd](https://huggingface.co/datasets/tarudesu/ViCTSD) | `ViCTSD_train.csv`, `ViCTSD_valid.csv`, `ViCTSD_test.csv` | 7.4 dùng nhãn Toxicity |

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

**2. Kiểm tra vị trí trước khi chạy 7.4** (Windows và Linux)

```text
python -c "from pathlib import Path; p=Path('data/raw/uit-vihsd'); print([(f.name, f.stat().st_size) for f in sorted(p.glob('*.csv'))])"
```

Phải thấy đủ ba tên trên với kích thước lớn hơn 0. Mở bằng trình đọc văn bản nếu cần kiểm tra tiêu đề. Trang đăng nhập HTML lưu nhầm đuôi CSV sẽ không có cột đúng. Năm bộ còn lại có URL trong từng YAML. Nếu tải thủ công, dùng đúng `split_urls` hoặc `archive_url` trong YAML, với ViSpamReviews lấy ba CSV bên trong `dataset/` của [ZIP nguồn](https://raw.githubusercontent.com/sonlam1102/vispamdetection/main/dataset/vispamdetection_dataset.zip). Tệp ZIP này chứa dữ liệu, khác với bốn gói kết quả 6.4.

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

<a id="subset"></a>
#### Chạy riêng UIT-ViCTSD khi đang chờ cấp quyền (tùy chọn)

Dùng một bản sao riêng theo mục 5.4 và môi trường GPU ở 7.1–7.2. Chỉ thực hiện nhánh này nếu muốn chạy một tác vụ công khai. Chạy lần lượt hai lệnh sau.

```text
python -m src.data.build_datasets --datasets uit-victsd
python -m scripts.run_benchmark --dataset uit-victsd --model visobert --dry-run
```

Cần thấy `Processed 1/1 ready datasets`, `NEW bad/missing splits: []` và `CUDA single device: True execute: False`. Nếu chỉ thử tải và kiểm dữ liệu, bạn có thể dừng ở đây. Nếu muốn huấn luyện thật 10 epoch, chạy tiếp khi cả ba điều kiện trên đã đạt.

```text
python -m scripts.run_benchmark --dataset uit-victsd --model visobert --execute
```

Đọc `outputs/uit-victsd/visobert/seed_42/metrics.json` theo [mục 7.12](#evaluate). Khi chỉ có một bộ, không chạy pytest toàn dự án, benchmark đủ 12 lượt hoặc tổng hợp ở mục 7.13. Khi được cấp quyền, quay lại bản sao dành cho sáu bộ và làm từ đầu mục 7.3.

<a id="build"></a>
### 7.4. Tiền xử lý và kiểm tra dữ liệu

**Chọn đúng một lệnh** trong bản sao sạch. Nếu đã đặt UIT-ViHSD và cần tải các bộ còn lại, chạy

```text
python -m src.data.build_datasets
```

Nếu đã có tất cả CSV ở 7.3, dùng lệnh sau để xử lý ngoại tuyến

```text
python -m src.data.build_datasets --no-download
```

Dòng thành công bắt đầu bằng `Processed 6/6 ready datasets`. Mở `data/processed/_manifests/all_six.json` và đối chiếu `ready_count`, `total_count`, `status` và `split_counts` với bảng 7.3. Nếu thấy `pending_manual_download`, xử lý nguồn thiếu trước khi chạy tiếp. Dùng thư mục mới cho lần dựng mới vì chương trình bảo vệ các tệp đầu ra. Để thử riêng trong bản sao khác, có thể chọn `--paper-only` cho năm bộ gốc hoặc `--datasets uit-victsd` cho một bộ.

Mỗi bộ có ba tệp JSONL trong `data/processed/<dataset>/`. Tệp `data/manifests/all_datasets.json` chỉ tổng hợp năm bộ gốc. Với cả sáu bộ, hãy mở `data/processed/_manifests/all_six.json`. Ở phiên bản `4fe443d`, `ready_count` và `total_count` đều bằng 6, còn `ready_datasets_fingerprint` là

```text
a2806c398ecc15c2d7c3f1f383532c5d0df915d1755fe6a97675bec2d3c47a24
```

Manifest ghi thông tin từng tập. Fingerprint của mỗi tập được tính từ ID, nhãn và mã băm văn bản theo thứ tự mẫu. Băm trực tiếp tệp CSV hoặc JSONL sẽ cho giá trị khác. [Mục 7.9](#plan) tự động đối chiếu 18 tập với [manifest tham chiếu của từng bộ](https://github.com/VietNguyen-21/CS221/tree/main/data/manifests).

### 7.5. Định dạng đầu vào và đầu ra

CSV lưu dữ liệu dạng bảng. Sau khi xử lý, mỗi dòng JSONL ứng với một mẫu. Dùng `sample_id` để ghép đầu vào với dự đoán của đúng mẫu, kể cả khi thứ tự dòng khác nhau.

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

<a id="tests"></a>
### 7.6. Chạy kiểm thử sau khi đã dựng đủ dữ liệu

Chỉ chạy khi mục 7.4 báo `Processed 6/6 ready datasets`. Giữ kết nối Internet khi chạy lần đầu vì kiểm thử cần tải bộ tách token ViSoBERT từ Hugging Face. Nếu từng bật `HF_HUB_OFFLINE=1`, mở terminal mới, quay lại gốc dự án và kích hoạt lại môi trường GPU theo 7.1.

```text
python -m pytest -q
```

Trên Windows, nhóm kiểm tra bản [`8150963`](https://github.com/VietNguyen-21/CS221/commit/81509630432c046e8066230431c1a1361c0d0abb) với dữ liệu và tokenizer có sẵn. Lệnh mặc định cho kết quả `75 passed, 2 skipped, 11 subtests passed`. Hai bài bị bỏ qua là kiểm thử ViHOS tùy chọn bên dưới. Khi bật riêng, cả hai đều đạt, nâng tổng số bài đạt lên **77**. Không cộng 11 kiểm thử con vào tổng này.

Mốc cũ `71 passed, 2 skipped, 11 subtests passed` thuộc bản `4fe443d`, trước khi tích hợp bốn bài kiểm thử phân tích lỗi.

| Thông báo | Cách xử lý |
|---|---|
| `passed` / `subtests passed` | Bài kiểm thử hoặc phép kiểm con đã đạt. |
| `skipped` | Hai kiểm thử tích hợp ViHOS mặc định chưa bật. Nếu có thêm bài bị bỏ qua, chạy `python -m pytest -q -rs` để xem lý do. |
| `warning` | Đọc cảnh báo. Chẳng hạn, Hugging Face có thể tốn thêm dung lượng khi Windows không hỗ trợ liên kết tượng trưng. |
| `failed` / `error` | Dừng trước khi huấn luyện. Kiểm tra lỗi đầu tiên theo [mục 9](#errors), sau đó chạy lại pytest. |

**Kiểm thêm hai tokenizer trên ViHOS (tùy chọn).** Cần dữ liệu dev ViHOS và quyền tải cả hai tokenizer. Kiểm thử ghi chẩn đoán vào `outputs/vihos-audit/`. Chọn một khối theo hệ điều hành.

**Windows PowerShell**

```powershell
$env:VIHOS_INTEGRATION = "1"
python -m pytest -q tests/test_vihos_integration.py
Remove-Item Env:VIHOS_INTEGRATION
```

**Linux Bash**

```bash
VIHOS_INTEGRATION=1 python -m pytest -q tests/test_vihos_integration.py
```

Mong đợi `2 passed`. Hai bài này kiểm tra cách mã hóa và xử lý vùng ký tự. Sau khi kiểm thử, vẫn cần kiểm tra 12 lượt ở [mục 7.9](#plan) trước khi huấn luyện.

### 7.7. Chuẩn bị mô hình đã huấn luyện sẵn

Đối chiếu phiên bản [ViSoBERT](https://huggingface.co/uitnlp/visobert) và [BamiBERT](https://huggingface.co/Qualcomm-AI-Research/BamiBERT) với trường `revision` trong [YAML thực nghiệm](https://github.com/VietNguyen-21/CS221/tree/main/configs/experiments). Trường này xác định phiên bản trọng số cần tải để tránh dùng nhầm bản cập nhật mới hơn.

Mở hai trang trọng số cố định [ViSoBERT 80164d1](https://huggingface.co/uitnlp/visobert/tree/80164d176be1df83c1c6ded102ae222efa10d6fb) và [BamiBERT 57bc134](https://huggingface.co/Qualcomm-AI-Research/BamiBERT/tree/57bc1340debbe4e348ec549047a763caebe4a977). Trình huấn luyện tải mô hình và tokenizer theo YAML vào bộ nhớ đệm Hugging Face lần đầu. Giữ kết nối mạng và mở shell mới nếu trước đó đã đặt `HF_HUB_OFFLINE=1`.

### 7.8. Cấu hình siêu tham số

Ví dụ mở [cấu hình ViSoBERT trên UIT-ViHSD](https://github.com/VietNguyen-21/CS221/blob/main/configs/experiments/visobert/uit-vihsd.yaml). Ba trường `train_file`, `dev_file`, `test_file` phải trỏ vào dữ liệu vừa tạo. Một epoch là một lượt đi qua tập train. Tích lũy 5 lần, mỗi lần 8 mẫu, cho batch hiệu dụng tối đa 40 mẫu trên một GPU. Hai tệp uit-vsmec-pilot.yaml chỉ dùng để chạy thử, không thuộc 12 lượt chính thức.

| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| `--seed` | 42 | Điểm khởi đầu của bộ sinh số ngẫu nhiên |
| `epochs` | 10 | Số lần đi qua tập train |
| `max_length` | 128 | Giới hạn độ dài đầu vào theo token, đơn vị mà mô hình đọc |
| `fp16` | true | Dùng tính toán độ chính xác hỗn hợp với số 16 bit trên GPU |
| `micro_batch_size` | 8 | Số mẫu mỗi lần xử lý |
| `gradient_accumulation_steps` | 5 | Số bước tích lũy gradient trước khi cập nhật trọng số |
| `learning_rate` | 2e-5 | Tốc độ học |
| `adam_epsilon` | 1e-8 | Hằng số ổn định phép tính của AdamW |

Các lượt chính dùng AdamW Fused, phiên bản gộp các phép tính cập nhật trọng số trên GPU. Giữ nguyên cấu hình để so với kết quả đã công bố.

<a id="plan"></a>
### 7.9. Kiểm tra trước khi huấn luyện

```text
python -m scripts.run_benchmark --dry-run
```

Lệnh đọc lại ba tập của từng bộ và tính mã băm từ nội dung JSONL theo [hàm fingerprint](https://github.com/VietNguyen-21/CS221/blob/main/src/data/hashing.py). Cả 12 khối đều phải có `bad/missing splits: []`. Mỗi bộ xuất hiện hai lần vì dùng cho hai mô hình. Với máy mới, tìm dòng `NEW bad/missing splits: []` và cuối cùng `CUDA single device: True execute: False`. Mã thoát 0 ở bước này chỉ có nghĩa là đã lập xong kế hoạch.

Kiểm tra 12 lượt chính thức, các tập thiếu hoặc sai và trạng thái CUDA. Lệnh này chỉ lập kế hoạch. `NEW` là lượt mới, `COMPLETE` sẽ được bỏ qua, `CONFLICT` cần kiểm tra đầu ra cũ trước khi tiếp tục.

> **Chọn một cách chạy sau bước 7.9.** Để chạy đủ 12 lượt, chuyển thẳng đến [7.11](#benchmark). Để xem từng bước của một lượt, chọn [7.10](#execute). Tránh chạy cả hai cách trên cùng thư mục đầu ra.

Từ bước này, lệnh thực sự sử dụng GPU và ghi tệp. Nếu lệnh thất bại, lưu thông báo lỗi cùng tên lượt chạy. Để xem mã thoát, gõ ngay `$LASTEXITCODE` trên PowerShell hoặc `echo $?` trên Bash. Mã 0 là hoàn thành, mã 2 thường báo sai đối số, mã 1 thường liên quan dữ liệu hoặc môi trường.

<a id="execute"></a>
### 7.10. Tinh chỉnh từng mô hình và đánh giá một lượt

Ví dụ dưới đây chạy ViSoBERT trên UIT-ViHSD. Chạy lần lượt từng lệnh. Nếu lệnh nào báo lỗi, dừng ngay. Lệnh đầu huấn luyện, ba lệnh sau lần lượt chấm dev, khóa lựa chọn và chấm test.

```text
python -m src.train --config configs/experiments/visobert/uit-vihsd.yaml --seed 42
python -m src.evaluate --run-dir outputs/uit-vihsd/visobert/seed_42 --split dev
python -m src.evaluate --run-dir outputs/uit-vihsd/visobert/seed_42 --lock-dev
python -m src.evaluate --run-dir outputs/uit-vihsd/visobert/seed_42 --split test
```

Lệnh đầu đánh giá sau mỗi epoch, chọn điểm dev cao nhất và ưu tiên epoch sớm hơn nếu bằng điểm. Lệnh thứ hai nạp lại checkpoint để đối chiếu điểm chọn. Lệnh thứ ba tạo `dev_lock.sha256.json` từ cấu hình, lựa chọn, điểm, dự đoán dev và checkpoint. Có thể lưu mã băm của khóa ở nơi độc lập trước khi chấm test để ghi nhận thời điểm. Lệnh cuối kiểm khóa rồi mới đánh giá trên test. Không tạo khóa hồi tố cho lượt đã có kết quả test.

Nếu chỉ chạy một lượt, mở `outputs/uit-vihsd/visobert/seed_42/metrics.json` và xem `macro_f1`. Muốn kiểm tra lượt đó khi đã có kết quả, dùng `--predictions` như 6.4 và thay `archive/outputs/` bằng `outputs/`. Đừng chạy lại lệnh ghi kết quả vào cùng chỗ.

Để chạy **BamiBERT** trên cùng dữ liệu, dùng bộ lệnh sau trong thư mục chưa có kết quả của lượt này. Cả đường dẫn YAML và các đường dẫn đánh giá đều đổi sang `bamibert`.

```text
python -m src.train --config configs/experiments/bamibert/uit-vihsd.yaml --seed 42
python -m src.evaluate --run-dir outputs/uit-vihsd/bamibert/seed_42 --split dev
python -m src.evaluate --run-dir outputs/uit-vihsd/bamibert/seed_42 --lock-dev
python -m src.evaluate --run-dir outputs/uit-vihsd/bamibert/seed_42 --split test
```

Để chọn bộ khác, thay `uit-vihsd` ở cả bốn lệnh bằng tên thư mục trong [mục 7.3](#data). Với ViHOS, đọc `span_macro_f1`. Chuyển tới [7.12](#evaluate) để kiểm đầu ra.

<a id="benchmark"></a>
### 7.11. Chạy benchmark toàn bộ

Khi bước 7.9 đạt yêu cầu, chạy lệnh sau trên bản sao sạch. Chương trình tự thực hiện bốn bước của mục 7.10 cho từng lượt mới. Không cần gõ thêm lệnh đánh giá sau khi hoàn tất.

```text
python -m scripts.run_benchmark --execute
```

Nếu tiến trình bị gián đoạn, chạy lại lệnh lập kế hoạch ở 7.9 trước. Khi chỉ còn `NEW` và `COMPLETE` và mọi kiểm tra đều đạt, lệnh trên sẽ bỏ qua các lượt hoàn tất. Nếu gặp `CONFLICT`, giữ nguyên tệp để kiểm tra theo [mục 9](#errors).

<a id="evaluate"></a>
### 7.12. Kiểm tra kết quả đánh giá của từng lượt

Ví dụ sau một lượt ViSoBERT trên UIT-ViHSD, thư mục kết quả có các thành phần chính sau.

```text
outputs/uit-vihsd/visobert/seed_42/
├── checkpoint/             ← trọng số và tokenizer đã chọn
├── resolved_config.json    ← cấu hình thực tế, môi trường chạy
├── selection.json          ← điểm từng epoch và epoch được chọn
├── metrics_dev.json        ← điểm khi nạp lại mô hình trên dev
├── predictions_dev.jsonl   ← dự đoán từng mẫu dev
├── dev_lock.sha256.json    ← mã băm được khóa trước khi chấm test
├── metrics.json            ← điểm cuối trên test
└── predictions.jsonl       ← dự đoán từng mẫu test
```

Để xem nội dung thư mục, dùng `Get-ChildItem outputs/uit-vihsd/visobert/seed_42` trên PowerShell hoặc `ls outputs/uit-vihsd/visobert/seed_42` trên Bash. Có thể mở JSON bằng trình soạn thảo văn bản. Không lưu đè các tệp đã khóa.

Với cả hai cách, thay `<dataset>` và `<model>` bằng tên trong YAML. Mỗi hàng dưới đây là một mốc kiểm tra. Nếu thiếu tệp, tìm lỗi ở bước tương ứng trước khi tổng hợp.

| Bước | Đầu vào | Tệp sinh trong `outputs/<dataset>/<model>/seed_42/` |
|---|---|---|
| Fine-tuning | YAML, trọng số ban đầu, train và dev | `checkpoint/`, `resolved_config.json`, `selection.json` |
| Chấm lại dev | Checkpoint đã chọn và dev | `metrics_dev.json`, `predictions_dev.jsonl` |
| Khóa lựa chọn | Cấu hình, checkpoint và kết quả dev | `dev_lock.sha256.json` |
| Chấm test | Lựa chọn đã khóa và test | `metrics.json`, `predictions.jsonl` |

Ví dụ sau đọc lại điểm test đã lưu của ViSoBERT trên UIT-ViHSD mà không chạy lại mô hình.

```text
python -c "import json, pathlib; p=pathlib.Path('outputs/uit-vihsd/visobert/seed_42/metrics.json'); print(json.loads(p.read_text(encoding='utf-8-sig'))['macro_f1'])"
```

<a id="summary"></a>
### 7.13. Tổng hợp kết quả của 12 lượt mới

Sau khi chạy đủ 12 lượt, chọn một thư mục đích chưa tồn tại.

```text
python -m scripts.summarize_results --runs outputs --new-runs --out scratch/new-results
```

Khi thấy `Wrote 12 dev and 12 test rows`, mở `scratch/new-results/dev.csv` và `scratch/new-results/summary.csv`. Đối chiếu theo bộ dữ liệu, mô hình, seed và chỉ số chính với [bảng 3.1](#scores). Giữ riêng các bảng mới.

### 7.14. Phân tích lỗi từ dự đoán đã lưu (tùy chọn)

Để xem kết quả đã công bố, mở [bảng F1 từng lớp](results/error_analysis/all_5_classification_visobert_vs_bamibert_per_class.csv) và [các biểu đồ](results/figures/). Bảng gồm năm tác vụ phân loại. ViHOS được chấm theo vùng ký tự và có giao thức riêng ở mục 8.1.

Để tự phân tích, dùng môi trường mục 7.2, dữ liệu đã xử lý ở mục 7.4 và kết quả của cả hai mô hình ở mục 7.12. Ví dụ với UIT-ViHSD, cần `data/processed/uit-vihsd/test.jsonl` cùng `predictions.jsonl` và `metrics.json` trong mỗi thư mục lượt chạy. Bảng tổng hợp trong Git không đủ để dựng lại dự đoán từng câu.

Từ thư mục gốc, chạy cùng lệnh trên PowerShell và Bash. Lệnh chỉ đọc dự đoán đã lưu, không tải mô hình.

```bash
python -m src.analysis.error_analysis --dataset uit-vihsd --split test --run-a outputs/uit-vihsd/visobert/seed_42 --model-a visobert --run-b outputs/uit-vihsd/bamibert/seed_42 --model-b bamibert
```

- Để xem riêng ViSoBERT, bỏ từ `--run-b` đến hết lệnh. Với `--split dev`, cần `dev.jsonl`, `predictions_dev.jsonl` và `metrics_dev.json`. Tên đầu ra dev có thêm `_dev`.
- Xem ma trận nhầm lẫn (hàng thật, cột dự đoán) và F1 từng lớp trong `outputs/error_analysis/figures/`. CSV và JSON nằm trong `outputs/error_analysis/tables/`. Trong CSV, `delta_f1_vs_second` là F1 trừ F1 mô hình thứ hai, theo thang 0–1. Nhân 100 để đổi sang điểm phần trăm.
- Trong JSON, kiểm tra `verified_against_saved_metrics` cho từng mô hình. Giá trị `false` cho biết thiếu tệp đối chiếu. Giá trị `true` chỉ xác nhận khớp với lượt lưu tại máy. Muốn xác nhận đúng bản công bố, kiểm tra thêm nguồn và hash trong [sources.csv](results/sources.csv).
- Các ca lỗi trong `outputs/uit-vihsd/error_analysis/` có thể chứa ID và nội dung bình luận. Giữ riêng trên máy. Chạy lại cùng cấu hình sẽ thay thế đầu ra phân tích tương ứng. Không trỏ thư mục xuất vào `results/`.

<a id="compare"></a>
## 8. Phương pháp đánh giá và giới hạn tái lập

<a id="metrics"></a>
### 8.1. Các chỉ số đánh giá

| Chỉ số | Cách đọc |
|---|---|
| Accuracy | Tỷ lệ mẫu đúng. Đúng 90 trong 100 mẫu cho 90%. |
| F1 của một lớp | `2 × TP / (2 × TP + FP + FN)`. TP là số dự đoán đúng lớp đó, FP là số báo nhầm và FN là số bỏ sót. |
| Macro-F1 | Trung bình F1 các lớp với trọng số bằng nhau. Hai lớp có F1 là 0,9 và 0,5 cho Macro-F1 bằng 0,7. |
| Weighted-F1 | Trung bình F1 theo số mẫu thật mỗi lớp. Với tỷ lệ 80% và 20% ở ví dụ trên, điểm là 0,82. |
| Span Macro-F1 | ViHOS tính F1 trên tập vị trí ký tự của từng bình luận rồi lấy trung bình. Đúng 2 trong 3 ký tự thật với 2 ký tự dự đoán cho `2 × 2 / (3 + 2) = 0,8`. Hai tập rỗng cho 1. |

Với ViHOS, `span_f1_positive` chỉ tính trên bình luận có vùng thật. Accuracy, Weighted-F1 và Macro-F1 thông thường của bộ này chấm BIO theo từng ký tự. Khi so hai lần chạy, luôn kiểm tra cùng `split`, `n`, `primary_unit` và `primary_metric`.

[Phân tích theo lớp](https://github.com/VietNguyen-21/CS221/blob/main/results/class_counts.csv) cho biết mô hình nhầm sang đâu (`fn_to`) và nhầm từ đâu (`fp_from`). [Bảng ghép cặp](https://github.com/VietNguyen-21/CS221/blob/main/results/paired_counts.csv) cho biết số mẫu chỉ một mô hình đúng. Không cộng dòng tổng với từng lớp. Trong từng lớp thật, chênh lệch Accuracy tương ứng chênh lệch Recall. Xem [sáu cặp](https://github.com/VietNguyen-21/CS221/blob/main/results/figures/01_pairs.png), [lớp HATE](https://github.com/VietNguyen-21/CS221/blob/main/results/figures/02_hate.png), [độc tính](https://github.com/VietNguyen-21/CS221/blob/main/results/figures/03_toxicity.png) và [bất đồng ViHSD](https://github.com/VietNguyen-21/CS221/blob/main/results/figures/04_disagreement.png). Đọc chiều phép trừ trên từng hình.

### 8.2. Quy trình chọn checkpoint

Checkpoint là bản lưu mô hình và bộ mã hóa tại một thời điểm huấn luyện. Mở `selection.json` để xem `criterion` (chỉ số chọn), `epochs` (điểm từng epoch), `selected_epoch` và `selected_step`. Với năm bộ phân loại, nhóm chọn Macro-F1 cao nhất trên dev. Với ViHOS, nhóm chọn Span Macro-F1 cao nhất trên dev. Nếu hai epoch bằng điểm, chọn epoch sớm hơn.

Ví dụ, nếu epoch 3 và epoch 6 cùng đạt điểm dev cao nhất, bản lưu của epoch 3 được chọn. Sau khi nạp lại và kiểm tra dev, lệnh `--lock-dev` tạo khóa ghi mã băm các tệp liên quan. Mọi thay đổi làm khóa không khớp đều phải được kiểm tra trước khi chấm test. Điểm test chỉ dùng để báo cáo.

### 8.3. Kiểm tra khả năng tái lập trên dev (tùy chọn)

Chỉ dùng khi có checkpoint đầy đủ và môi trường ở 7.1–7.2. Bước này kiểm tra một mô hình đã lưu, độc lập với việc huấn luyện ở 7.10 hoặc 7.11. Ví dụ dưới đây dùng kết quả mới của ViSoBERT trên UIT-ViHSD. Với gói lưu trữ, kiểm tra SHA-256 trước rồi thay `outputs/` bằng `archive/outputs/` nếu đã giải nén cả checkpoint.

1. Kiểm tra `data/processed/uit-vihsd/dev.jsonl` đúng phiên bản và thư mục nguồn có `checkpoint/` chứa mô hình, tokenizer, cùng hai tệp `resolved_config.json`, `selection.json` ở cấp thư mục lượt chạy.
2. **Kiểm tra SHA-256 trước khi nạp checkpoint.** Chọn một trong hai cách dưới đây theo nguồn kết quả.

**Lượt có khóa dev.** Chạy lệnh sau ở gốc dự án trên thư mục nguồn đầy đủ, trước khi chép sang `scratch/run`. Hàm `verify_lock` tính lại SHA-256 của các tệp trong `checkpoint/`, cấu hình, lựa chọn, điểm và dự đoán dev rồi đối chiếu với trường `sha256` trong `dev_lock.sha256.json` của chính lượt đó.

```text
python -B -c "from pathlib import Path; from src.artifacts import verify_lock; verify_lock(Path('outputs/uit-vihsd/visobert/seed_42')); print('PASS: dev lock')"
```

Chỉ tiếp tục khi thấy `PASS: dev lock`. Nếu khóa có sẵn nhưng kiểm tra lỗi, dừng và giữ nguyên thư mục để đối chiếu. Không tạo lại khóa.

**Gói lưu trữ không có khóa dev.** Kiểm tra ZIP theo [mục 6.4](#archive). Dùng manifest SHA-256 do nhóm bàn giao cho đúng bộ dữ liệu, mô hình và seed. So từng mã theo đường dẫn tương đối của `resolved_config.json`, `selection.json` và mọi tệp trong `checkpoint/`. Ví dụ, với `selection.json`, chạy `Get-FileHash -Algorithm SHA256 archive/outputs/uit-vihsd/visobert/seed_42/selection.json` trên PowerShell hoặc `sha256sum archive/outputs/uit-vihsd/visobert/seed_42/selection.json` trên Bash rồi so với dòng tương ứng trong manifest. Bỏ qua khác biệt chữ hoa và chữ thường. Nếu thiếu mã tham chiếu hoặc có mã khác, dừng và xin lại manifest hoặc tệp đúng từ nhóm.

3. Sau khi xác minh, chép `checkpoint/`, `resolved_config.json` và `selection.json` vào thư mục mới `scratch/run`. Giữ `metrics_dev.json` và `predictions_dev.jsonl` gốc ở nơi cũ để đối chiếu. Nếu tạo thư mục hoặc sao chép lỗi, dừng ngay.
4. Từ môi trường GPU đã kích hoạt, chạy khối tương ứng. Dùng shell mới sau khi kiểm tra để tải mô hình qua mạng trở lại.

**Windows PowerShell**

```powershell
$run = "outputs/uit-vihsd/visobert/seed_42"
New-Item -ItemType Directory -Path scratch/run -ErrorAction Stop
Copy-Item "$run/checkpoint" -Destination scratch/run -Recurse
Copy-Item "$run/resolved_config.json","$run/selection.json" -Destination scratch/run
$env:HF_HUB_OFFLINE = "1"
python -B -m src.evaluate --run-dir scratch/run --split dev
```

**Linux Bash**

```bash
run="outputs/uit-vihsd/visobert/seed_42"
mkdir -p scratch
mkdir scratch/run &&
cp -R "$run/checkpoint" "$run/resolved_config.json" "$run/selection.json" scratch/run/ &&
HF_HUB_OFFLINE=1 python -B -m src.evaluate --run-dir scratch/run --split dev
```

Đối chiếu hai tệp mới trong `scratch/run/` với bản gốc. Ghép dự đoán theo `sample_id` và so mọi trường, gồm cả `predicted_char_spans` khi kiểm ViHOS. Số đếm phải trùng, sai số tuyệt đối từng điểm tối đa `1e-6`. Dừng tại dev. Nếu gặp `Reloaded dev Macro-F1 differs from selection`, chương trình có thể dừng trước khi ghi tệp. Giữ log, không tăng ngưỡng, đổi batch để lấy kết quả khớp hoặc tiếp tục chấm test.

<a id="limits"></a>
### 8.4. Phạm vi đã kiểm tra và giới hạn thực nghiệm

| Phép kiểm | Kết quả và giới hạn |
|---|---|
| Kiểm gói công bố | Đạt trên Windows với Python 3.12.10 và PyYAML 6.0.4. Kiểm thử bổ sung với Python 3.12.14 cũng đạt. |
| Chấm lại dự đoán có sẵn | Theo [biên bản kết quả](https://github.com/VietNguyen-21/CS221/blob/main/results/README.md), 72/72 phép chấm CPU khớp khi thử ba thứ tự. Phép kiểm này không nạp mô hình. |
| Nạp lại dev | Windows, RTX 4060 Laptop, FP16, batch 8. Có 10/12 lượt khớp hoàn toàn. Theo [biên bản kết quả](https://github.com/VietNguyen-21/CS221/blob/main/results/README.md), hai lượt BamiBERT có trạng thái **PARTIAL** do khác 1/510 dự đoán trên SA-VLSP2016 và 2/2.672 trên UIT-ViHSD. Giữ điểm gốc trong [dev.csv](https://github.com/VietNguyen-21/CS221/blob/main/results/dev.csv). |
| Cài mới trên Windows (kiểm thử bổ sung) | Đã thử Python 3.12.14, Torch 2.15.0+cu132, Transformers 4.57.6 và một RTX 4060 Laptop. Tải tự động năm bộ, dùng CSV UIT-ViHSD có sẵn. Cả hai cách dựng dữ liệu ở 7.4 cho cùng fingerprint tổng. |
| Kiểm thử và chạy thử ở bản `4fe443d` | 71 bài mặc định đạt, hai bài ViHOS tùy chọn đạt khi bật riêng. Đã huấn luyện và chấm lại dev cho pilot BamiBERT trên UIT-VSMEC. |
| Kiểm tra ngoại tuyến ở bản `8150963` | Dựng lại 18 tập từ dữ liệu cục bộ, khớp toàn bộ fingerprint. [Mục 7.6](#tests) ghi nhận 75 bài mặc định và 2 bài ViHOS đạt. Lệnh `--dry-run` lập đủ 12 lượt, không thực hiện huấn luyện. |
| Benchmark từ bản tải sạch | Đã kiểm tra kế hoạch 12 lượt và kế hoạch riêng UIT-ViCTSD. Đã chạy trọn quy trình cho 3/12 lượt trên Windows. Chưa kiểm thử trực tiếp trên Linux hoặc macOS. |

#### Kiểm tra lại từ bản tải sạch ngày 18/12/2026

Trên Windows với Python 3.12.10, Torch 2.15.0+cu132, Transformers 4.57.6 và RTX 4060 Laptop, cả 18 tập dữ liệu khớp fingerprint tham chiếu. Ba lượt đầu của [benchmark](#benchmark) đã hoàn thành huấn luyện, nạp lại checkpoint trên dev, khóa dev và chấm test với seed 42.

| Bộ dữ liệu | Mô hình | Macro-F1 test công bố (%) | Macro-F1 test chạy lại (%) | Chênh lệch (điểm phần trăm) |
|---|---|---:|---:|---:|
| UIT-VSMEC | ViSoBERT | 62,61 | 62,85 | +0,23 |
| UIT-VSMEC | BamiBERT | 60,89 | 60,71 | −0,18 |
| UIT-ViHSD | ViSoBERT | 67,63 | 67,63 | 0,00 |

Chênh lệch bằng điểm chạy lại trừ điểm công bố, tính trước khi làm tròn. Chấm lại sáu tệp dự đoán dev và test trên CPU cho kết quả khớp hoàn toàn với các tệp điểm của ba lượt mới. Hai lượt UIT-VSMEC chọn epoch khác lần công bố. Cùng seed vẫn có thể cho điểm khác khi huấn luyện lại.

Đợt kiểm tra dừng chủ động trong lượt thứ tư. Khi chạy lại `--dry-run`, chương trình báo 3 lượt `COMPLETE` và 9 lượt `NEW`. Chưa kiểm tra bước tổng hợp 12 lượt mới ở mục 7.13 trong đợt này. [Bảng 3.1](#scores) giữ nguyên kết quả công bố của nhóm.

#### Giới hạn khi diễn giải kết quả

Nhóm đã xem điểm test cũ trước khi thay cả ba lượt BamiBERT của Quân bằng AdamW Fused và giữ cả ba kết quả mới, kể cả khi giảm. Chưa có tập test độc lập mới. Ba lượt này thiếu mã băm trọng số cục bộ và bản ghi khác biệt mã nguồn lúc chạy. Chín lượt ngoài Sơn thiếu bằng chứng độc lập về thời điểm khóa dev.

UIT-ViHSD có 804 câu test trùng văn bản train và UIT-ViCTSD có 11 câu. Các lượt dùng GPU, Torch và trình huấn luyện khác nhau. Một seed chưa đủ để kết luận về độ ổn định, ý nghĩa thống kê hoặc tác động riêng của optimizer.

<a id="errors"></a>
## 9. Xử lý lỗi thường gặp

| Hiện tượng | Cách kiểm tra và xử lý |
|---|---|
| `Repository not found` hoặc 403 | Mở liên kết trong trình duyệt, kiểm tài khoản, lời mời GitHub hoặc quyền UIT-ViHSD. Với ViHSD, đăng nhập và tải thủ công theo 7.3. |
| `git`, `py` hoặc `python3.12` không được nhận diện | Mở terminal mới sau khi cài. Kiểm tra `Get-Command git,py` trên Windows hoặc `command -v git python3.12` trên Linux/macOS rồi quay lại [mục 5.3](#install). |
| PowerShell chặn `Activate.ps1` | Chạy trực tiếp `& .\.venv\Scripts\python.exe -m pip check` hoặc đổi sang `.venv-gpu`. Áp dụng cùng cách cho các lệnh Python tiếp theo. |
| `No module named src` hoặc `scripts` | Chạy `git rev-parse --show-toplevel`, chuyển đến thư mục được in ra. Dùng `python -m` như ví dụ. |
| Thiếu `yaml`, `torch` hoặc thư viện khác | Kiểm `python -m pip --version` và `python -c "import sys; print(sys.executable)"`. Cài lại theo 6.2 hoặc 7.2 trong đúng môi trường. |
| `No matching distribution found` | Kiểm tra Python 3.12.10 64 bit, hệ điều hành, kết nối và kho wheel ở 7.2. Nếu phiên bản không tương thích, lưu log và thông báo cho nhóm trước khi thay cấu hình. |
| `CUDA single device: False` hoặc hết VRAM | Xem `nvidia-smi`, chọn một GPU trống, đóng tác vụ GPU của mình nếu cần, chạy lại kiểm tra 7.2. Đổi batch hoặc FP16 sẽ làm khác giao thức. |
| `pending_manual_download`, `bad/missing splits` | Kiểm tra tên CSV, tiêu đề cột và bộ còn thiếu ở [7.3](#data). Nếu đã tạo đầu ra dở, giữ bản cũ và dựng lại trong bản sao sạch theo [7.4](#build). Kiểm tra fingerprint bằng lệnh ở [7.9](#plan). |
| `Fingerprint mismatch` hoặc SHA sai | Kiểm đúng phiên bản, thứ tự dòng, định dạng và nguồn tải. Giữ tệp lỗi để đối chiếu, không sửa mã băm tham chiếu. |
| Pytest báo thiếu JSONL hoặc `FileNotFoundError` | Kiểm tra đã làm xong 7.4 và có đủ sáu bộ. Các tệp trong `data/examples/` chỉ đủ cho pilot. |
| `test_pilot_fingerprints_match_and_reproducible` báo khác byte trên Windows | Chạy `git ls-files --eol data/examples/uit-vsmec`. Nếu tệp JSONL hiện `i/lf` và `w/crlf`, tạo bản sao mới với `--config core.autocrlf=false` theo 5.4. Cần thấy `w/lf`. Giữ nguyên bản cũ, chép các thư mục CSV từ `data/raw/` sang đúng vị trí trong bản mới, rồi làm lại 7.4 với `--no-download` và 7.6. |
| Không tải được tokenizer khi chạy pytest | Kiểm tra kết nối Hugging Face và chế độ ngoại tuyến. Mở terminal mới, kích hoạt lại môi trường và thử lại. |
| `CONFLICT`, `FileExistsError` hoặc `Lock mismatch` | Giữ lượt cũ và log. Dùng thư mục đích mới khi tổng hợp hoặc bản sao sạch khi chạy lại. `COMPLETE` chỉ báo đã qua kiểm tra sơ bộ và sẽ được bỏ qua. |
| `Mismatched sample_id sets` hoặc sai nhãn | Kiểm việc ghép đúng bộ, đúng dev/test và đúng phiên bản dự đoán. Không tự đổi ID hoặc nhãn để vượt kiểm tra. |
| Điểm dev nạp lại khác lúc chọn | Dừng trước khi khóa hoặc chấm test. Xem mục 8.3 và lưu phiên bản GPU, Torch, Transformers cùng thông báo sai khác. |

### Khi mất mạng, mất điện hoặc hết bộ nhớ giữa chừng

1. Giữ nguyên thư mục đầu ra và lưu thông báo lỗi cuối cùng. Mở lại terminal, về thư mục gốc, kích hoạt `.venv-gpu` và chọn GPU theo 7.1. Nếu hết VRAM, dùng `nvidia-smi` để kiểm tra bộ nhớ trống trước khi thử tiếp.
2. Nếu lỗi xảy ra khi tải CSV, kiểm tra đúng nguồn, tên tệp và kích thước. Trình tải có thể bỏ qua tệp đã có dữ liệu dù tải chưa đủ. Giữ bản tải dở riêng, tải lại tệp cần thiết trong một bản sao sạch và kiểm tra fingerprint ở 7.4. Nếu lỗi khi tải mô hình, kiểm tra kết nối và phiên bản ở 7.7.
3. Chạy lại `python -m scripts.run_benchmark --dry-run`. Nếu chỉ chạy UIT-ViCTSD, giữ bộ lọc `--dataset uit-victsd --model visobert`. Đọc trạng thái từng lượt.

| Trạng thái | Bước tiếp theo |
|---|---|
| `NEW` | Chưa có thư mục kết quả chính thức. Nếu lượt này bị ngắt trong lúc train, lượt đó sẽ huấn luyện từ đầu. |
| `COMPLETE` | Chương trình bỏ qua lượt đã qua kiểm tra sơ bộ. Không chạy lại thủ công vào thư mục đó. |
| `CONFLICT` | Có đầu ra chưa hoàn chỉnh. Đối chiếu cây tệp ở 7.12 để tìm bước bị ngắt. Giữ bản cũ và dùng bản sao sạch nếu cần thực hiện lại. |
| `Lock mismatch` | Dừng. Kiểm tra checkpoint, cấu hình, lựa chọn và kết quả dev với bản lưu tin cậy. Không tạo lại khóa để hợp thức hóa tệp đã thay đổi. |

Chỉ chạy lại lệnh `--execute` tương ứng khi các lượt đều là `NEW` hoặc `COMPLETE`, danh sách tập lỗi rỗng và CUDA nhận đúng một thiết bị. Lệnh này tiếp tục theo từng lượt, không khôi phục trạng thái giữa một epoch.

Khi cần hỗ trợ, gửi nhóm hệ điều hành, mã commit từ `git rev-parse HEAD`, bước đang chạy, lệnh và phần lỗi đã ẩn thông tin cá nhân. Không gửi token, dữ liệu thô hoặc dự đoán riêng lên GitHub. Khi hoàn tất, chạy `deactivate` nếu đã kích hoạt venv. Lệnh này giữ nguyên tệp và môi trường để sử dụng lần sau.

<a id="references"></a>
## 10. Tài liệu tham khảo và trích dẫn

- Nguyen và cộng sự (2023), [ViSoBERT: A Pre-Trained Language Model for Vietnamese Social Media Text Processing](https://aclanthology.org/2023.emnlp-main.315/), EMNLP 2023. Có thể lấy BibTeX từ trang ACL Anthology.
- Thẻ mô hình và hướng dẫn sử dụng trọng số của [UIT NLP](https://huggingface.co/uitnlp/visobert) và [Qualcomm AI Research](https://huggingface.co/Qualcomm-AI-Research/BamiBERT).
- Khi sử dụng lại dữ liệu, mở từng nguồn ở [mục 7.3](#data), đọc điều khoản và trích dẫn công trình gốc tương ứng. Với SA-VLSP2016, xem thêm [nguồn VLSP](https://vlsp.org.vn/resources-vlsp2016). Không phân phối lại dữ liệu, dự đoán hoặc trọng số nếu chưa có quyền.
- Tài liệu dự án gồm [giao thức đánh giá](https://github.com/VietNguyen-21/CS221/blob/main/docs/evaluation_protocol.md), [ViHOS](https://github.com/VietNguyen-21/CS221/blob/main/docs/vihos.md), [UIT-ViCTSD](https://github.com/VietNguyen-21/CS221/blob/main/docs/uit-victsd.md) và [nguồn số liệu](https://github.com/VietNguyen-21/CS221/blob/main/results/sources.csv).

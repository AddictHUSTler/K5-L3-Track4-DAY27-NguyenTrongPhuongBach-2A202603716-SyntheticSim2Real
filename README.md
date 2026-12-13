# Lab Day 27 (Buổi 12): Dữ liệu sinh có thật sự cứu được model ở ca hiếm?

AI20K K5, L3–L4, Giai đoạn 2, Track 4, Buổi 12: Mô phỏng, Sim2Real và Real2Sim. Hình thức: **cá nhân**, fork repo công khai, hoàn thiện mã và báo cáo, đẩy kết quả lên fork **Public** và nộp đường dẫn lên LMS.

Bộ phát hiện người đi bộ và xe đạp (`det-v1`) của robot giao hàng trong khuôn viên trường đạt Recall trên 90 % vào ban ngày quang đãng (`day_clear`), nhưng rớt mạnh vào ban đêm trời mưa (`night_rain` — chỉ còn khoảng 20–45 %). Thu thập và gán nhãn đủ dữ liệu thật cho ca hiếm mất quá nhiều thời gian vận hành. Đội dữ liệu cung cấp hai nguồn bổ sung:

1. **`gen_pool` (dữ liệu AI sinh có điều kiện):** 640 mẫu cảnh đêm mưa, nhưng lẫn nhãn ảo giác (vẽ thiếu vật, lệch hộp giới hạn, vẽ thừa vật không nhãn), mẫu gần trùng lặp và một số mẫu rò rỉ từ tập kiểm định.
2. **`sim_pool` (dữ liệu từ 3D Simulator):** 420 mẫu có nhãn chính xác tuyệt đối, nhưng đặc trưng mô phỏng quá "sạch", lệch thang đo và thiếu hiện tượng rớt tín hiệu cảm biến dưới mưa (*Sim-to-Real gap*).

Trong lab này, bạn xây dựng quy trình lọc dữ liệu AI sinh và hiệu chỉnh đặc trưng mô phỏng bằng Python và NumPy (chạy trên CPU laptop trong vài giây). Sau đó, bạn chọn tỷ lệ trộn tối ưu trong cùng ngân sách huấn luyện để tạo ứng viên **`det-v2`**, bàn giao cho buổi kiểm định vòng kín kế tiếp. Gói dữ liệu được sinh riêng theo `MSHV.txt`.

## Thời lượng và điểm

- Thời lượng trên lớp: 180–240 phút (10 phút khởi động với demo trực quan, khoảng 180–210 phút làm CP0–CP6 theo bảng thời lượng trong [CHECKPOINTS.md](CHECKPOINTS.md), phần còn lại để kiểm tra hồ sơ nộp).
- Điểm phần chính gồm **70 điểm máy chấm (D)** và **30 điểm giảng viên chấm (J)**. Phần mở rộng (stretch) cộng tối đa +10 điểm; tổng điểm cuối không vượt quá 100. Chi tiết tại [RUBRIC.md](RUBRIC.md).
- Điểm D chính thức được chấm bằng cách chạy lại mã trong `starter/`: **55 điểm** trên bộ kiểm thử ẩn và 5 gói dữ liệu ẩn `H1–H5`; **15 điểm** cho *thử thách mở* `build_v2_recipe` (cuối `starter/mixing.py`), chấm trên gói Release Pack `E1–E5` mà giảng viên phát cuối buổi (`t4d27-final-eval-pack.zip`, không nằm trong repo này). Bạn chạy `python evaluate.py` để tự kiểm tra trên hai bộ dữ liệu kiểm thử mẫu công khai (fixture) P1, P2; khi đã có gói Release Pack, chạy thêm `python evaluate.py --pack <đường-dẫn-tới-tệp-zip>`.

## Mục tiêu học tập

| # | Kết quả làm được sau bài lab | Kiểm tra tại |
|---|---|---|
| LO1 | Đo hiệu năng theo từng lát cắt (`slice`); phát hiện và loại bỏ hiện tượng thổi phồng điểm kiểm định do chia tập theo khung thay vì theo cảnh (`scene_id`) | CP1 (`starter/audit.py`) |
| LO2 | Xây dựng cổng kiểm chứng độ tin cậy nhãn (`Label Trust`) bằng IoU với detector độc lập và đánh giá chất lượng lọc trên tập kiểm tay | CP2 (`starter/label_trust.py`) |
| LO3 | Khử mẫu rò rỉ tập kiểm định và mẫu gần trùng bằng độ tương đồng cosine; tính cỡ mẫu hiệu dụng Kish (`ESS`) khi nhân bản ca hiếm | CP3 (`starter/curation.py`) |
| LO4 | Ước lượng khoảng cách Sim-to-Real từ log đêm mưa thật chưa gán nhãn và áp dụng Domain Randomization có mục tiêu (`Targeted DR`) | CP4 (`starter/sim_adapt.py`) |
| LO5 | Thiết lập phép trộn dữ liệu cùng ngân sách (`same-budget mixing`) và chọn tỷ lệ trộn `α*` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ nhóm ban ngày | CP5 (`starter/mixing.py`) |
| LO6 | Dùng kiểm thử đơn vị để phát hiện và sửa 4 lỗi kỹ thuật cài sẵn (`B1`, `B2`, `B3`, `B4`) | CP1, CP2, CP4, CP5 |

## Liên kết với các ngày khác

- **Nhận từ các buổi trước:** Buổi 03–05 cung cấp khái niệm IoU, phân tích theo lát cắt (`slice`), chia dữ liệu không rò rỉ và đặc trưng backbone (`embedding`). Lab không yêu cầu GPU huấn luyện lại backbone mà làm việc trực tiếp trên vector đặc trưng 32 chiều (kích thước mỗi mẫu là 32) và hộp giới hạn đã trích sẵn.
- **Bàn giao cho buổi sau (Day 28 · Buổi 13):** Lệnh `python run.py all` xuất tệp `results/candidate_v2.json` ghi nhận cấu hình và hiệu năng theo lát cắt của `det-v2`. Ở Buổi 13, ứng viên `v2` này sẽ được đưa vào quy trình phát lại nhật ký, kiểm thử vòng kín và cổng phát hành.

## Đọc theo thứ tự

1. [RULES.md](RULES.md): danh sách tệp được sửa, tệp đóng băng (`FROZEN.sha256`), quy định dùng AI.
2. [SETUP.md](SETUP.md) và [ENVIRONMENT.md](ENVIRONMENT.md): tạo fork Public, cài đặt môi trường và sinh dữ liệu theo MSHV.
3. [CHECKPOINTS.md](CHECKPOINTS.md) và [GUIDE.md](GUIDE.md): trình tự làm bài từ CP0 đến CP6 và gợi ý gỡ lỗi.
4. [RUBRIC.md](RUBRIC.md) và [BENCHMARK.md](BENCHMARK.md): biểu điểm, định nghĩa chỉ số và ngưỡng đánh giá.
5. [SUBMISSION.md](SUBMISSION.md): quy trình kiểm tra, đẩy lên fork Public và nộp link lên LMS.
6. Tra cứu khi cần: [data/README.md](data/README.md) (mô tả dữ liệu), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (luồng xử lý), [docs/CONTRACTS.md](docs/CONTRACTS.md) (danh sách hàm cần cài), [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) (xử lý sự cố), [docs/STRETCH.md](docs/STRETCH.md) (phần cộng điểm).

## Chuẩn bị trước buổi học

- Fork repo này sang tài khoản GitHub cá nhân ở chế độ **Public** (chi tiết tại [SETUP.md](SETUP.md)).
- Cài sẵn Python 3.11–3.13 (khuyến nghị 3.12) và chạy `make setup` để cài 3 gói ghim phiên bản (`numpy`, `matplotlib`, `pytest`). Không cần GPU, Docker hay khoá API.

## Bắt đầu nhanh

```bash
make setup                          # Windows không có make: xem SETUP.md
source .venv/bin/activate           # Windows PowerShell: .venv\Scripts\Activate.ps1
python -c "open('MSHV.txt','w').write('20241234')"   # thay 20241234 bằng MSHV của bạn
python run.py gen-data              # sinh gói dữ liệu riêng vào data/my_data/
python run.py init-report           # tạo submission/REPORT.md và REFLECTION.md
python run.py preflight             # kiểm tra môi trường
```

## Các bước thực hiện

| Bước | Lệnh tự kiểm tra | Tệp làm việc | Đầu ra chính |
|---|---|---|---|
| CP0 | `python run.py check CP0` | `MSHV.txt`, `submission/REPORT.md` | 5 dự đoán ban đầu trước khi chạy thí nghiệm |
| CP1 | `python run.py check CP1` | `starter/audit.py` (+ sửa `B1`) | `results/cp1_audit.json`, `fig_cp1_slices.png` |
| CP2 | `python run.py check CP2` | `starter/label_trust.py` (+ sửa `B2`) | `results/cp2_label_trust.json` |
| CP3 | `python run.py check CP3` | `starter/curation.py` | `results/cp3_curation.json`, `fig_cp3_funnel.png` |
| CP4 | `python run.py check CP4` | `starter/sim_adapt.py` (+ sửa `B3`) | `results/cp4_sim_adapt.json`, `fig_cp4_sim_dr.png` |
| CP5 | `python run.py check CP5` | `starter/mixing.py` (+ sửa `B4`) | `results/cp5_mixing.json`, `candidate_v2.json`, `fig_cp5_mixing.png` |
| CP6 | `python run.py all && python evaluate.py && python run.py submit-check` | `submission/REPORT.md`, `REFLECTION.md` | Hồ sơ hoàn chỉnh trên fork Public |

## Sản phẩm cần nộp

- `MSHV.txt` và 5 tệp mã đã hoàn thiện trong `starter/` (gồm cả hàm thử thách mở `build_v2_recipe` nếu bạn làm).
- Toàn bộ tệp kết quả JSON và biểu đồ PNG trong `results/` do `python run.py all` sinh ra (kèm `run_status.json`).
- `submission/REPORT.md` và `submission/REFLECTION.md` đã điền đầy đủ (không còn ô `_(điền)_`).

## Cấu trúc repo

```text
.
├── README.md SETUP.md ENVIRONMENT.md GUIDE.md CHECKPOINTS.md RUBRIC.md
├── SUBMISSION.md RULES.md BENCHMARK.md REPORT_TEMPLATE.md REFLECTION_TEMPLATE.md
├── pyproject.toml uv.lock requirements.lock Makefile FROZEN.sha256
├── run.py                  # CLI điều phối duy nhất của lab
├── evaluate.py             # chấm thử công khai trên fixture P1, P2
├── lib/                    # thư viện đọc/ghi dữ liệu, huấn luyện tầng phân loại cuối (head) và vẽ biểu đồ (FROZEN)
├── data/                   # generate.py (bộ sinh dữ liệu theo MSHV, FROZEN) và README.md
├── docs/                   # ARCHITECTURE, CONTRACTS, STRETCH, TROUBLESHOOTING
├── starter/                # 5 tệp học viên sửa: audit, label_trust, curation, sim_adapt, mixing
├── tests/                  # bộ pytest công khai và fixtures/P1, P2 (FROZEN)
├── results/                # đầu ra JSON và PNG theo dõi bằng Git
└── submission/             # REPORT.md và REFLECTION.md của học viên
```

## Quy định

Chỉ sửa các tệp được liệt kê trong [RULES.md](RULES.md) (`MSHV.txt`, `starter/*.py`, `submission/*.md`, và `stretch/` nếu làm phần mở rộng). Mọi tệp trong `FROZEN.sha256` được kiểm tra tự động khi nộp và khi chấm điểm.

## Nộp bài

Đẩy toàn bộ mã, `results/` và `submission/` lên repo fork **Public** trên GitHub cá nhân, kiểm tra chế độ hiển thị công khai ở cửa sổ ẩn danh và nộp URL repo kèm mã SHA commit 40 ký tự lên LMS theo hướng dẫn tại [SUBMISSION.md](SUBMISSION.md).

## Xử lý sự cố

Xem [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) hoặc chạy `python run.py hint CP<n>` khi một checkpoint báo chưa đạt.

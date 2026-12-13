# Cài đặt và chuẩn bị · Lab Day 27 (`t4d27`)

## Bước 0 · Tạo fork Public

1. Mở trang GitHub của repo bài lab trên tổ chức lớp và bấm **Fork**.
2. Ngay trên màn hình tạo fork, sửa ô **Repository name** theo mẫu trong [SUBMISSION.md](SUBMISSION.md) (dùng MSHV của bạn), rồi bấm **Create fork**. Kiểm tra nhãn **Public** cạnh tên repo để giảng viên và hệ thống chấm truy cập được.
3. Clone bản fork về máy cá nhân:

```bash
git clone https://github.com/<tai-khoan-cua-hoc-vien>/<ten-repo-fork>.git
cd <ten-repo-fork>
```

## Bước 1 · Cài môi trường Python

Cần Python `3.11`–`3.13` (tham chiếu `3.12`). Dung lượng tải gói khoảng 45 MB (`numpy`, `matplotlib`, `pytest`), không cần GPU hay Docker:

```bash
make setup
```

Nếu trên Windows không có `make`, chạy trực tiếp:

```bash
uv sync --locked
# hoặc dùng venv chuẩn:
python -m venv .venv
.venv\Scripts\python -m pip install --require-hashes -r requirements.lock
```

## Bước 2 · Kích hoạt môi trường, ghi MSHV và kiểm tra preflight

Kích hoạt môi trường ảo vừa tạo (nếu bỏ qua bước này, `python run.py ...` có thể báo `ModuleNotFoundError: No module named 'numpy'`):

- macOS / Linux: `source .venv/bin/activate`
- Windows PowerShell: `.venv\Scripts\Activate.ps1` (hoặc chạy mọi lệnh bằng `.venv\Scripts\python ...`)

`MSHV.txt` chỉ chứa đúng một dòng là mã số học viên (4–20 ký tự chữ/số, không có dấu ngoặc kép). Cách ghi chạy được trên mọi hệ điều hành (thay `20241234` bằng MSHV của bạn), hoặc bạn tự mở tệp bằng trình soạn thảo văn bản:

```bash
python -c "open('MSHV.txt','w').write('20241234')"
python run.py gen-data
python run.py init-report
python run.py preflight
```

Khi tất cả các dòng đều in `ĐẠT`, môi trường đã sẵn sàng cho buổi thực hành.

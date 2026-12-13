# Cài đặt và chuẩn bị · Lab Day 27 (`t4d27`)

## Bước 0 · Tạo fork Public

1. Mở trang GitHub của repo bài lab trên tổ chức lớp và bấm **Fork**.
2. Đặt tên fork theo mẫu trong [SUBMISSION.md](SUBMISSION.md), giữ chế độ hiển thị là **Public** để giảng viên và hệ thống chấm truy cập được.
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

## Bước 2 · Ghi MSHV và kiểm tra preflight

```bash
echo "20241234" > MSHV.txt      # điền đúng mã số học viên
python run.py gen-data
python run.py init-report
python run.py preflight
```

Khi tất cả các dòng đều in `ĐẠT`, môi trường đã sẵn sàng cho buổi thực hành.

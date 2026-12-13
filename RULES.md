# Nội quy làm bài · Lab Day 27 (`t4d27`)

## 1. Tệp được phép sửa và tệp đóng băng

- **Được phép sửa:** `MSHV.txt`, các tệp trong `starter/` (`audit.py`, `label_trust.py`, `curation.py`, `sim_adapt.py`, `mixing.py`), các tệp báo cáo trong `submission/` (`REPORT.md`, `REFLECTION.md`), thư mục `stretch/` và `submission/STRETCH.md` (nếu làm phần mở rộng).
- **Không được sửa (FROZEN):** Toàn bộ các tệp có mặt trong `FROZEN.sha256` (`lib/*`, `data/generate.py`, `run.py`, `evaluate.py`, `tests/*`, `pyproject.toml`, `uv.lock`, `requirements.lock`, `Makefile`, `REPORT_TEMPLATE.md`, `REFLECTION_TEMPLATE.md`).

## 2. Quy định sử dụng công cụ AI

- Được phép dùng trợ lý AI để tra cứu cú pháp NumPy, giải thích khái niệm thống kê hoặc hỗ trợ đọc thông báo lỗi pytest.
- Mọi công cụ AI đã sử dụng và cách tự kiểm chứng kết quả phải được khai báo trung thực trong `submission/REFLECTION.md`.
- Học viên chịu trách nhiệm giải thích mọi dòng mã trong `starter/` và số liệu trong `REPORT.md` khi giảng viên gọi vấn đáp ngẫu nhiên (3 phút/người).

## 3. Điều kiện không công nhận bài nộp

- Sửa tệp trong `FROZEN.sha256` hoặc can thiệp thủ công vào các tệp JSON/PNG trong `results/`.
- Sao chép mã nguồn hoặc nộp kết quả sinh từ `MSHV.txt` của học viên khác.
- Để lộ khoá bí mật (API key, personal access token) trong repo công khai.

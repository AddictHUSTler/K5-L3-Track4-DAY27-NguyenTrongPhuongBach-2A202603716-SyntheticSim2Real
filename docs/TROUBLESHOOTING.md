# Xử lý sự cố thường gặp · Lab Day 27 (`t4d27`)

| Triệu chứng | Nguyên nhân phổ biến | Cách khắc phục |
|---|---|---|
| `preflight` báo thiếu `data/my_data` hoặc lệch MSHV | Chưa chạy `gen-data` sau khi sửa `MSHV.txt` | Chạy `python run.py gen-data` |
| `test_cp2_label_trust.py` trượt ở các cặp hộp không giao nhau | Có thể còn lỗi cài sẵn `B2` trong `box_area` | Tự kiểm tra `box_area` với hộp có chiều rộng hoặc chiều cao âm; đọc `python run.py hint CP2` |
| `test_cp4_sim_adapt.py` báo `Targeted DR` không vượt `Sim gốc` | Có thể còn lỗi cài sẵn `B3` trong `channel_mean_std`, hoặc ước lượng thống kê của kênh thật chưa tách các ô bị rớt tín hiệu | Kiểm tra `channel_mean_std` trả về thống kê theo từng chiều hay chỉ một số; đọc `python run.py hint CP4` |
| `submit-check` báo `starter/ đã đổi` hoặc `results/ đã đổi` | Đã sửa code sau lần chạy `all` cuối cùng | Chạy lại `python run.py all` rồi kiểm lại bằng `python run.py submit-check` |
| `submit-check` báo `tệp frozen bị sửa` | Vô tình sửa tệp trong `lib/`, `tests/`, `run.py`... | Chạy `git checkout -- <đường-dẫn-tệp>` để khôi phục bản gốc |

# Xử lý sự cố thường gặp · Lab Day 27 (`t4d27`)

| Triệu chứng | Nguyên nhân phổ biến | Cách khắc phục |
|---|---|---|
| `preflight` báo thiếu `data/my_data` hoặc lệch MSHV | Chưa chạy `gen-data` sau khi sửa `MSHV.txt` | Chạy `python run.py gen-data` |
| `test_cp2_label_trust.py` trượt ở các cặp hộp không giao nhau | Chưa sửa lỗi `B2` trong `box_area` (nhân hai cạnh âm thành diện tích dương) | Dùng `np.maximum(0.0, ...)` cho chiều rộng và chiều cao |
| `test_cp4_sim_adapt.py` báo `Targeted DR` không vượt `Sim gốc` | Chưa sửa lỗi `B3` trong `channel_mean_std` hoặc tính `real_active_mean` gộp cả các ô bị rớt bằng `0` | Sửa `axis=0` ở `channel_mean_std` và chỉ tính mean/std trên phần tử `|x| > zero_tol` |
| `submit-check` báo `starter/ đã đổi` hoặc `results/ đã đổi` | Đã sửa code sau lần chạy `all` cuối cùng | Chạy lại `python run.py all` rồi kiểm lại bằng `python run.py submit-check` |
| `submit-check` báo `tệp frozen bị sửa` | Vô tình sửa tệp trong `lib/`, `tests/`, `run.py`... | Chạy `git checkout -- <đường-dẫn-tệp>` để khôi phục bản gốc |

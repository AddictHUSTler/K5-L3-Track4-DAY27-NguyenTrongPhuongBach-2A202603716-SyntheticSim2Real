# Dữ liệu Lab Day 27 (`t4d27`)

Thư mục này chứa bộ sinh dữ liệu tất định `generate.py`. Khi học viên ghi mã số học viên vào `MSHV.txt` và chạy:

```bash
python run.py gen-data
```

chương trình tạo thư mục `data/my_data/` (được `.gitignore` bỏ qua, không đẩy lên Git) gồm:

- `real_pool.npz`: đặc trưng backbone 32 chiều của tập dữ liệu thật, kèm `slice_id` (`0: day_clear`, `1: day_occluded`, `2: night_clear`, `3: night_rain`), `scene_id`, mặt nạ chia tập đúng (`honest_val_mask`), mặt nạ chia sai theo khung của nhóm trước (`leaky_val_mask`), và 90 khung `unlabeled_night_rain_emb` chưa có nhãn người gán.
- `gen_pool.npz`: 640 mẫu dữ liệu AI sinh có điều kiện cho ca đêm mưa, kèm `prompt_boxes`, `verifier_boxes`, `verifier_scores`, `ghost_count`, và 60 mẫu kiểm toán tay (`audit_mask`, `audit_is_clean`).
- `sim_pool.npz`: 420 mẫu render từ 3D simulator có nhãn sạch nhưng chưa hiệu chỉnh khoảng cách mô phỏng–thực tế.
- `meta.json`: MSHV, phiên bản bộ sinh và mã băm SHA-256 của 3 tệp dữ liệu.

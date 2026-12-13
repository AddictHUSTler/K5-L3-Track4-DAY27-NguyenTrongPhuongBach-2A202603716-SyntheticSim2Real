# Hợp đồng giao diện và dữ liệu · Lab Day 27 (`t4d27`)

## 1. Tệp học viên sửa

- `MSHV.txt`
- `starter/audit.py`: `optimism_gap` (sửa `B1`), `slice_metrics`, `check_scene_leakage`, `group_scene_split`
- `starter/label_trust.py`: `box_area` (sửa `B2`), `box_iou`, `filter_label_trust`, `audit_filter_quality`
- `starter/curation.py`: `cosine_sim_matrix`, `dedup_and_decontaminate`, `effective_sample_size`, `select_informative_budget`
- `starter/sim_adapt.py`: `channel_mean_std` (sửa `B3`), `sanitize_sim_pool`, `estimate_real_gap`, `apply_targeted_dr`
- `starter/mixing.py`: `expected_calibration_error` (sửa `B4`), `make_same_budget_mix`, `select_mix_ratio`, `calibrate_decision_threshold`, và thử thách mở `build_v2_recipe`
- `submission/REPORT.md`, `submission/REFLECTION.md`

## 2. Mã thoát CLI (`run.py` và `evaluate.py`)

- `0`: hoàn thành / đạt điều kiện kiểm tra (với `evaluate.py`: chạy xong không có lỗi thực thi).
- `1`: chưa đạt tiêu chí kiểm tra hoặc có hàm ném ngoại lệ thực thi.
- `2`: sai tham số dòng lệnh hoặc thiếu điều kiện môi trường cơ bản.

## 3. Hợp đồng liên ngày (`results/candidate_v2.json` → Day 28 / Buổi 13)

`results/candidate_v2.json` lưu `model_id`, `mshv`, `selected_alpha`, `val_per_slice`, `weights` và `bias` của ứng viên `det-v2`, minh hoạ gói bàn giao từ đội dữ liệu/huấn luyện sang đội kiểm thử vòng kín ở Buổi 13.

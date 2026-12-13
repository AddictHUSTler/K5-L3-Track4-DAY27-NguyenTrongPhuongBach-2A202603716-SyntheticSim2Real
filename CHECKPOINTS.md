# Lộ trình Checkpoint · Lab Day 27 (`t4d27`)

| Checkpoint | Thời lượng gợi ý | Việc cần làm | Sản phẩm / Tệp | Tự kiểm tra | Commit gợi ý |
|---|---|---|---|---|---|
| **CP0** | 15 phút | Ghi `MSHV.txt`, chạy `gen-data`, `init-report`, điền 5 dự đoán vào mục 1 của `submission/REPORT.md` | `MSHV.txt`, `submission/REPORT.md` | `python run.py check CP0` → `ĐẠT` | `CP0: predictions` |
| **CP1** | 30 phút | Sửa lỗi `B1` và cài `slice_metrics`, `check_scene_leakage`, `group_scene_split` | `starter/audit.py` | `python run.py check CP1` → `ĐẠT` | `CP1: slice audit and leakage` |
| **CP2** | 35 phút | Sửa lỗi `B2` và cài `box_iou`, `filter_label_trust`, `audit_filter_quality` | `starter/label_trust.py` | `python run.py check CP2` → `ĐẠT` | `CP2: label trust filter` |
| **CP3** | 35 phút | Cài `cosine_sim_matrix`, `dedup_and_decontaminate`, `effective_sample_size`, `select_informative_budget` | `starter/curation.py` | `python run.py check CP3` → `ĐẠT` | `CP3: dedup, ESS and budget` |
| **CP4** | 35 phút | Sửa lỗi `B3` và cài `sanitize_sim_pool`, `estimate_real_gap`, `apply_targeted_dr` | `starter/sim_adapt.py` | `python run.py check CP4` → `ĐẠT` | `CP4: sanitize and targeted DR` |
| **CP5** | 35 phút | Sửa lỗi `B4` và cài `make_same_budget_mix`, `select_mix_ratio`, `calibrate_decision_threshold`; thử thách mở (không bắt buộc để chạy `run.py all`): `build_v2_recipe` | `starter/mixing.py` | `python run.py check CP5` → `ĐẠT` | `CP5: mixing and calibration` |
| **CP6** | 25 phút | Chạy `python run.py all`, hoàn thành `REPORT.md` & `REFLECTION.md`, chạy `evaluate.py` và `submit-check` | `results/*`, `submission/*` | `python run.py submit-check` → `SẴN SÀNG NỘP` | `CP6: final report and results` |

## Quy tắc khi bị chậm tiến độ

- Mỗi checkpoint có bộ test độc lập (`tests/test_cp<N>_*.py`). Nếu kẹt ở một hàm quá 15 phút, chạy `python run.py hint CP<n>` để xem gợi ý chi tiết.
- Ở CP5, hãy ưu tiên hoàn thành `make_same_budget_mix` và `select_mix_ratio` để `python run.py all` xuất đủ bảng số liệu trước khi viết nhận xét trong `submission/REPORT.md`. `build_v2_recipe` là thử thách mở (15 điểm, chấm trên gói Release Pack cuối buổi do giảng viên phát), hãy làm sau khi các hàm còn lại đã đạt.

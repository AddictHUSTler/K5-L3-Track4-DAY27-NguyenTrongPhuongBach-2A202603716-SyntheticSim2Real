# Rubric (100 điểm) · Lab Day 27 (`t4d27`)

Điểm cuối = `min(100, core + bonus)`, thấp nhất là 0. Phần `core` gồm 70 điểm máy chấm (D) và 30 điểm giảng viên chấm (J); phần `bonus` (stretch) tối đa +10 điểm.

## D · Điểm máy chấm (70 điểm)

Máy chấm chạy lại các hàm trong `starter/` của bài nộp trên bộ kiểm thử ẩn và 5 gói dữ liệu ẩn `H1–H5` (không tin các tệp có sẵn trong `results/`). Riêng thử thách mở `build_v2_recipe` (15 điểm) chấm trên gói Release Pack `E1–E5` do giảng viên phát cuối buổi. Bạn chạy `python evaluate.py` để tự kiểm tra trên hai bộ dữ liệu kiểm thử mẫu (fixture) công khai `P1, P2`.

| Dòng | Tiêu chí | Điểm | Cách chấm |
|---|---|---|---|
| **R1** | CP1 (`audit.py`): `slice_metrics` (2), `check_scene_leakage` (2), `group_scene_split` (3) | **7** | chạy lại hàm trên ca kiểm thử ẩn |
| **R2** | CP2 (`label_trust.py`): `box_iou` (3), `filter_label_trust` (3), `audit_filter_quality` (2) | **8** | chạy lại hàm trên ca kiểm thử ẩn |
| **R3** | CP3 (`curation.py`): `cosine_sim_matrix` (2), `dedup_and_decontaminate` (3), `effective_sample_size` (2), `select_informative_budget` (3) | **10** | chạy lại hàm trên ca kiểm thử ẩn |
| **R4** | CP4 (`sim_adapt.py`): `sanitize_sim_pool` (3), `estimate_real_gap` (3); `apply_targeted_dr` tăng Recall đêm mưa ≥ +25 điểm % trên `H1–H5` (6) | **12** | chạy lại hàm trên test và `H1–H5` |
| **R5** | CP5 (`mixing.py`): `make_same_budget_mix` (3), `select_mix_ratio` (3), `calibrate_decision_threshold` (4), **Thử thách mở `build_v2_recipe` chấm phân bậc liên tục trên gói Release Pack cuối buổi `E1–E5` (15)** | **25** | chạy `evaluate.py --pack t4d27-final-eval-pack.zip` |
| **R6** | Đã phát hiện và sửa đúng 4 lỗi cài sẵn `B1`–`B4`, mỗi lỗi 2 điểm | **8** | chạy lại hàm trực tiếp |

- Khi chấm chính thức bằng grader ẩn, bốn hàm `B1–B4` và các bước tiền xử lý của CP2–CP5 được chấm cô lập, để một lỗi ở dòng này không bị trừ điểm kép sang dòng khác.

## J · Điểm giảng viên chấm (30 điểm)

| Dòng | Tiêu chí | Điểm | Đạt (Adequate ~60 %) | Tốt (Strong 100 %) |
|---|---|---|---|---|
| **J1** | Dự đoán và đối chiếu | **5** | Điền đủ 5 dự đoán trước khi chạy, có đối chiếu đúng/sai | Giải thích rõ cơ chế vì sao dự đoán đúng hoặc lệch bằng con số đo trên dữ liệu MSHV của mình |
| **J2** | Phân tích rò rỉ cảnh & phễu lọc dữ liệu sinh | **8** | Nêu đủ số liệu `honest` vs `leaky`, số mẫu qua từng bước lọc và `ESS` | Giải thích thuyết phục vì sao chia theo khung thổi phồng ca hiếm và vì sao oversample bị trần `ESS` |
| **J3** | Phân tích Sim-to-Real & Domain Randomization | **7** | So sánh đủ 4 cấu hình ở CP4 | Chỉ rõ vì sao `raw_sim` thất bại (lệch thang đo/thiếu dropout) và vì sao `wide_dr` quá rộng làm hại đặc trưng |
| **J4** | Quyết định tỷ lệ trộn & bẫy tập test sinh | **7** | Báo đúng `α*`, so sánh với trộn bừa và giải thích bẫy test sinh | Lập luận chặt chẽ vai trò của ràng buộc nhóm bảo vệ (`day_clear`) và đề xuất bước kiểm định tiếp theo ở Buổi 13 |
| **J5** | Phản tư & khai báo sử dụng AI | **3** | Khai báo trung thực trong `REFLECTION.md` | Nêu cụ thể một phép kiểm chứng độc lập (hoặc một gợi ý sai của AI đã phát hiện bằng test) |

## Bonus · Phần mở rộng (tối đa +10 điểm)

Xem mô tả chi tiết tại [docs/STRETCH.md](docs/STRETCH.md):
- **ST1 (+5):** Tự động chọn ngưỡng `min_iou` và `min_score` tối ưu từ tập kiểm tay 60 mẫu (`audit_mask`) thay vì đặt cố định.
- **ST2 (+5):** Viết `stretch/hard_mining.py` chấm điểm độ bất định của `det-v1` trên kho dữ liệu tổng hợp đã làm sạch, chỉ giữ lại 50 % mẫu gần biên quyết định nhất (`|p - 0.5|` nhỏ nhất), rồi so sánh đường cong trộn `α` giữa *chọn ngẫu nhiên 50 %* và *hard-mining 50 %* ở cùng ngân sách.

## Các trường hợp bị 0 điểm / không công nhận bài nộp

- Sửa bất kỳ tệp nào nằm trong `FROZEN.sha256`.
- Hard-code kết quả hoặc làm giả tệp trong `results/` (không khớp khi chạy lại mã `starter/`).
- Dữ liệu hoặc `results/` sinh từ `MSHV.txt` của người khác.

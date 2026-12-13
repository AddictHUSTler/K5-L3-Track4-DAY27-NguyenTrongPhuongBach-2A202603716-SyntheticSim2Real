# Gợi ý gỡ lỗi (khái niệm & ca biên) · Lab Day 27 (`t4d27`)

Chạy `python run.py hint CP<n>` để xem gợi ý theo mốc. Tài liệu này chỉ nêu nguyên tắc thiết kế và ca biên cần chú ý, không chép sẵn mã cài đặt.

## CP1 · Kiểm toán theo lát cắt và chống rò rỉ cảnh (`starter/audit.py`)

- **Lỗi `B1` (`optimism_gap`):** Hãy tự kiểm tra dấu: khi bản chia sai cho điểm cao hơn bản chia đúng, độ thổi phồng phải dương hay âm?
- **`slice_metrics`:** Cẩn thận khi một lát cắt không có mẫu nào (`count == 0`): tránh chia cho 0 và không đưa lát cắt rỗng vào mẫu số của `macro_recall`.
- **`group_scene_split`:** Mọi khung hình có cùng `scene_id` phải nằm trọn ở một phía (train hoặc val). Đảm bảo tập train không bao giờ bị rỗng nếu có nhiều hơn 1 cảnh.

## CP2 · Cổng kiểm chứng độ tin cậy nhãn (`starter/label_trust.py`)

- **Lỗi `B2` (`box_area`):** Hãy thử truyền vào một hộp không hợp lệ có `x2 < x1` và `y2 < y1` (chính là điều xảy ra khi tính hộp giao của hai hộp rời nhau) để xem phép nhân chiều rộng × chiều cao đang trả về số âm hay số dương.
- **`filter_label_trust`:** Một mẫu lỗi có thể đồng thời vừa lệch hộp vừa có vật ma (*ghost*: vật AI vẽ thừa nhưng không có nhãn thật) — phải loại trừ theo đúng thứ tự ưu tiên để tổng số mẫu giữ + bị loại khớp đúng `total`.

## CP3 · Khử rò rỉ, khử trùng lặp, ESS và chọn mẫu theo ngân sách (`starter/curation.py`)

- **`dedup_and_decontaminate`:** Chống rò rỉ sang tập kiểm định (`val_embs`) phải chạy trước khử trùng nội bộ; bước khử trùng nội bộ so sánh ứng viên mới với các mẫu *đã được giữ* trước đó, không so với các mẫu đã bị loại.
- **`select_informative_budget`:** Độ bất định cao nhất khi xác suất dự đoán của `v1` gần `0,5`. Cần bảo đảm hạn mức tối thiểu `min_class_ratio` cho từng lớp trước khi lấy phần ngân sách dư theo thứ tự bất định giảm dần.

## CP4 · Làm sạch lỗi render Sim, đo Gap và Targeted DR (`starter/sim_adapt.py`)

- **Lỗi `B3` (`channel_mean_std`):** Kiểm tra xem thống kê đang được tính riêng cho từng chiều đặc trưng hay đang bị gộp thành một con số duy nhất.
- **`sanitize_sim_pool`:** Phải kiểm tra `isfinite` trước khi so sánh trị tuyệt đối với `max_abs` để không đếm nhầm `NaN/Inf` vào nhóm outlier.
- **`estimate_real_gap`:** Khi ước lượng trung bình và độ lệch chuẩn của dữ liệu thật, hãy tách riêng các giá trị bị mất tín hiệu (`|x| <= zero_tol`). Nếu giữ cả các số 0 này, bước mô phỏng mất tín hiệu (dropout) ở `apply_targeted_dr` sẽ làm phương sai bị thu hẹp hai lần.

## CP5 · Trộn cùng ngân sách, bảo vệ F1, hiệu chuẩn ngưỡng và ECE (`starter/mixing.py`)

- **Lỗi `B4` (`expected_calibration_error`):** So sánh giữa trung bình đều qua các nhóm xác suất (bin) và trung bình có trọng số theo số mẫu trong từng nhóm (`n_b / N`) khi có 1 bin rất thưa chứa sai số lớn.
- **`select_mix_ratio`:** Nhớ rằng đẩy `α` quá cao có thể giữ nguyên Recall ban ngày nhưng đánh sập Precision (báo động giả tràn lan) — đó là lý do phải bảo vệ cả `day_clear_f1` lẫn `day_clear_recall`.
- **`calibrate_decision_threshold`:** Quét đúng lưới 15 mốc `[0.15, 0.20, ..., 0.85]`; nhớ xử lý cả trường hợp không có mốc nào đạt `max_day_fpr`.

## Thử thách mở · `build_v2_recipe` (cuối `starter/mixing.py`)

Chỉ làm sau khi CP1–CP5 đã đạt. Hàm này không có công thức cho sẵn: bạn tự quyết định cách làm sạch, trộn dữ liệu và chọn ngưỡng từ các đầu vào ghi trong docstring. Giảng viên chấm trên gói Release Pack `E1–E5` phát cuối buổi, gồm các tình huống khó hơn dữ liệu mẫu (nhiễu nhãn nhiều hơn, sim hỏng nặng hơn, lệch lớp mạnh...). Vì vậy hãy tránh gắn cứng tham số theo riêng dữ liệu `MSHV` của bạn. Dùng `python evaluate.py` để xem điểm xem trước trên P1, P2.

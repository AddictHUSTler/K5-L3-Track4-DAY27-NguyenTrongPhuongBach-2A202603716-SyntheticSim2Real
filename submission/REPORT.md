# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603716
- **Họ và tên:** Nguyễn Trọng Phương Bách
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall đêm mưa sẽ tăng giả tạo. Các khung liền kề của cùng một cảnh gần như giống nhau, nên khi chúng nằm ở cả train lẫn val, model chỉ cần nhớ cảnh là đoán đúng. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa tăng ít hoặc thậm chí giảm vì nhãn sai (thiếu vật, lệch hộp, vật ma) dạy model sai. Ban ngày có thể giảm nhẹ do báo động giả tăng. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Lặp lại không thêm thông tin mới, cỡ mẫu hiệu dụng ESS sẽ thấp hơn nhiều so với 360. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Nhiễu khớp thống kê log thật sẽ tốt hơn. Nhiễu quá rộng làm đặc trưng mất ý nghĩa và model học sai phân phối. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Precision và F1 của day_clear (cùng với Recall day_clear) sẽ giảm, báo hiệu model quên nhóm ban ngày. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = 0.989, đêm mưa `night_rain` = 0.617, `macro_recall` = 0.885.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = 0.818, độ thổi phồng `optimism_gap` = +0.202.
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): Night_rain chỉ chiếm 120/612 mẫu val nên overall recall vẫn 0.912 dù night_rain chỉ 0.617. Trong bản chia sai, cả 216 cảnh val đều có khung nằm trong train (leaked_val_ratio = 1.0), model nhận ra cảnh đã thấy nên night_rain lên 0.818 và precision lên 1.0. Trên fig_cp1_slices.png cột night_rain của bản leaky cao hẳn bản honest, còn các lát cắt ban ngày gần như bằng nhau, nên lỗi chỉ lộ ra khi tách theo lát cắt và chia theo cảnh.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 | Lô sinh có điều kiện cho ca đêm mưa, chưa kiểm chứng nhãn. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Loại 214 (thiếu vật 71, lệch hộp 71, vật ma 72), còn 426 | Precision mẫu sạch trên tập kiểm tay = 1.00 (40 mẫu giữ trong tập kiểm tay đều sạch, dirty_rejection_recall = 1.00) |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Loại 114 (rò rỉ val 22, trùng lặp 92), còn 312 | 22 mẫu gần như chép lại real_val (cosine >= 0.95), giữ chúng sẽ làm điểm val đẹp giả. Ngân sách 140 mẫu bất định nhất được chọn tiếp từ 312 mẫu này. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | 215.3 | So với số lượt danh nghĩa = 852 lượt danh nghĩa (672 khung khác + 12 khung đêm mưa x 15). ESS chỉ bằng 25 % số lượt và còn thấp hơn 684 mẫu thật gốc, vì 12 khung lặp lại không mang thêm thông tin mà chỉ làm trọng số lệch. |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = 0.189, khoảng cách chuẩn L2 `mean_l2_gap` = 8.61.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`): real_only: đêm mưa 0.617, day_clear recall 0.989 (F1 0.978). raw_sim: 0.517 và 0.567 (F1 0.630), tệ hơn cả không dùng sim vì đặc trưng sim lệch thang đo (gap L2 8.61) và không có dropout, model học một ranh giới sai và kéo sập cả ban ngày. wide_dr (dropout 0.78, jitter 3.4): 0.717 và 0.950 (F1 0.958), nhiễu quá rộng xoá gần hết tín hiệu nên sim chỉ còn giúp được một phần. targeted_dr: 0.933 và 0.961 (F1 0.958), khớp mean/std từng kênh và dropout 18.9 % của log thật nên đêm mưa tăng +0.42 so với raw_sim mà ban ngày chỉ giảm 0.02 F1.

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = 0.30; các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`): 0.45, 0.65, 0.85 (F1 ban ngày 0.931, 0.893, 0.830 thấp hơn mức cho phép 0.938) (nếu không có tỷ lệ nào bị loại, ghi `không có` và đối chiếu thêm `precision` ban ngày trong `candidate_v2.json`).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = 0.50 (FPR ban ngày = 0.05), sai số hiệu chuẩn `ECE` = 0.043.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = 0.617, F1 ban ngày = 0.978.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = 0.450, F1 ban ngày = 0.774.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = 0.933, F1 ban ngày = 0.956.
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Tập bẫy gồm 240 mẫu tổng hợp lấy từ chính kho dùng để huấn luyện và chỉ 60 mẫu thật. Recall trên tập này tăng đều theo α (0.61 ở α = 0, 0.95 ở α = 0.65) vì model được chấm trên dữ liệu cùng phân phối, thậm chí cùng mẫu, với dữ liệu nó vừa học. Nếu dùng nó để phát hành ta sẽ chọn α = 0.65, trong khi trên val thật F1 ban ngày tụt từ 0.978 xuống 0.893. Thước đo phát hành phải là val thật, chia theo cảnh và theo lát cắt.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa? B1 ở audit.optimism_gap: trừ ngược dấu (honest - leaky), gap thành -0.20 nên rò rỉ trông như làm điểm giảm, che mất lỗi chia tập. B2 ở label_trust.box_area: không chặn chiều rộng/cao âm, hai hộp rời nhau cho giao có diện tích dương (âm x âm), IoU sai và mẫu lệch hộp lọt qua cổng. B3 ở sim_adapt.channel_mean_std: tính một mean/std chung cho cả ma trận thay vì từng kênh, chuẩn hoá và căn chỉnh sim theo log thật bị sai nên Targeted DR mất tác dụng. B4 ở mixing.expected_calibration_error: lấy trung bình đều qua các bin thay vì trọng số n_b/N, một bin thưa có sai số lớn làm ECE phình to (ví dụ trong test: 0.55 thay vì 0.23), dẫn tới đánh giá hiệu chuẩn sai.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn): (1) Đúng: night_rain tăng từ 0.617 lên 0.818 khi chia theo khung, gap +0.202. (2) Đúng một nửa: đêm mưa giảm còn 0.450 như dự đoán, nhưng ban ngày không giảm nhẹ mà F1 sập từ 0.978 xuống 0.774, vì lô trộn bừa còn có sim chưa căn chỉnh thang đo, không chỉ nhãn ảo giác. (3) Đúng: ESS 215 so với 852 lượt. (4) Đúng: targeted 0.933 so với wide 0.717 trên đêm mưa. (5) Đúng: ở α = 0.85 night_rain đạt 1.0 nhưng F1 ban ngày còn 0.830, recall 0.839, precision cũng giảm.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`: Phát lại log đêm mưa thật của các cảnh chưa dùng trong lab qua det-v2 trong vòng kín, so với det-v1 theo từng lát cắt. Đặt cổng phát hành gồm: F1 và FPR day_clear không tụt quá ngưỡng, recall night_rain có khoảng tin cậy (val hiện chỉ có 60 mẫu dương đêm mưa), ECE kiểm tra lại trên dữ liệu mới. Ngưỡng 0.50 đang chạm đúng giới hạn FPR ban ngày 0.05 nên cần chạy shadow mode trước khi bật thật.

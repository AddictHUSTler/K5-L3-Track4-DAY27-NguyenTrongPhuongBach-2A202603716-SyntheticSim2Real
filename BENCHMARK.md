# Định nghĩa chỉ số và ngưỡng đánh giá · Lab Day 27 (`t4d27`)

## 1. Các chỉ số chính

| Chỉ số | Định nghĩa | Ý nghĩa thực tế |
|---|---|---|
| `per_slice[s]["recall"]` | `TP / (TP + FN)` tính riêng trên các mẫu thuộc lát cắt `s` | Đo tỷ lệ phát hiện đúng người đi bộ / xe đạp trong điều kiện vận hành cụ thể (`day_clear`, `night_rain`...) |
| `optimism_gap` | `leaky_recall - honest_recall` | Lượng điểm ảo tăng thêm do các khung liền kề của cùng một cảnh video nằm ở cả train lẫn val |
| `clean_precision_kept` | Tỷ lệ mẫu thật sự sạch trong các mẫu được cổng `Label Trust` giữ lại (đo trên 60 mẫu kiểm tay) | Đảm bảo dữ liệu AI sinh đưa vào huấn luyện không còn nhiễm nhãn ảo giác |
| `ESS` (Kish) | `(Σ w_i)² / Σ (w_i²)` | Cỡ mẫu độc lập tương đương khi nhân bản mẫu hiếm bằng trọng số lớn |
| `day_clear_f1` | Trung bình điều hoà của Precision và Recall trên lát cắt `day_clear` | Bắt trường hợp Recall ban ngày còn nguyên nhưng báo động giả tăng vọt |
| `FPR` (False Positive Rate) | `FP / (FP + TN)` | Tỷ lệ báo có vật cản khi thực tế không có |
| `ECE` (Expected Calibration Error) | Độ lệch trung bình, có trọng số theo số mẫu mỗi nhóm xác suất (bin), giữa xác suất mô hình dự đoán và tỷ lệ đúng thực tế | Mô hình càng "tự tin sai" thì `ECE` càng lớn |
| `max_day_drop` | `0.04` (4,0 điểm phần trăm) trong `python run.py all`; hàm `select_mix_ratio` nhận giá trị này qua tham số `max_day_drop` (mặc định `0.02`, một số bài test dùng `0.02`) | Mức suy giảm tối đa so với `α = 0` mà **cả** `day_clear_f1` **lẫn** `day_clear_recall` được phép chịu khi trộn dữ liệu tổng hợp |

## 2. Ngưỡng chấm tự động và số đo tham chiếu

Trên hai bộ fixture công khai (`P1`, `P2`) và 5 bộ ẩn (`H1–H5`) đo với bản lời giải tham chiếu trên macOS arm64 (Python 3.12.15, `numpy 2.4.6`):

- **CP1:** `optimism_gap` trên `night_rain` luôn dương rõ rệt (`+14` đến `+35` điểm %), chứng minh chia theo khung che giấu hoàn toàn điểm yếu ca hiếm.
- **CP2–CP3:** Cổng `Label Trust` đạt `clean_precision_kept = 100 %` trên tập kiểm tay; bước khử trùng và khử rò rỉ loại bỏ toàn bộ mẫu có cosine similarity ≥ `0.95` với `real_val`.
- **CP4 (`R4.targeted_dr_gain`):** `Targeted DR` cải thiện Recall `night_rain` thêm **+40 đến +60 điểm %** so với `raw_sim` (ngưỡng chấm yêu cầu ≥ `+25 điểm %` và Recall `night_rain` ≥ `68 %`).
- **CP5 (`R5.curated_mix_pipeline`):** Tỷ lệ `α*` chọn được nâng Recall `night_rain` từ vùng `18–42 %` lên **`62–98 %`** trong khi giữ `day_clear` không tụt quá ngưỡng `max_day_drop` (`4,0 điểm %` khi chạy `run.py all`). Thời gian chạy toàn bộ `python run.py all` khoảng `1,2 s`.

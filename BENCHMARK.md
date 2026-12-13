# Định nghĩa chỉ số và ngưỡng đánh giá · Lab Day 27 (`t4d27`)

## 1. Các chỉ số chính

| Chỉ số | Định nghĩa | Ý nghĩa thực tế |
|---|---|---|
| `per_slice[s]["recall"]` | `TP / (TP + FN)` tính riêng trên các mẫu thuộc lát cắt `s` | Đo tỷ lệ phát hiện đúng người đi bộ / xe đạp trong điều kiện vận hành cụ thể (`day_clear`, `night_rain`...) |
| `optimism_gap` | `leaky_recall - honest_recall` | Lượng điểm ảo tăng thêm do các khung liền kề của cùng một cảnh video nằm ở cả train lẫn val |
| `clean_precision_kept` | Tỷ lệ mẫu thật sự sạch trong các mẫu được cổng `Label Trust` giữ lại (đo trên 60 mẫu kiểm tay) | Đảm bảo dữ liệu AI sinh đưa vào huấn luyện không còn nhiễm nhãn ảo giác |
| `ESS` (Kish) | `(Σ w_i)² / Σ (w_i²)` | Cỡ mẫu độc lập tương đương khi nhân bản mẫu hiếm bằng trọng số lớn |
| `max_day_drop` | `0,02` (2,0 điểm phần trăm) | Mức suy giảm Recall tối đa cho phép trên nhóm bảo vệ `day_clear` khi trộn dữ liệu tổng hợp |

## 2. Ngưỡng chấm tự động và số đo tham chiếu

Trên hai bộ fixture công khai (`P1`, `P2`) và 5 bộ ẩn (`H1–H5`) đo với bản lời giải tham chiếu trên macOS arm64 (Python 3.12.15, `numpy 2.4.6`):

- **CP1:** `optimism_gap` trên `night_rain` luôn dương rõ rệt (`+14` đến `+35` điểm %), chứng minh chia theo khung che giấu hoàn toàn điểm yếu ca hiếm.
- **CP2–CP3:** Cổng `Label Trust` đạt `clean_precision_kept = 100 %` trên tập kiểm tay; bước khử trùng và khử rò rỉ loại bỏ toàn bộ mẫu có cosine similarity ≥ `0,95` với `real_val`.
- **CP4 (`R4.targeted_dr_gain`):** `Targeted DR` cải thiện Recall `night_rain` thêm **+40 đến +60 điểm %** so với `raw_sim` (ngưỡng chấm yêu cầu ≥ `+25 điểm %` và Recall `night_rain` ≥ `68 %`).
- **CP5 (`R5.curated_mix_pipeline`):** Tỷ lệ `α*` chọn được nâng Recall `night_rain` từ vùng `18–42 %` lên **`62–98 %`** trong khi giữ `day_clear` không tụt quá `2,0 điểm %`. Thời gian chạy toàn bộ `python run.py all` khoảng `1,2 s`.

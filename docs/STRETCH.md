# Phần mở rộng (Stretch · tối đa +10 điểm) · Lab Day 27 (`t4d27`)

Phần này không bắt buộc. Nếu thực hiện, đặt mã trong `stretch/` và trình bày kết quả trong `submission/STRETCH.md`.

## ST1 (+5 điểm) · Hiệu chỉnh ngưỡng lọc Label Trust từ tập kiểm tay

Thay vì dùng ngưỡng cố định `(min_iou=0.60, min_score=0.55)`, hãy viết script `stretch/tune_trust.py` quét lưới ngưỡng trên tập con 60 mẫu kiểm tay (`audit_mask`, `audit_is_clean`) sao cho `clean_precision_kept >= 0.98` và giữ lại được nhiều mẫu nhất, sau đó đo xem Recall `night_rain` ở CP5 thay đổi bao nhiêu.

## ST2 (+5 điểm) · Tuyển chọn mẫu khó (Hard-Example Curation) tiết kiệm ngân sách

Viết `stretch/hard_mining.py` chấm điểm độ bất định của `det-v1` trên kho dữ liệu tổng hợp đã làm sạch, chỉ giữ lại 50 % mẫu gần biên quyết định nhất (`|p - 0.5|` nhỏ nhất). So sánh đường cong trộn `α` giữa *chọn ngẫu nhiên 50 %* và *hard-mining 50 %* ở cùng ngân sách.

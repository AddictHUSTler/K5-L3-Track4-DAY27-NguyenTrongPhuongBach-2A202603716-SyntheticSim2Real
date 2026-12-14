# Phần mở rộng · Lab Day 27

Chạy lại:

```bash
python stretch/tune_trust.py                              # dữ liệu MSHV
python stretch/hard_mining.py
python stretch/tune_trust.py --data tests/fixtures/P1     # tương tự với P2
python stretch/hard_mining.py --data tests/fixtures/P1
```

Kết quả JSON và hình nằm trong `stretch/results/`. Cả hai script dùng lại đúng các hàm trong `starter/`, cùng lưới α và `max_day_drop = 0.04` như `python run.py all`.

## ST1 · Chọn ngưỡng Label Trust từ 60 mẫu kiểm tay

Cách làm: quét `min_iou` và `min_score` trên lưới 0.30 đến 0.90 (bước 0.05, 169 cặp). Giữ các cặp có `clean_precision_kept >= 0.98` trên tập kiểm tay, chọn cặp giữ được nhiều mẫu nhất. Khi nhiều cặp cho cùng số mẫu, lấy cặp gần tâm vùng đó nhất để có biên an toàn ở cả hai phía.

| Dữ liệu | Vùng ngưỡng tối ưu (iou / score) | Ngưỡng chọn | Mẫu giữ (mặc định / chọn) | α* | Recall night_rain (mặc định / chọn) |
|---|---|---|---|---|---|
| MSHV | 0.30 đến 0.65 / 0.30 đến 0.70 | 0.50 / 0.50 | 426 / 426 | 0.30 | 0.933 / 0.933 |
| P1 | 0.30 đến 0.75 / 0.30 đến 0.70 | 0.50 / 0.50 | 417 / 417 | 0.20 | 0.950 / 0.950 |
| P2 | 0.30 đến 0.65 / 0.30 đến 0.70 | 0.50 / 0.50 | 444 / 444 | 0.20 | 0.967 / 0.967 |

Nhận xét:

- Recall night_rain ở CP5 thay đổi 0.0 điểm. Lý do: trên dữ liệu này mẫu lỗi và mẫu sạch tách rời nhau. Mọi cặp ngưỡng trong vùng trên đều giữ đúng một tập mẫu với precision 1.0, và ngưỡng mặc định (0.60, 0.55) đã nằm trong vùng đó.
- Giá trị thật của bước này là biết được biên an toàn: ngưỡng mặc định chỉ cách mép trên khoảng 0.05 về IoU và 0.15 về score. Nếu siết lên (0.80, 0.80) thì chỉ còn 275 mẫu, precision vẫn 1.0 nhưng mất 35 % dữ liệu sạch. Chọn tâm vùng (0.50, 0.50) chịu được lệch phân phối của verifier tốt hơn ở cả hai phía.
- Hạn chế: chỉ có 60 mẫu kiểm tay (40 mẫu được giữ), nên precision 1.0 vẫn có khoảng tin cậy rộng. Với gói dữ liệu nhiễu hơn, vùng tối ưu sẽ hẹp lại và cách chọn này mới tạo khác biệt.

## ST2 · Hard-mining 50 % so với ngẫu nhiên 50 %

Cách làm: kho tổng hợp đã làm sạch = mẫu gen sau Label Trust, khử rò rỉ và khử trùng, cộng mẫu sim sau Targeted DR (719 mẫu với dữ liệu MSHV). Giữ k = 50 % (359 mẫu), theo hai cách:

- hard-mining: lấy các mẫu có `|p_v1 - 0.5|` nhỏ nhất;
- ngẫu nhiên: lấy trung bình của 5 seed.

Hai bên dùng cùng tổng trọng số qua `make_same_budget_mix`.

Dữ liệu MSHV (`stretch/results/st2_hard_mining_my_data.png`):

| α | Recall NR hard / ngẫu nhiên | F1 day_clear hard / ngẫu nhiên |
|---|---|---|
| 0.00 | 0.617 / 0.617 | 0.978 / 0.978 |
| 0.10 | 0.883 / 0.873 | 0.970 / 0.965 |
| 0.20 | 0.883 / 0.917 | 0.958 / 0.958 |
| 0.30 | 0.933 / 0.937 | 0.956 / 0.948 |
| 0.45 | 0.933 / 0.977 | 0.950 / 0.925 |
| 0.65 | 0.983 / 0.993 | 0.920 / 0.893 |
| 0.85 | 0.983 / 1.000 | 0.868 / 0.834 |

α* sau ràng buộc ban ngày:

| Dữ liệu | Hard: α* (recall NR) | Ngẫu nhiên: α* theo seed (recall NR trung bình) |
|---|---|---|
| MSHV | 0.30 (0.933) | 0.2 đến 0.3 (0.933) |
| P1 | 0.45 (0.967) | 0.2 đến 0.3 (0.953) |
| P2 | 0.45 (0.983) | 0.2 (0.967) |

Nhận xét:

- Ở cùng α, hard-mining không tăng recall đêm mưa, thậm chí thấp hơn một chút ở α cao. Mẫu gần biên ít mẫu "dễ" của đêm mưa, nên kéo bias về phía dương yếu hơn.
- Điểm khác biệt nằm ở ban ngày: F1 day_clear của hard-mining giảm chậm hơn rõ rệt (ở α = 0.45: 0.950 so với 0.925, ở α = 0.65: 0.920 so với 0.893). Mẫu gần biên dạy model chỉnh đúng ranh giới thay vì dồn cả vùng đặc trưng sang lớp dương, nên ít báo động giả hơn.
- Vì vậy ràng buộc bảo vệ cho phép α cao hơn. Trên P1, P2 hard-mining đạt recall night_rain tại α* cao hơn 1.4 đến 1.6 điểm. Trên dữ liệu MSHV hai cách hoà nhau ở 0.933.
- Kết luận: với cùng nửa ngân sách, hard-mining không thua chọn ngẫu nhiên và an toàn hơn cho nhóm ban ngày. Mức lợi về recall nhỏ, nằm trong vài mẫu val (60 mẫu dương đêm mưa), nên cần thêm dữ liệu val để khẳng định.

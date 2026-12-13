# Kiến trúc hệ thống · Lab Day 27 (`t4d27`)

```text
data/my_data/ (sinh từ MSHV.txt)
 ├── real_pool.npz  ──► [CP1: starter/audit.py]       ──► chẩn đoán lát cắt + bắt lỗi rò rỉ cảnh
 ├── gen_pool.npz   ──► [CP2: starter/label_trust.py] ──► lọc nhãn ảo giác bằng detector độc lập
 │                  ──► [CP3: starter/curation.py]    ──► khử rò rỉ val + khử trùng + đo ESS + chọn mẫu theo ngân sách
 └── sim_pool.npz   ──► [CP4: starter/sim_adapt.py]   ──► làm sạch lỗi render + đo gap từ log đêm mưa + Targeted DR
                              │
                              ▼
                        [CP5: starter/mixing.py]      ──► trộn cùng ngân sách (lib/model.py), hiệu chuẩn ngưỡng + ECE
                              │                           chọn α* có ràng buộc bảo vệ day_clear
                              ▼
                   results/candidate_v2.json          ──► bàn giao sang Buổi 13 (Day 28)
```

- `lib/model.py` cài sẵn bộ phân loại logistic có điều chuẩn L2, giải bằng thuật toán Newton-IRLS trên dữ liệu có trọng số. Kết quả luôn cố định giữa các lần chạy, mỗi lượt huấn luyện xong dưới 5 ms trên CPU và không cần GPU.

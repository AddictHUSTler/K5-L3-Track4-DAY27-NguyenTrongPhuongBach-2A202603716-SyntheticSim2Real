# Kiến trúc hệ thống · Lab Day 27 (`t4d27`)

```text
data/my_data/ (sinh từ MSHV.txt)
 ├── real_pool.npz  ──► [CP1: starter/audit.py]       ──► chẩn đoán lát cắt + bắt lỗi rò rỉ cảnh
 ├── gen_pool.npz   ──► [CP2: starter/label_trust.py] ──► lọc nhãn ảo giác bằng detector độc lập
 │                  ──► [CP3: starter/curation.py]    ──► khử rò rỉ val + khử trùng + đo ESS
 └── sim_pool.npz   ──► [CP4: starter/sim_adapt.py]   ──► đo gap từ log đêm mưa + Targeted DR
                              │
                              ▼
                        [CP5: starter/mixing.py]      ──► trộn cùng ngân sách (lib/model.py)
                              │                           chọn α* có ràng buộc bảo vệ day_clear
                              ▼
                   results/candidate_v2.json          ──► bàn giao sang Buổi 13 (Day 28)
```

- `lib/model.py` cài sẵn bộ phân loại logistic phạt L2 giải bằng Newton-IRLS tất định trên mẫu có trọng số để mỗi lượt huấn luyện hoàn tất dưới 5 ms trên CPU mà không phụ thuộc GPU hay ngẫu nhiên khởi tạo.

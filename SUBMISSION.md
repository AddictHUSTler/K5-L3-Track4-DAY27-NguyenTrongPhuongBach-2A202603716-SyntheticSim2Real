# Hướng dẫn nộp bài · Lab Day 27 (`t4d27`)

## 1. Hình thức và đặt tên repo Public

Học viên làm bài cá nhân trên bản **fork Public** từ repo gốc của lớp:

- Mẫu tên repo trên GitHub cá nhân: `K5-<Level>-Track4-DAY27-HoVaTen-MSHV-SyntheticSim2Real` (chọn `L3` hoặc `L4`, họ tên viết liền không dấu).
- Ví dụ: `K5-L3-Track4-DAY27-NguyenVanAn-20241234-SyntheticSim2Real` (`20241234` là MSHV của bạn). Bạn đổi tên ở ô **Repository name** ngay khi bấm Fork.
- Repo **bắt buộc để chế độ Public** để giảng viên và hệ thống chấm tải được commit nộp.
- Kênh nộp trên LMS: dán **URL trang chính của repo fork Public** kèm **mã SHA đầy đủ (40 ký tự)** của commit nộp bài.

## 2. Danh sách tệp bắt buộc trong commit nộp

- `MSHV.txt` (chứa mã số học viên của chính mình).
- Toàn bộ mã nguồn trong `starter/*.py`.
- Toàn bộ bằng chứng trong `results/` do lệnh `python run.py all` sinh ra:
  - 7 tệp JSON: `cp1_audit.json`, `cp2_label_trust.json`, `cp3_curation.json`, `cp4_sim_adapt.json`, `cp5_mixing.json`, `candidate_v2.json`, `run_status.json`.
  - 4 biểu đồ PNG: `fig_cp1_slices.png`, `fig_cp3_funnel.png`, `fig_cp4_sim_dr.png`, `fig_cp5_mixing.png`.
- Hai tệp báo cáo trong `submission/`: `REPORT.md` và `REFLECTION.md` (đã điền hết các mục, không còn chuỗi `_(điền)_`).

*(Lưu ý: thư mục `data/my_data/`, `.venv/` và `results/score_public.json` đã nằm trong `.gitignore`, không đẩy lên Git.)*

## 3. Quy trình tự kiểm tra và đẩy bài lên GitHub

Bước 1 — chạy toàn bộ pipeline và tự kiểm tra:

```bash
python run.py all
python evaluate.py
python run.py submit-check
```

Bước 2 — chỉ khi `python run.py submit-check` in dòng **`SẴN SÀNG NỘP`**, mới commit và push (nếu có làm phần mở rộng, thêm `stretch/` vào lệnh `git add`; nếu đã commit từng CP trước đó thì chỉ cần commit phần còn lại):

```bash
git add -- MSHV.txt starter/ results/ submission/
git status
git commit -m "CP6: complete t4d27 lab and report"
git push -u origin HEAD
git rev-parse HEAD   # in ra mã SHA 40 ký tự của commit: copy chuỗi này để dán lên LMS
```

Lần đầu `git push`, GitHub sẽ hỏi xác thực: dùng GitHub CLI (`gh auth login`), SSH key hoặc Personal Access Token; mật khẩu tài khoản không dùng được. Tuyệt đối không commit token vào repo.

**Thử thách mở `build_v2_recipe`:** gói Release Pack (`t4d27-final-eval-pack.zip`) do giảng viên phát cuối buổi và không đưa vào repo của bạn. Bạn không cần nộp thêm tệp nào cho phần này ngoài `starter/mixing.py`.

Mở URL repo trong trình duyệt ở chế độ ẩn danh (Incognito) để chắc chắn repo đang ở chế độ **Public** và hiển thị đủ `starter/`, `results/`, `submission/REPORT.md`, sau đó nộp link và mã SHA 40 ký tự lên LMS.

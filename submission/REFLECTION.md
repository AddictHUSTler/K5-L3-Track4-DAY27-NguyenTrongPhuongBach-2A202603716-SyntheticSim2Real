# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): Claude Code (Anthropic).
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...): Hỗ trợ viết mã các hàm trong starter/ và stretch/, soạn nháp báo cáo. Tôi chạy test, đối chiếu số liệu với results/ và chịu trách nhiệm về toàn bộ nội dung.

## 2. Kiểm chứng độc lập

- Nêu ít nhất một kết quả hoặc đoạn mã bạn đã tự kiểm chứng bằng số đo / test (và nếu công cụ AI từng gợi ý sai, nêu rõ chỗ sai và cách phát hiện): Bản nháp mục B4 trong REPORT.md ghi ECE không trọng số của ca test là 0.415. Tính tay lại: bin [0.8, 0.9) có sai số |1 - 0.85| = 0.15, bin [0.0, 0.1) có sai số |1 - 0.05| = 0.95, trung bình đều là 0.55; có trọng số là 0.9 x 0.15 + 0.1 x 0.95 = 0.23, khớp test_b4 và evaluate.py. Đã sửa thành 0.55. Ở ST1, bản đầu chọn ngưỡng chặt nhất trong các cặp hoà (0.65, 0.70), nằm sát mép vùng tối ưu; xem lại lưới thì thấy cả vùng 0.30 đến 0.65 cho cùng kết quả nên đổi sang chọn tâm vùng. Ngoài ra build_v2_recipe chỉ được đánh giá xem trước trên P1, P2 bằng chính tập val dùng để chọn tham số (14.7/15), nên điểm này lạc quan; điểm thật phụ thuộc gói Release E1 đến E5.

# Nhật ký đồ án

## 18/11/2026

- Chạy lại thí nghiệm AI4I 2020 với 17 mô hình gồm 5 baseline E00 và 12 mô hình E01–E03, sử dụng cùng seed 42 để kiểm tra tính tái lập.
- Kiểm chứng mô hình đã lưu, dự đoán và xác suất trên validation, toàn bộ độ đo, train F1, CV mean F1 và tính rời nhau của phép chia dữ liệu.
- Hoàn tất lần chạy mới trong thư mục kết quả ngày 18/11; tất cả 17 mô hình chạy thành công, không phát sinh lỗi thực thi hoặc cảnh báo.

**Kết quả.** Gradient Boosting ở E01 và E03 cùng đạt F1 validation 0,9149 và Recall 0,8431. Mỗi mô hình phát hiện 43/51 mẫu lỗi, bỏ sót 8 mẫu và có 0 báo động giả; tập test chưa được đánh giá.

**Minh chứng.** [Trạng thái lần chạy](results/2026-11-18_120841_817969/completion.json), [log thí nghiệm](results/2026-11-18_120841_817969/experiment_log.csv), [kiểm chứng mô hình](results/2026-11-18_120841_817969/verification.json), [tóm tắt kết quả](results/2026-11-18_120841_817969/SUMMARY.md).

## 15/11/2026

- Chạy lại thí nghiệm AI4I 2020. Cả 17 cấu hình đều chạy thành công và đã được kiểm chứng, gồm 5 cấu hình baseline ở E00 và 12 cấu hình ở E01–E03. Lần chạy ghi nhận 0 lỗi thực thi và 0 cảnh báo.
- Notebook trình bày chất lượng dữ liệu, phân bố nhãn, số mẫu trong từng tập, boxplot các biến đầu vào, tương quan và các cờ dạng lỗi. Dữ liệu nguồn có 10.000 mẫu, trong đó 339 mẫu lỗi (3,39%), 0 ô thiếu và 0 dòng trùng.
- Đối chiếu với lần chạy tối 14/11. Precision, Recall, F1 và các số đếm trong ma trận nhầm lẫn trên validation khớp ở cả 17 cấu hình.

**Kết quả.** Gradient Boosting ở E01 và E03 cùng đạt F1 validation 0,9149 và Recall 0,8431. Mỗi cấu hình phát hiện 43/51 mẫu lỗi, bỏ sót 8 mẫu và có 0 báo động giả. Tập test chưa được đánh giá.

**Minh chứng.** [Trạng thái lần chạy](results/2026-11-15_111432_153241/completion.json), [log thí nghiệm](results/2026-11-15_111432_153241/experiment_log.csv), [kết quả EDA](results/2026-11-15_111432_153241/eda/), [notebook EDA](notebooks/08_eda_15_11_2026.ipynb).

## 14/11/2026

- Chạy lại toàn bộ chuỗi thí nghiệm 17 mô hình (E00, E01, E02, E03) với cùng seed 42 để kiểm tra tính tái lập và đồng bộ dữ liệu đầu vào.
- Kiểm tra lại toàn bộ mô hình đã lưu, dự đoán validation, xác suất, độ đo, CV và chia train/validation; đều khớp với cấu hình trước đó.
- Xác nhận không có lỗi thực thi và không có cảnh báo trong lần chạy mới; mọi mô hình được kết thúc thành công.

**Kết quả:** Gradient Boosting E01 và E03 tiếp tục đạt F1 validation 0,9149, Recall 0,8431, TP 43, FN 8, FP 0. Test chưa được đánh giá và không có bằng chứng kiểm định độc lập mới.

**Minh chứng:** [tóm tắt kết quả](results/2026-11-14_213829_156709/SUMMARY.md), [log thí nghiệm](results/2026-11-14_213829_156709/experiment_log.csv), [kiểm chứng mô hình](results/2026-11-14_213829_156709/verification.json), [metadata](results/2026-11-14_213829_156709/metadata.json).

## 13/11/2026

**Đã làm**

- Tổng hợp và đối chiếu kết quả 17 mô hình từ các đợt E00, E01, E02 và E03; kiểm tra lại dữ liệu đầu vào, nhãn, phép chia validation và mức độ đồng bộ giữa log, dự đoán và ma trận nhầm lẫn.
- Rà soát lại cấu trúc lưu trữ mô hình, các file kết quả và minh chứng EDA để đảm bảo có thể tái lập và kiểm tra dễ dàng.
- Cập nhật nhật ký công việc và chuẩn bị nền tảng cho bản tổng kết cuối cùng của dự án.

**Kết quả:** các kiểm tra đồng bộ và thực thi hiện hành vẫn ổn định; Gradient Boosting E01/E03 duy trì F1 validation 0,9149, Recall 0,8431. Chưa có đánh giá độc lập trên tập test.

**Minh chứng:** [Tóm tắt kết quả](results/2026-11-12_194905_617600/SUMMARY.md), [log thí nghiệm](results/2026-11-12_194905_617600/experiment_log.csv), [kiểm chứng mô hình](results/2026-11-12_194905_617600/verification.json), [EDA và minh chứng thuật toán](results/2026-11-12_194905_617600/).

## 12/11/2026

- Chạy 17 mô hình gồm 5 baseline E00 và 12 mô hình E01–E03; lưu mô hình, dự đoán validation, độ đo và ma trận nhầm lẫn.
- Thực hiện E01 với đặc trưng bổ sung, E02 với tìm tham số bằng CV và E03 kết hợp đặc trưng bổ sung với tìm tham số.
- Bổ sung EDA, so sánh kết quả qua các đợt và minh chứng cấu trúc/độ quan trọng đặc trưng của bốn thuật toán.
- Kiểm chứng lại cả 17 mô hình đã lưu, gồm dự đoán, xác suất, độ đo validation, F1 train, kết quả CV và phép chia dữ liệu. Không có lỗi hoặc cảnh báo thực thi.

**Kết quả:** Gradient Boosting E01 và E03 cùng đạt F1 validation 0,9149, Recall 0,8431, TP 43, FN 8 và FP 0. Test chưa được đánh giá; kết quả chưa phải xác nhận độc lập.

**Minh chứng:** [Tóm tắt kết quả](results/2026-11-12_194905_617600/SUMMARY.md), [log thí nghiệm](results/2026-11-12_194905_617600/experiment_log.csv), [kiểm chứng mô hình](results/2026-11-12_194905_617600/verification.json), [EDA và minh chứng thuật toán](results/2026-11-12_194905_617600/).

## 11/11/2026

- Hoàn thiện EDA chính thức cho lần chạy baseline đầu tiên từ dữ liệu nguồn và log lịch sử ngày 28/10/2026.
- Bổ sung từ điển dữ liệu, kiểm tra nhãn, phân tích IQR, tỷ lệ lỗi theo Type với khoảng Wilson 95%, phân tích quan hệ đặc trưng và 5 ma trận nhầm lẫn validation.
- Gom mã EDA, bảng, 10 hình, nhận xét và thông tin tái lập vào một notebook đã thực thi. Xóa script tạo báo cáo và các file EDA xuất phụ.
- Đối chiếu precision, recall, F1 bằng TN/FP/FN/TP và kiểm tra số lượng mẫu validation với phép chia seed 42.
- Chạy Run All từ thư mục `notebooks`, xác nhận đủ 10 hình, 10 bảng và toàn bộ cell thực thi thành công. Dữ liệu, phép chia và log baseline khớp với commit lịch sử `8bb8490`.

**Minh chứng** nằm trong [notebook EDA](notebooks/02_eda_lan_chay_dau.ipynb).

## 06/11/2026

**Đã làm**

- Chạy lại 17 mô hình: 5 baseline E00 và 12 mô hình E01–E03.
- Nạp lại các mô hình đã lưu và đối chiếu dự đoán, độ đo; 6/6 kiểm thử đạt.
- Làm gọn mã, tích hợp tạo đặc trưng vào pipeline và dọn các file trùng.
- Cập nhật README, notebook, Word và slide; áp dụng bản mới vào repository.

**Kết quả:** Gradient Boosting E01/E03 đạt F1 0,9149, Recall 0,8431, bỏ sót 8 lỗi và có 0 báo động giả trên validation. Test chưa đánh giá.

**Minh chứng:** [Log 17 mô hình](results/final/experiment_log.csv), [kiểm chứng mô hình](results/final/verification.json), [đối chiếu lịch sử](results/final/historical_comparison.json), [kiểm thử](tests/test_contracts.py), [Word](reports/BaoCaoGiuaKy_AI4I_2020.docx), [slide](reports/BaoCaoGiuaKy_AI4I_2020.pptx).

## 04/11/2026

**Đã làm**

- Chạy ba đợt E01, E02 và E03 với bốn thuật toán, tổng cộng 12 mô hình.
- Thêm chênh lệch nhiệt độ, công suất ước tính và tương tác mòn × mô-men.
- Tìm tham số ở E02/E03 bằng CV phân tầng 3 fold trên train.
- Phân tích FN/FP và xuất hình minh chứng cho từng thuật toán.

**Kết quả:** Gradient Boosting có F1 validation lần lượt 0,9149 (E01), 0,7391 (E02) và 0,9149 (E03).

**Minh chứng lịch sử:** [Log ngày 04/11](experiments/history/three_rounds_2026-11-04.csv). Hình minh chứng đã tái lập trong bản hiện tại: [cấu trúc mô hình và importance](results/final/algorithm_evidence/).

## 02/11/2026

**Đã làm**

- Kiểm tra mã và notebook sau khi merge Git, kiểm tra dấu xung đột và cú pháp.
- Sửa đường dẫn CSV mặc định và chạy lại năm mô hình để đối chiếu.
- Xác nhận kết quả baseline không thay đổi sau merge.

**Kết quả:** Gradient Boosting giữ F1 0,7059, bỏ sót 21 lỗi và có 4 báo động giả trên validation.

**Minh chứng lịch sử:** Commit `24fad28` ghi bản sửa sau merge. Các file của bản cũ đã được thay khi làm gọn; mã hiện hành nằm tại [data.py](ai4i/data.py) và [cli.py](ai4i/cli.py).

## 28/10/2026

**Đã làm**

- Khám phá dữ liệu AI4I 2020: 10.000 mẫu, 339 mẫu lỗi, không thiếu và không trùng toàn dòng.
- Tiền xử lý bằng encoding và scaling trong pipeline, chia train/validation/test 70/15/15.
- Chạy Dummy, Logistic Regression, Decision Tree, Random Forest và Gradient Boosting làm baseline.
- Tạo README, notebook và tổ chức repository.

**Kết quả:** Gradient Boosting có F1 validation cao nhất trong baseline: 0,7059.

**Minh chứng lịch sử:** [Log năm mô hình baseline](experiments/history/comparison_5_models.csv), [dữ liệu nguồn](data/ai4i2020.csv). Bản phân tích và notebook hiện hành: [EDA](results/final/eda/), [notebook](notebooks/01_phan_tich_va_ket_qua.ipynb).

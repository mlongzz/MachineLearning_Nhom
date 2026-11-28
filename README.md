# Dự đoán lỗi thiết bị với AI4I 2020

Đồ án môn Máy học xây dựng mô hình phân loại thiết bị có lỗi hay không (`Machine failure`) từ dữ liệu vận hành trong bộ AI4I 2020.

## Mô tả đồ án

Đầu vào gồm loại sản phẩm (`Type`) và 5 thông số: nhiệt độ không khí, nhiệt độ quá trình, tốc độ quay, mô-men xoắn và độ mòn dụng cụ. Nhãn dự đoán là `Machine failure` (0: không lỗi, 1: có lỗi).

Quy trình thực hiện gồm khám phá dữ liệu (EDA), tiền xử lý, chia tập train/validation/test, huấn luyện và đánh giá mô hình. Các thuật toán được sử dụng gồm Logistic Regression, Decision Tree, Random Forest và Gradient Boosting, cùng Dummy làm mô hình đối chứng. Đồ án khảo sát thêm việc tạo đặc trưng và tối ưu tham số bằng GridSearchCV.

Dữ liệu mô phỏng phục vụ học tập, lấy từ [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (CC BY 4.0).

Các thư mục chính:

- `ai4i/`: mã nguồn xử lý dữ liệu, huấn luyện và đánh giá.
- `data/`: dữ liệu đầu vào.
- `notebooks/`: notebook phân tích và xem kết quả.
- `results/`: mô hình, bảng số liệu và biểu đồ đầu ra.
- `tests/`: kiểm thử dữ liệu và mô hình.

## Hướng dẫn chạy

### 1. Tải mã nguồn

```powershell
git clone https://github.com/mlongzz/MachineLearning_Nhom.git
cd MachineLearning_Nhom
```

Nếu đã có mã nguồn, mở terminal tại thư mục chứa `README.md` và `requirements.txt`.

### 2. Cài đặt môi trường

Sử dụng Python 3.13.2 và các phiên bản thư viện trong `requirements.txt`. Các lệnh dưới đây dành cho PowerShell trên Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Chạy toàn bộ quy trình

```powershell
.\.venv\Scripts\python.exe -m ai4i
```

Chương trình kiểm tra dữ liệu, thực hiện EDA, huấn luyện các mô hình qua các đợt E00–E03, lưu kết quả và nạp lại mô hình để kiểm chứng. Kết quả được lưu trong thư mục mới theo thời gian chạy bên trong `results/`.

Có thể chỉ định dữ liệu và thư mục đầu ra:

```powershell
.\.venv\Scripts\python.exe -m ai4i --data data/ai4i2020.csv --output results/lan_chay_moi
```

Thư mục đầu ra phải mới hoặc rỗng. Để xem bộ kết quả có sẵn, mở [results/final/SUMMARY.md](results/final/SUMMARY.md).

### 4. Chạy notebook EDA

Mở [notebooks/02_eda_lan_chay_dau.ipynb](notebooks/02_eda_lan_chay_dau.ipynb) bằng VS Code hoặc Jupyter. Chọn kernel Python đã cài các thư viện ở bước 2, sau đó chọn **Restart Kernel** và **Run All**.

Notebook sử dụng `data/ai4i2020.csv` và `experiments/history/comparison_5_models.csv`; giữ nguyên cấu trúc thư mục khi chạy.

### 5. Chạy kiểm thử

Tại thư mục gốc dự án:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
